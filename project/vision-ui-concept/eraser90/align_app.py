"""Screen 4 · one eraser per cycle. Only the explicitly confirmed move route can actuate."""
import argparse
import json
import math
import secrets
import sys
import time
import webbrowser
from pathlib import Path

import angles
HERE=Path(__file__).resolve().parent
HTML=HERE.parent/"부품_방향_정렬_화면4.html"
sys.path.insert(0,str(HERE.parent/"real"))
from line import Line, ROOT, D5, d9, engine, ready, read, stamp, need

NAME="eraser"
THRESHOLD=0.90
SESSION_LOG=HERE/"records"
CONFIG=HERE/"alignment.json"
SAMPLE=HERE/"sample"


def check_target(target,base):
    need(target.get("class")==3 and target.get("name")==base.get("name")==NAME,
         "3번 지우개와 좌표 결과가 일치하지 않습니다.")
    need(THRESHOLD<=target.get("score",0)<=1, "지우개 신뢰도 90% 미달")
    need(base.get("practice") is False, "연습 좌표는 사용할 수 없습니다.")
    need(all(type(base.get(k)) in (float,int) and math.isfinite(base[k])
             for k in ("yaw_base_deg","x_mm","y_mm","z_mm","height_mm","spread_ratio")),
         "긴 변 방향 또는 3D 좌표가 불확실합니다.")
    need(base["spread_ratio"]>=1.2 and base.get("points",0)>0, "지우개 윤곽을 확인하세요.")
    return dict(base,score=target["score"])


def sample_data():
    """Recompute the D6 measurement from the frozen D5 mask, never touching D5 outputs."""
    d6=d9._load(ROOT/"D6/2_to_base.py","saved_geometry")
    k=d6.load_intrinsics(ROOT/"D6/intrinsics.json")
    transform,_=d6.load_extrinsic(ROOT/"D6/T_base_cam.json")
    target=read(SAMPLE/"target.json")
    d6.D5_DIR=SAMPLE
    points,table=d6.mask_points(dict(target,mask="target_mask.png",depth="scene_depth.tiff"),k,transform)
    base=d6.summarize(points,table)
    return dict(base,score=target["score"],image_angle_deg=target["angle_deg"],name=NAME)


def fingerprint():
    paths=["D5/target.json","D5/captures/scene_color.png","D5/captures/scene_depth.tiff",
           "D5/captures/target_mask.png","D6/base_target.json","D9/captures/slots.json",
           "D8/grasp_check.py","D9/pick_engine.py","D6/robot_io.py"]
    return stamp(),tuple((ROOT/p).stat().st_mtime_ns if (ROOT/p).exists() else None for p in paths)


class Alignment(Line):
    def __init__(self):
        super().__init__()
        self.status="idle"
        self.message="실장비 모드 · 트레이에 지우개 한 개를 놓고 촬영하세요."
        self.cfg=angles.settings(read(CONFIG)) if CONFIG.exists() else dict(target=90,tol=2,method="pre")
        self.before=self.after=self.result=self.err=None
        self.pictures={}
        self.details={}
        self.events=[]
        self.confirmed=False
        self.log=SESSION_LOG/(time.strftime("%Y%m%d-%H%M%S-")+self.revision[:6]+".jsonl")
        self.tool=read(ROOT/"D6/robot.json")["tool_offset_mm"]
        self.ref=read(ROOT/"D6/robot.json")["tool_rotation_deg"][2]
        self.initial=stamp()
        self.last_found=None

    def state(self,b):
        return dict(ok=True,revision=self.revision,status=self.status,message=self.message,
                    before=self.before,after=self.after,plan=self.plan,details=self.details,
                    cfg=self.cfg,err=self.err,result=self.result,pictures=list(self.pictures),
                    events=self.events,tool=self.tool,ref=self.ref,tests=self.tests,
                    faults=self.faults,can_verify=self.confirmed)

    def _shoot(self,shot):
        self.last_found=None
        stages,stop,found=super()._shoot(shot)
        if not stop:
            self.last_found=found
        return stages,stop,found

    def measure(self,side):
        # detect_all exports one mask per class. Reject ambiguity instead of using its best match.
        matches=[q for q in self.last_found or [] if q.get("class")==3]
        need(len(matches)==1 and matches[0].get("name")==NAME and matches[0].get("count")==1,
             "사진에서 지우개가 정확히 한 개여야 합니다.")
        item=matches[0]
        need(item.get("dir")=="captures/plan/3" and not item.get("reason"),item.get("reason") or "지우개 위치 확인 필요")
        self._restore(item,base=False)
        target=read(D5/"target.json")
        self.pictures[side]=(D5/"captures/target.png").read_bytes()
        out=ROOT/"D6/base_target.json"
        error=self._run(ROOT/"D6",["2_to_base.py"],[out])
        need(not error,error)
        return check_target(target,read(out))

    def prepare_one(self,b):
        self.cancel()
        self.pictures.clear()
        self.details={}
        self.before=self.after=self.result=self.err=None
        self.cfg=angles.settings(b)
        self.cycle_started=time.monotonic()
        need(stamp()==self.initial,"설정 파일이 바뀌었습니다. 서버를 다시 시작하세요.")
        self.inspect()
        need(self.valid() and self.names.get(3)==NAME,"D9 준비 점검과 3번 지우개 모델을 확인하세요.")
        for k in ("GRIP_DEPTH_BY_CLASS","GRIP_PRESET_BY_CLASS"):
            table=ready._constant(ROOT/"D8/gripper_io.py",k)
            need(isinstance(table,dict) and NAME in table,"지우개 "+k+" 설정이 없습니다.")
        need(NAME in read(ROOT/"D7/place.json").get("by_class",{}),"D7의 지우개 전용 목적지가 필요합니다.")
        blocked=self._not_ready()
        need(not blocked,(blocked or {}).get("reason","홈 자세를 확인하세요."))
        _,stopped,_=self._shoot(self._stages()[0])
        need(not stopped,(stopped or {}).get("reason","촬영 실패"))
        self.before=self.measure("before")
        need(self._spot_empty(NAME),"지우개 목적지가 비어 있는지 확인할 수 없습니다. 위치와 깊이 영상을 확인하세요.")
        used=engine.read_used(ROOT)
        if NAME in used:
            engine._write_used(ROOT,[k for k in used if k!=NAME])
        p=engine.plan(True,root=ROOT,orientation=angles.select(engine,ROOT,self.cfg,self.details))
        need(p["ok"],p["reason"])
        need(len(p["path"])==6 and p["slot"]["key"]==NAME,"목적지 또는 경로 오류")
        self.queue=[{"class":3,"name":NAME,"key":NAME,"slot":NAME,"count":1,"state":"now",
                     "reason":"","expected_s":None}]
        self.stage_s={}
        self.plan=dict(path=p["path"],token=p["token"],slot=p["slot"])
        self.signature=fingerprint()
        self.deadline=time.monotonic()+60
        self.status,self.message="plan","경로 검사 통과 · 60초 안에 경로와 현장 조건을 확인하세요."

    def move(self,b):
        need(self.status=="plan" and self.plan and self.plan["token"]==b.get("token"),"경로가 만료됐습니다.")
        need(self.cfg==angles.settings(b),"설정이 달라졌습니다. 다시 촬영하세요.")
        d9._confirmed(b)
        need(b.get("clear") is True and type(b.get("measured")) in (int,float)
             and b["measured"]==self.tool and self.tool>0,"공구 실측값과 현장 확인이 필요합니다.")
        why=self._wait_pose_problem()
        need(not why,why)
        need(self.signature==fingerprint() and time.monotonic()<self.deadline,"경로 만료 또는 입력 변경 · 다시 촬영하세요.")
        self.status="uncertain"
        self.plan=None
        out=d9.App.execute(self,b)
        need(out.get("ok") and out.get("completed"),out.get("reason") or "이동이 끝나지 않았습니다.")
        self.confirmed=True
        self.verify()

    def verify(self):
        need(self.confirmed and stamp()==self.initial,"새 확인 사진을 찍을 수 없습니다.")
        # check_placed returns only after home-pose validation and a fresh scene. Never use the previous mask.
        self.last_found=None
        self.after=self.err=None
        self.pictures.pop("after",None)
        placed=d9.App.check_placed(self,{})
        need(self.last_found is not None,placed.get("reason") or "재촬영 실패")
        self.after=self.measure("after")
        a=self.after
        dist=math.dist((a["x_mm"],a["y_mm"]),self._spot(NAME))
        self.details["distance"]=round(dist,2)
        need(placed.get("placed")=="ok" and dist<=d9.PLACED_MM,"목적지 위치 불일치 · "+placed.get("reason",""))
        self.result,self.err=angles.inspect_result(self.before,a,self.cfg,True)
        self.confirmed=False
        self.status="done"
        self.message="재촬영 완료 · 위치와 긴 변 각도 통과" if self.result=="ok" else "방향 불량 · 실제 각도가 허용 오차를 벗어났습니다."
        self.save_event()

    def save_event(self):
        rec=dict(time=time.strftime("%Y-%m-%d %H:%M:%S"),cfg=self.cfg,before=self.before,after=self.after,
                 error=self.err,result=self.result,details=dict(self.details),
                 seconds=round(time.monotonic()-self.cycle_started,1))
        self.events.insert(0,rec)
        try:
            SESSION_LOG.mkdir(exist_ok=True)
            with self.log.open("a",encoding="utf8") as f:
                f.write(json.dumps(rec,ensure_ascii=False,allow_nan=False)+"\n")
        except OSError as e:
            self.message+=" · 로그 저장 실패"
            self.fault(e)

    def action(self,b):
        need(self.revision==b.get("revision"),"화면이 바뀌었습니다. 새로고침하세요.")
        self.revision=secrets.token_hex(12)
        op=b.get("action")
        try:
            if self.status=="uncertain":
                need(op=="ack" and b.get("checked") is True,"이동 결과와 장비 정지 상태를 현장에서 먼저 확인하세요.")
                self.cancel()
                self.confirmed=False
                self.status,self.message="idle","현장 확인 완료 · 다시 촬영하세요."
            elif op=="prepare":
                self.prepare_one(b)
            elif op=="move":
                self.move(b)
            elif op=="cancel":
                self.cancel()
                self.status,self.message="idle","설정 변경 · 이전 경로를 폐기했습니다. 다시 촬영하세요."
                self.details={}
                self.before=self.after=self.result=self.err=None
                self.pictures.clear()
                cfg=angles.settings(b)
                draft=CONFIG.with_suffix(".tmp")
                draft.write_text(json.dumps(cfg,indent=2),encoding="utf8")
                draft.replace(CONFIG)
                self.cfg=cfg
            else:
                raise ValueError("잘못된 요청입니다.")
        except (SystemExit,Exception) as ex:
            self.cancel()
            reason=str(getattr(ex,"reason",str(ex)))
            self.fault(reason)
            if self.status=="uncertain":
                self.result="unknown"
                self.message="결과 미확인 · 자동 재동작 없음. "+reason
                if self.confirmed:
                    self.confirmed=False
                    self.save_event()
            else:
                self.status,self.message="error",reason
        return self.state({})


class Handler(d9.Handler):
    def end_headers(self):
        self.send_header("X-Frame-Options","DENY")
        self.send_header("Content-Security-Policy","default-src 'none'; img-src 'self' data:; connect-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Cache-Control","no-store")
        super().end_headers()

    def send_data(self,data,mime):
        self.send_response(200)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self._local_host():
            return self.send_error(403)
        path=self.path.split("?")[0]
        if path=="/api/state":
            return self._call(Alignment.state,{},locked=True)
        if path=="/":
            html=HTML.read_text(encoding="utf8").replace('<html lang="ko">','<html lang="ko" data-live="1">',1)
            return self.send_data(html.encode(),"text/html; charset=utf-8")
        if path in ("/before.png","/after.png"):
            data=self.app.pictures.get(path[1:-4])
            if data:
                return self.send_data(data,"image/png")
        if path=="/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        self.send_error(404)

    def do_POST(self):
        if self.headers.get("Origin")!="http://"+self.headers.get("Host",""):
            return self.send_error(403)
        super().do_POST()


def server(app,port):
    d9.POST_ROUTES={"/api/align":Alignment.action}
    http=d9.ThreadingHTTPServer((d9.HOST,port),type("Bound",(Handler,),{"app":app}))
    http.daemon_threads=False
    return http


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["sample","real","check"])
    parser.add_argument("--no-browser",action="store_true")
    args=parser.parse_args()
    if args.mode=="sample":
        print(json.dumps(sample_data(),indent=2))
        if not args.no_browser:
            webbrowser.open(HTML.as_uri())
        return
    app=Alignment()
    if args.mode=="check":
        app.inspect()
        print([(t["id"],t["status"]) for t in app.tests],app.names,"TCP",app.tool)
        return
    with server(app,d9.PORT) as http:
        url=f"http://{d9.HOST}:{d9.PORT}/"
        print("화면4 실장비 · 지우개 1개",url,flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            print("서버 종료 · 화면을 닫아도 장비 정지 명령은 전송되지 않습니다.")
        finally:
            with app.lock:
                app.worker.close()


if __name__=="__main__":
    main()
