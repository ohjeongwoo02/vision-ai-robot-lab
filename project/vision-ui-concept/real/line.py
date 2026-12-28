"""Local tray HMI. No connection or motion on startup. Requires the team D5–D9 tree."""
import argparse
import importlib
import json
from pathlib import Path
import secrets
import sys
import time
import webbrowser

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / "code"
sys.path.insert(0, str(ROOT / "D9"))
d9 = importlib.import_module("9_app")
engine = d9.pick_engine
ready = d9.readiness
D5 = ROOT / "D5"
SCAN = D5 / "captures/line_scan.json"


def need(condition, message):
    if not condition:
        raise d9.Reply(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stamp():
    files = ("D5/model.pt", "D5/2_pick_target.py", "D6/robot.json", "D6/offset.json",
             "D6/T_base_cam.json", "D6/intrinsics.json", "D7/place.json", "D7/2_move_path.py",
             "D8/gripper_io.py", "D9/pick_settings.json", "D5/captures/floor_depth.tiff")
    return tuple((ROOT/f).stat().st_mtime_ns if (ROOT/f).is_file() else None for f in files)


def validate(b, names, bounds):
    need(type(b.get("model")) is int and b["model"] in (1,2,3) and b["model"] in names, "1~3번 중 등록된 모델을 선택하세요.")
    for key, lo, hi in (("rows",1,6),("cols",1,6),("threshold",90,100)):
        need(type(b.get(key)) is int and lo <= b[key] <= hi, "행·열은 1~6, 신뢰도는 90~100% 사이의 정수를 입력하세요.")
    box = b.get("roi")
    need(isinstance(box,list) and len(box)==4 and all(type(x) is int for x in box), "사진에서 트레이 범위를 지정하세요.")
    a,b0,x,y = box
    need(bounds[0]<=a<x<=bounds[2] and bounds[1]<=b0<y<=bounds[3] and
         x-a>=20*b["cols"] and y-b0>=20*b["rows"], "트레이 범위를 D5 영역 안에서 칸당 20px 이상으로 지정하세요.")
    need(b.get("mode") in ("auto","manual"), "운전 방식을 선택하세요.")
    return {k:b[k] for k in ("model","rows","cols","threshold","roi","mode")}


class Line(d9.App):
    def __init__(self):
        super().__init__(ROOT, True)
        self.revision = secrets.token_hex(12)
        self.status, self.message = "setup", "준비 점검 후 트레이를 촬영하세요."
        self.names, self.tests, self.box = {}, [], None
        self.options, self.cells, self.events = {}, [], []
        self.index = self.photo = 0
        self.plan = None
        self.initial = None
        self.tool = None
        self.faults = []
        self.cycle_started = None
        self.log = HERE / "records" / (time.strftime("%Y%m%d-%H%M%S-") + self.revision[:6] + ".jsonl")

    def state(self, body):
        return dict(ok=True, revision=self.revision, status=self.status, message=self.message,
                    names=self.names, tests=self.tests, box=self.box, photo=self.photo, tool=self.tool,
                    options=self.options, cells=self.cells, index=self.index, events=self.events, plan=self.plan,
                    faults=self.faults)

    def fault(self, why):
        self.faults.insert(0, dict(time=time.strftime("%H:%M:%S"), reason=str(why)))

    def cancel(self):
        self.plan = None
        self.queue = []
        engine.discard()

    def inspect(self):
        self.tests = self.check({})["items"]
        self.tool = ready._read_json(ROOT/"D6/robot.json")[0]
        self.tool = (self.tool or {}).get("tool_offset_mm")
        self.names = ready._class_names(ROOT) or {}
        self.names = {i:n for i,n in self.names.items() if i in (1,2,3)}
        self.box = ready._constant(D5/"2_pick_target.py", "ROI_PX") if self.names else None
        if not isinstance(self.box,tuple):
            self.box = None
        self.initial = stamp()
        self.message = "기준 모델을 선택하고 트레이를 촬영하세요." if self.valid() else "준비 점검의 실패 항목과 모델 파일을 확인하세요."
        if not self.valid():
            self.fault(" / ".join(t["reason"] for t in self.tests if t["status"]=="fail") or self.message)

    def valid(self):
        return bool(self.names and self.box and self.tests and not any(t["status"]=="fail" for t in self.tests))

    def capture(self):
        need(self.valid() and stamp()==self.initial, "설정이 바뀌었거나 준비 점검이 필요합니다. 새 트레이에서 다시 점검하세요.")
        blocked = self._not_ready()
        if blocked:
            raise d9.Reply(blocked["reason"])
        _, folder, args, outs = self._stages()[0]
        error = self._run(folder,args,outs)
        need(not error,error)
        self.photo += 1

    def record(self, kind, note):
        item = self.cells[self.index]
        event = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), tray=self.tray, slot=self.index+1,
                     model=self.names[self.options["model"]], found=item.get("name","—"),
                     score=item.get("score"), result=kind, note=note)
        # One accepted part from the latest capture to verified placement, including approval.
        if kind == "placed" and self.cycle_started is not None:
            event["ct_s"] = round(time.monotonic()-self.cycle_started, 1)
        self.events.insert(0,event)
        item.update(kind=kind,reason=note)
        self.log.parent.mkdir(exist_ok=True)
        with self.log.open("a",encoding="utf-8") as file:
            file.write(json.dumps(event,ensure_ascii=False)+"\n")

    def advance(self):
        self.cancel()
        self.index += 1
        if self.index == len(self.cells):
            self.status, self.message = "done", "트레이 완료 · 이종품과 보류품은 현장 절차에 따라 분리하세요."
        else:
            self.status, self.message = "next", "다음 칸 촬영 대기"

    def process(self):
        self.cancel()
        self.cycle_started = time.monotonic()
        self.capture()
        cfg = dict(self.options,index=self.index)
        error = self._run(D5,[str(HERE/"scan_tray.py"),json.dumps(cfg)],[SCAN])
        need(not error,error)
        cells = read(SCAN)
        need(len(cells)==len(self.cells), "칸 수가 바뀌었습니다.")
        self.cells[self.index:] = cells[self.index:]
        item = self.cells[self.index]
        if item["kind"]=="mixed":
            self.record("mixed","이종품 불량 · 수동 분리 대상")
            self.advance()
            return
        if item["kind"]=="check":
            self.status, self.message = "review", item["reason"] + " · 작업자 판정 필요"
            return
        model = cfg["model"]
        name = self.names[model]
        target = read(D5/"target.json")
        need(item["kind"]=="ready" and item["score"]>=cfg["threshold"] and
             item["label"]==target["class"]==model and item["name"]==target["name"]==name,
             "모델 또는 점수 불일치")
        place = read(ROOT/"D7/place.json")
        need(name in place.get("by_class",{}), "D7에 이 모델 전용 목적지를 등록하세요.")
        gripper = ROOT/"D8/gripper_io.py"
        for attr in ("GRIP_PRESET_BY_CLASS","GRIP_DEPTH_BY_CLASS"):
            values = ready._constant(gripper,attr)
            need(isinstance(values,dict) and name in values, f"D8 {attr}에 {name} 설정이 필요합니다.")
        need(self._spot_empty(name), "목적지가 비었다고 확인할 수 없습니다. 목적지와 깊이 영상을 확인하세요.")
        self._free_empty_spots()
        base = ROOT/"D6/base_target.json"
        error = self._run(ROOT/"D6",["2_to_base.py"],[base])
        need(not error,error)
        data = read(base)
        need(data.get("name")==name, "D6의 품명이 다릅니다.")
        p = engine.plan(True,root=ROOT)
        need(p["ok"],p["reason"])
        need(p["slot"]["key"]==name and len(p["path"])==6,"목적지 또는 경로 오류")
        self.queue = [dict(name=name, key=name, slot=name, count=1, state="now",
                           reason="", expected_s=None, **{"class":model})]
        self.target_path = D5/"target.json"
        self.stage_s = {}
        self.plan = dict(path=p["path"],token=p["token"],slot=p["slot"],rz=p.get("grip_rz_deg"))
        self.deadline = time.monotonic()+60
        self.status,self.message = "plan","경로 검사 통과 · 1개 이동 전 현장 확인 필요"

    def move_one(self, body):
        need(self.status=="plan" and self.plan and body.get("token")==self.plan["token"], "만료된 경로입니다.")
        d9._confirmed(body)
        need(type(body.get("measured")) in (float,int) and body["measured"]==self.tool
             and self.tool>0, "실측 길이와 D6 설정이 다릅니다. 동작을 중단하고 TCP 설정을 확인하세요.")
        need(body.get("clear") is True,"작업 영역과 실제 장비 설정 확인이 필요합니다.")
        issue = self._wait_pose_problem()
        need(not issue, issue)
        need(time.monotonic()<self.deadline and stamp()==self.initial, "경로가 만료되었거나 설정이 바뀌었습니다. 재촬영하세요.")
        self.plan = None
        self.status = "uncertain"
        self.message = "이동 결과 미확인 · 재동작 금지. 현장 확인 후 새 트레이로 시작하세요."
        out = super().execute(body)
        need(out.get("ok") and out.get("completed"),out.get("reason") or "동작 미완료")
        result = super().check_placed({})
        self.photo += 1
        need(result.get("placed")=="ok", result.get("reason") or "놓기 미확인")
        self.record("placed","D9 놓기 위치 확인")
        self.advance()

    def action(self,b):
        need(b.get("revision")==self.revision,"이전 화면의 요청입니다. 새로고침하세요.")
        self.revision=secrets.token_hex(12)
        action=b.get("action")
        try:
            if action=="check" and self.status=="setup":
                self.photo=0
                self.inspect()
            elif action=="preview" and self.status=="setup":
                self.photo=0
                self.capture()
                self.message="사진 위에서 입력 트레이만 드래그하세요. 목적지는 제외하세요."
            elif action=="start" and self.status=="setup" and self.photo:
                self.options=validate(b,self.names,self.box)
                self.tray=secrets.token_hex(3)
                self.cells=[dict(kind="waiting") for _ in range(b["rows"]*b["cols"])]
                self.index=0
                self.status,self.message="next","첫 칸 촬영 대기"
            elif action=="step" and self.status in ("next","review","error"):
                self.process()
            elif action=="move":
                self.move_one(b)
            elif action=="pause" and self.status in ("next","plan"):
                self.cancel()
                self.status,self.message="paused","일시정지 · 재개하면 현재 칸을 다시 촬영합니다."
            elif action=="resume" and self.status=="paused":
                self.status,self.message="next","재개 대기"
            elif action=="review" and self.status=="review":
                labels={"empty":"빈칸","mixed":"이종품 불량","defect":"기타 불량","hold":"보류 · 투입 제외"}
                result=b.get("result")
                need(result in labels,"판정값을 확인하세요.")
                self.record(result,labels[result])
                self.advance()
            elif action=="reset" and self.status in ("done","paused","review","error","uncertain","setup") and b.get("checked") is True:
                self.cancel()
                self.photo=self.index=0
                self.status,self.message="setup","새 트레이를 촬영하세요."
                self.options,self.cells={},[]
                self.inspect()
            else:
                raise d9.Reply("현재 상태에서 사용할 수 없는 명령입니다.")
        except (Exception,SystemExit) as exc:
            self.cancel()
            reason=getattr(exc,"reason",str(exc))
            self.fault(reason)
            if self.status=="uncertain":
                self.cells[self.index]["kind"]="hold"
                self.message += " "+reason
            else:
                if self.cells and self.status!="done":
                    self.status="error"
                self.message=reason
        return self.state({})


class Handler(d9.Handler):
    def end_headers(self):
        self.send_header("X-Frame-Options","DENY")
        self.send_header("Content-Security-Policy","default-src 'self'; frame-ancestors 'none'; style-src 'self' 'unsafe-inline'; base-uri 'none'")
        super().end_headers()

    def do_GET(self):
        if not self._local_host():
            return self.send_error(403)
        if self.path=="/api/state":
            return self._call(Line.state,{},locked=True)
        if self.path=="/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if self.path.startswith("/api/image/scene?") and self.app.photo:
            return self._image("scene")
        if self.path not in ("/","/line.js","/line.css"):
            return self.send_error(404)
        super().do_GET()

    def do_POST(self):
        if self.headers.get("Origin")!="http://"+self.headers.get("Host",""):
            return self.send_error(403)
        super().do_POST()


def server(app,port):
    d9.APP_DIR=HERE/"public"
    d9.POST_ROUTES={"/api/line":Line.action}
    bound=type("LocalLine",(Handler,),{"app":app})
    http=d9.ThreadingHTTPServer((d9.HOST,port),bound)
    http.daemon_threads=False
    return http


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["real","check"])
    parser.add_argument("--no-browser",action="store_true")
    args=parser.parse_args()
    app=Line()
    if args.mode=="check":
        app.inspect()
        for t in app.tests:
            print(t["id"],t["status"],t["reason"])
        print(app.names)
        sys.exit(0 if app.valid() else 1)
    with server(app,d9.PORT) as http:
        url=f"http://{d9.HOST}:{d9.PORT}/"
        print("실제 장비 · 경로 확인 후 한 번에 한 개씩 동작합니다.",url,flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            print("서버 종료 요청 · 서버 종료는 장비 정지 기능이 아닙니다.")
        finally:
            with app.lock:
                app.worker.close()

