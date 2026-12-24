"""「전체 계획」 검출 단계(detect_all.py) 시간을 잰다. 새 프로세스 하나 = 앱을 한 번 켠 것: 준비(warm) → 검출 5번.

실행: code/D9에서 python bench_detect_all.py ..   (D5/captures에 scene_color.png, scene_depth.tiff가 있어야 한다)
결과: 시간과 captures/plan 결과의 md5를 JSON 한 줄로 낸다. 고치기 전·후 md5가 같으면 결과 파일이 같다.
"""
import sys, time, json, os, io, contextlib, hashlib
from pathlib import Path
root = Path(sys.argv[1]).resolve(); sys.path.insert(0, str(root / "D9"))
from stage_worker import Stages
st = Stages(root)
t = time.perf_counter(); st.warm(); warm = time.perf_counter() - t
runs = []
for i in range(5):
    with contextlib.redirect_stdout(io.StringIO()):
        t = time.perf_counter(); r = st.answer({"do": "run", "folder": str(root / "D5"), "args": ["../D9/detect_all.py"]}); runs.append(time.perf_counter() - t)
    assert r == "", r
plan = root / "D5" / "captures" / "plan"
digest = hashlib.md5(b"".join(p.read_bytes() for p in sorted(plan.rglob("*")) if p.is_file())).hexdigest()
print(json.dumps({"warm": warm, "runs": runs, "plan_md5": digest, "files": sorted(str(p.relative_to(plan)) for p in plan.rglob("*") if p.is_file())}))
