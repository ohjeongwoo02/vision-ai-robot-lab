"""D9 앱의 촬영·검출·좌표변환을 빨리 돌리는 상주 프로세스. 앱(9_app.py)이 켤 때 함께 켜고 끈다. 직접 실행하지 않는다.

단계마다 Python을 새로 켜면 torch와 model.pt를 읽고 GPU를 준비하는 데 매번 10초가 넘게 걸린다(검출 계산은 0.2초쯤이다).
여기서는 한 번만 준비하고, 단계 스크립트(D5, D6)는 실행할 때마다 파일을 새로 읽는다. 그래서 TARGET 같은 값을 고치면 다음 실행에 반영된다.
D5 detector.py나 model.pt가 바뀌면 모델도 다시 읽는다. 카메라는 실제 장비 모드에서 앱을 켤 때 연결해 앱을 끌 때까지 유지한다(노트북 한 대가 카메라를 계속 쓴다).
찍지 못하면 한 번 새로 연결해 다시 찍는다.
"""

import importlib
import json
import os
import runpy
import signal
import subprocess
import sys
import threading
import traceback
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAMES = {"No module named 'mecheye'": " (카메라 SDK가 없다. 연습 노트북에서 real을 돌렸다면 정상이다)", "No module named": " (torch 같은 패키지가 없다. README 0. 준비 4번의 설치 명령을 실행하세요)"}


class Worker:
    """앱 쪽 손잡이. run()은 D8 2_run_all.py의 run_stage와 같은 값을 돌려준다: 통과하면 "", 멈추면 이유 한 줄."""

    def __init__(self, root: Path) -> None:
        self.root, self.lock, self.proc = root, threading.Lock(), None

    def _ask(self, **request) -> str:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
                self.proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(self.root)], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            try:
                self.proc.stdin.write(json.dumps(request).encode() + b"\n")
                self.proc.stdin.flush()
                line = self.proc.stdout.readline()
            except OSError:
                line = b""
            if not line:
                self.close()
                return "촬영·검출 프로세스가 꺼졌습니다. 다시 누르면 새로 켭니다. 앱을 띄운 터미널의 오류를 확인하세요"
            return json.loads(line)

    def warm_up(self, camera: bool = False) -> None:
        """모델을 미리 읽어 두고, camera이면 카메라에도 미리 연결한다. 앱을 켤 때 뒤에서 돌린다. 실패해도 촬영·검출할 때 이유가 나온다."""
        threading.Thread(target=lambda: self._ask(do="warm", camera=camera), daemon=True).start()

    def run(self, folder: Path, args: list[str], outputs: list[Path]) -> str:
        script = folder / args[0]
        if not script.exists():
            return f"{script.as_posix()}가 없습니다"
        if any("_" * 4 in line.split("#")[0] for line in script.read_text(encoding="utf-8").splitlines()):
            return f"{script.as_posix()}에 빈칸(밑줄 4개)이 남아 있습니다. 그 파일의 TODO 빈칸을 먼저 채우세요"
        for out in outputs:
            out.unlink(missing_ok=True)
        reason = self._ask(do="run", folder=str(folder), args=args)
        if reason:
            return reason
        missing = [out.as_posix() for out in outputs if not out.exists()]
        return f"출력 파일이 만들어지지 않았습니다: {', '.join(missing)}" if missing else ""

    def release_camera(self) -> None:
        """카메라 연결을 끊는다. 1_capture_scene.py를 따로 실행하기 전에 부른다."""
        if self.proc is not None and self.proc.poll() is None:
            self._ask(do="release")

    def close(self) -> None:
        if self.proc is not None:
            self.proc.kill()
            self.proc = None


def import_torchvision() -> None:
    """torchvision을 불러오는 동안 GPU도 함께 준비한다. 앱을 켠 뒤 첫 검출까지의 시간을 줄인다.

    shortcut: torchvision 0.26은 roi_align에서 함수 하나를 쓰려고 이 앱에 필요 없는 컴파일 기능(torch._dynamo, 약 2초)을 불러온다.
    그동안만 「컴파일 안 함」이라고 답하는 빈 모듈로 바꿔 둔다. torch나 torchvision 판을 바꾸면 검출 결과와 시간을 다시 확인한다.
    """
    import torch

    def warm_gpu() -> None:
        if torch.cuda.is_available():
            with torch.no_grad():
                torch.nn.Conv2d(3, 64, 7).cuda()(torch.zeros(1, 3, 800, 1000, device="cuda")).cpu()

    gpu = threading.Thread(target=warm_gpu, daemon=True)
    gpu.start()
    names = ("torch._dynamo", "torch._dynamo.utils")
    if not any(name in sys.modules for name in names):
        dynamo, utils = (types.ModuleType(name) for name in names)
        dynamo.utils, utils.is_compile_supported = utils, lambda _device_type: False
        sys.modules.update(zip(names, (dynamo, utils)))
        try:
            importlib.import_module("torchvision")
        finally:
            for name in names:
                sys.modules.pop(name, None)
    gpu.join()


class Stages:
    """상주 프로세스 쪽. 모델과 카메라를 들고 있다."""

    def __init__(self, root: Path) -> None:
        self.d5 = root / "D5"
        self.camera = self.model = self.stamp = None

    def _enter(self, folder: Path) -> None:
        os.chdir(folder)
        sys.path[0] = str(folder)

    def _ready_detector(self) -> None:
        """detector 모듈의 load_model을 이미 읽은 모델을 돌려주는 함수로 바꿔 둔다. 파일이 바뀌었으면 다시 읽는다."""
        files = [self.d5 / "detector.py", self.d5 / "model.pt"]
        stamp = [f.stat().st_mtime_ns if f.exists() else 0 for f in files]
        if stamp == self.stamp:
            return
        self.stamp = self.model = None
        sys.modules.pop("detector", None)
        detector = importlib.import_module("detector")
        load = detector.load_model

        def load_once(dev):
            if self.model is None:
                self.model = load(dev)
            return self.model

        detector.load_model = load_once
        self.stamp = stamp

    def warm(self, camera: bool = False) -> None:
        import numpy as np

        if camera:
            self._connect_early()

        self._enter(self.d5)
        import_torchvision()
        self._ready_detector()
        detector = sys.modules["detector"]
        dev = detector.device()
        model, _ = detector.load_model(dev)
        detector.detect(model, np.zeros((1024, 1280, 3), np.uint8), dev)  # GPU는 첫 계산만 몇 초 걸린다

    def _connect_early(self) -> None:
        """카메라에 미리 연결한다. 실패하면 알리기만 한다. 첫 촬영 때 다시 연결해 본다."""
        self._enter(self.d5)
        try:
            self.camera = importlib.import_module("1_capture_scene").connect_saved()
            print("카메라에 연결했습니다. 앱을 끌 때까지 연결을 유지합니다.", file=sys.stderr)
        except (SystemExit, Exception) as e:  # 카메라 SDK가 없거나 카메라가 꺼져 있어도 모델 준비는 이어 한다
            print(f"카메라에 미리 연결하지 못했습니다: {str(e).rstrip('.')}. 「촬영」을 누를 때 다시 연결해 봅니다.", file=sys.stderr)

    def release(self) -> None:
        if self.camera is not None:
            self.camera.disconnect()
            self.camera = None

    def _capture_now(self) -> None:
        """1_capture_scene.py now와 같은 일을 하되 카메라 연결을 유지한다. 찍지 못하면 한 번 새로 연결해 다시 찍는다."""
        sys.modules.pop("1_capture_scene", None)
        scene = importlib.import_module("1_capture_scene")
        scene.prepare_now()
        for _ in range(2):
            if self.camera is None:
                self.camera = scene.connect_saved()
            if scene.shoot(self.camera):
                return
            self.release()
        raise SystemExit("카메라가 사진을 찍지 못했습니다. 카메라 전원과 케이블을 확인하세요")

    def run(self, folder: str, args: list[str]) -> None:
        self._enter(Path(folder))
        if args in (["1_capture_scene.py", "now"], ["../D9/recapture.py"]):  # recapture.py도 입력 없이 찍는 일이라 연결을 유지하며 찍는다
            self._capture_now()
            return
        if Path(folder) == self.d5 and args[0] in ("2_pick_target.py", "../D9/detect_all.py"):  # detect_all.py는 2_pick_target.py를 통해 detector.load_model을 부른다
            self._ready_detector()
        sys.argv = args
        runpy.run_path(args[0], run_name="__main__")

    def answer(self, request: dict) -> str:
        """요청 하나를 하고 "" 또는 멈춘 이유 한 줄을 돌려준다."""
        try:
            do = request.pop("do")
            {"warm": self.warm, "release": self.release, "run": self.run}[do](**request)
        except SystemExit as e:
            if e.code in (None, 0):
                return ""
            lines = [line for line in str(e.code).splitlines() if line.strip()]
            return lines[-1] if lines else "이유 없이 멈췄습니다"
        except Exception as e:
            traceback.print_exc()
            reason = f"{type(e).__name__}: {e}"
            return reason + next((why for text, why in NAMES.items() if text in reason), "")
        return ""


def main() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C는 앱이 받는다. 앱이 끝나면 입력이 닫혀 여기도 끝난다
    replies = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # 답은 replies로만 보낸다. 스크립트와 카메라 SDK가 찍는 글은 앱을 띄운 터미널로 간다
    sys.stdout = sys.stderr
    requests = os.fdopen(os.dup(0), "rb")
    sys.stdin = open(os.devnull, encoding="utf-8")  # 스크립트가 input()으로 앱의 요청을 읽어 버리지 않게 한다
    stages = Stages(Path(sys.argv[1]))
    for line in requests:
        reply = stages.answer(json.loads(line))
        replies.write(json.dumps(reply).encode() + b"\n")
        replies.flush()
    stages.release()


if __name__ == "__main__":
    main()
