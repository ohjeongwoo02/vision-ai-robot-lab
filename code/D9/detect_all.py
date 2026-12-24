"""D9 앱 「전체 계획」의 검출 단계 — 찍은 장면에서 물체를 모두 찾아 클래스마다 목표 파일을 하나씩 만든다.

앱이 code/D5 폴더에서 실행한다: python ../D9/detect_all.py   (직접 실행하지 않는다)
- D5 2_pick_target.py를 그대로 쓴다. 파일은 고치지 않고, 메모리에서 TARGET만 클래스마다 바꿔 부른다
- 모델은 한 번만 돌린다. 같은 클래스가 여러 개면 2_pick_target.py와 같이 점수가 가장 높은 것 하나를 고른다
- 장면 사진 읽기와 물체 측정도 처음 한 번만 하고 클래스마다 다시 쓴다(결과는 매번 계산할 때와 같다)
결과: captures/plan/plan.json = [{class, name, count, dir} 또는 {class, name, count, reason}], captures/plan/<클래스 번호>/ 에 target.json, target_mask.png, target.png. 물체가 하나도 없으면 plan.json은 []다
"""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

PLAN = Path("captures/plan")
KEEP = (Path("target.json"), Path("captures/target_mask.png"), Path("captures/target.png"))


def load_pick():
    """D5 2_pick_target.py. 모델 읽기와 검출은 처음 한 번만 하고 결과를 다시 쓴다."""
    sys.path.insert(0, str(Path.cwd()))
    spec = importlib.util.spec_from_file_location("d5_pick_target", "2_pick_target.py")
    pick = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pick)
    model = pick.load_model(pick.device())
    detect, found = pick.detect, []

    def detect_once(*args):
        if not found:
            found.append(detect(*args))
        return found[0]

    pick.load_model, pick.detect = lambda _dev: model, detect_once
    reuse_reads_and_measures(pick)
    return pick, model[1], found


class _ReadOnce:
    """pick 안의 cv2 대신 쓴다. imread만 같은 파일·같은 옵션이면 처음 읽은 사진을 돌려주고, 나머지는 cv2 그대로다."""

    def __init__(self, cv2) -> None:
        self._cv2, self._read = cv2, {}

    def __getattr__(self, name):
        return getattr(self._cv2, name)

    def imread(self, path, *flags):
        key = (str(path), flags)
        if key not in self._read:
            self._read[key] = self._cv2.imread(path, *flags)
        return self._read[key]


def reuse_reads_and_measures(pick) -> None:
    """클래스마다 pick.main()을 다시 부르므로, 장면 사진 읽기와 물체 측정(measure)은 처음 한 번만 하고 다시 쓴다.
    규칙(측정·목표 고르기·ROI)은 2_pick_target.py 한 곳에 그대로 있다. 이름이 바뀌어 못 바꿔 끼우면 예전처럼 매번 계산한다(느릴 뿐 결과는 같다)."""
    if not hasattr(pick, "cv2") or not hasattr(pick, "measure"):
        return
    pick.cv2 = _ReadOnce(pick.cv2)
    measure, measured = pick.measure, {}

    def measure_once(mask, depth):
        # 같은 검출 결과(detect_once)의 같은 마스크면 메모리 위치가 같다. 마스크 배열을 하나씩 꺼낼 때마다 새 객체가 생겨 id로는 못 알아본다
        key = (mask.__array_interface__["data"][0], mask.shape, mask.strides, id(depth))
        if key not in measured:
            measured[key] = (measure(mask, depth), mask, depth)  # mask, depth를 붙잡아 두어 id가 다른 배열에 다시 쓰이지 않게 한다
        return measured[key][0]

    pick.measure = measure_once


def main() -> None:
    shutil.rmtree(PLAN, ignore_errors=True)
    pick, classes, found = load_pick()
    try:
        pick.main()
    except SystemExit:  # TARGET 물체가 장면에 없어도 된다. 검출까지 못 갔으면 그 이유로 멈춘다
        if not found:
            raise
    labels = [int(label) for label in found[0][1]]
    plan = []
    for label in sorted(set(labels)):
        item = {"class": label, "name": classes[label], "count": labels.count(label)}
        pick.TARGET = label
        try:
            pick.main()
        except SystemExit as e:
            plan.append({**item, "reason": str(e)})
            continue
        folder = PLAN / str(label)
        folder.mkdir(parents=True)
        for path in KEEP:
            shutil.copy(path, folder / path.name)
        plan.append({**item, "dir": folder.as_posix()})
    PLAN.mkdir(parents=True, exist_ok=True)
    (PLAN / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
