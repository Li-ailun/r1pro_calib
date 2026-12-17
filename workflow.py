"""R1 Pro 两种棋盘的配置、数据目录和标定集隔离检查。"""
import json
from pathlib import Path

CONFIGS = Path(__file__).resolve().parent / "configs"
GP600 = CONFIGS / "gp600.json"
GP200 = CONFIGS / "gp200.json"


def board_path(stage, camera):
    return GP600 if camera == "head" and stage in ("intrinsics", "handeye") else GP200


def sample_dir(root, stage, camera, split="train"):
    if stage == "verify":
        return root / "extrinsics" / camera
    if stage == "handeye" or split == "valid":
        return root / stage / split / camera
    return root / stage / camera


def recorded_board(folder, fallback=None):
    from target import validate_board
    first = next(iter(sorted(folder.glob("*.png"))), None)
    if first is None:
        raise ValueError(f"{folder} 缺少样本")
    item = json.loads(first.with_suffix(".json").read_text(encoding="utf8"))
    return validate_board(item.get("board", fallback))


def stamps(views, excluded=()):
    ts = [v.meta["stamp_ns"] for v in views]
    if any(type(t) is not int or t <= 0 for t in ts) or len(set(ts)) != len(ts):
        raise ValueError("图像时间戳无效或重复")
    if set(ts).intersection(excluded):
        raise ValueError("混入了先前使用的图像，请另采新样本")
    return ts


def check_intrinsic_split(views, camera, split):
    """历史单目样本可能没有拆分字段。存在的标记不能与采集目录矛盾。"""
    expected = {"stage": "intrinsics", "camera": camera, "split": split}
    for v in views:
        if any(v.meta.get(k, value) != value for k, value in expected.items()):
            raise ValueError(f"{v.name} 的相机、阶段或训练/验证标记与 {camera} {split} 不符")
