"""多轮腕部手眼样本。每轮有独立的固定板位，所有轮共用同一侧的内参。"""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import cv2 as cv

import capture
import handeye as he
import lens
import mounts
from target import validate_board
import vision
from workflow import recorded_board, sample_dir, stamps


@dataclass
class Session:
    root: Path
    board: dict
    train: list[vision.View]
    valid: list[vision.View]


def _split(folder, arm, split, board, intr, used_stamps, images):
    expected = mounts._paired_images(folder)
    minimum = 16 if split == "train" else 3
    if len(expected) < minimum:
        raise ValueError(f"{folder} 仅有 {len(expected)} 张，至少需要 {minimum} 张")
    if board is None:
        board = recorded_board(folder)
    views, _ = vision.load_views(folder, board, intr)
    missing = expected - {v.name for v in views}
    if missing:
        raise ValueError(f"{folder} 不能跳过未识别的棋盘图 {'、'.join(sorted(missing))}")
    used_stamps.update(stamps(views, used_stamps))
    for v in views:
        path = folder / v.name
        m = v.meta
        if (m.get("stage"), m.get("split"), m.get("camera")) != ("handeye", split, arm):
            raise ValueError(f"{path} 的阶段、训练验证分组或相机标记不符")
        if m.get("board") != board:
            raise ValueError(f"{path} 缺少一致的标定板记录")
        # 仅检查文件名、时间戳或 PNG 文件哈希会漏掉重新编码的同一帧。
        img = cv.imread(str(path), cv.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"{path} 读取失败")
        digest = hashlib.sha256(img).digest()
        if digest in images:
            raise ValueError(f"重复图像 {path} 与 {images[digest]} 的像素相同")
        images[digest] = path
    return sorted(views, key=lambda v: v.meta["stamp_ns"])


def load(robot, arm, roots, intr) -> list[Session]:
    """按采集根目录分轮读取。时间戳、相机和原图跨轮检查，板位与躯干按轮检查。"""
    if arm not in he.WRISTS or intr.get("camera") != arm:
        raise ValueError(f"请传入 {arm} 同侧腕部相机内参")
    source = intr["source"]
    if source["topic"] != capture.IMAGES[arm] or source["size"] != list(capture.RGB_SIZES[arm]):
        raise ValueError(f"{arm} 腕内参来源的话题或分辨率不匹配")
    lens.validate_model(intr, source["size"])
    if validate_board(intr["board"])["square_mm"] != intr["square_mm"]:
        raise ValueError(f"{arm} 腕内参中的标定板尺寸不一致")
    used_stamps = set(intr["sample_stamps_ns"]) | set(intr.get("validation_stamps_ns", []))
    images = {}
    sessions = []
    for root in map(Path, roots):
        train_dir, valid_dir = (sample_dir(root, "handeye", arm, part) for part in ("train", "valid"))
        board = sessions[0].board if sessions else None
        train = _split(train_dir, arm, "train", board, intr, used_stamps, images)
        board = train[0].meta["board"]
        valid = _split(valid_dir, arm, "valid", board, intr, used_stamps, images)
        mounts.check_orientation(train + valid, board)
        mounts.check_static_torso(train + valid)
        mounts.check_wrist_samples(robot, arm, train, valid)
        sessions.append(Session(root, board, train, valid))
    if not sessions:
        raise ValueError("请提供至少一轮腕部手眼数据")
    return sessions
