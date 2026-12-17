"""按原始分辨率读入样本。外参的普通棋盘格必须有物理原点标注。"""
from dataclasses import dataclass
import json

import cv2 as cv
import numpy as np

from target import detect, min_corners, orient_corners


@dataclass
class View:
    name: str
    xyz: np.ndarray
    uv: np.ndarray
    meta: dict


def read_sample(path, board):
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    if "board" in meta and meta["board"] != board:
        raise ValueError(f"{path} 采集时的标定板与当前配置不一致，请检查板型、角点数和单格尺寸")
    img = cv.imread(str(path), cv.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"{path} 读取失败")
    h, w = img.shape[:2]
    if (meta.get("width", w), meta.get("height", h)) != (w, h):
        raise ValueError(f"{path} 尺寸与采集记录不符")
    return img, meta


def load_views(folder, board, intr=None, *, require_origin=True):
    """内参无需指定棋盘方向。外参和验收按点击的同一物理内角点对齐。"""
    files = sorted(folder.glob("*.png"))
    if not files:
        raise ValueError(f"{folder} 中没有 PNG 样本")
    source = None
    views = []
    for path in files:
        img, meta = read_sample(path, board)
        current = dict(size=list(img.shape[1::-1]), topic=meta["topic"], frame_id=meta["frame_id"])
        if (source and current != source) or (intr and current != intr["source"]):
            raise ValueError(f"{path} 分辨率、话题或 frame_id 与该路其他样本或内参不一致")
        source = current
        xyz, uv = detect(img, board)
        if len(uv) < min_corners(board) or np.linalg.matrix_rank(xyz[:, :2] - xyz[0, :2]) < 2:
            print(f"跳过 {path}，角点不足或共线")
            continue
        if intr and require_origin and board["type"] == "chessboard":
            if meta.get("origin_uv") is None:
                args = f"--root {folder.parents[1]}"
                if folder.parent.name in ("train", "valid"):
                    args = f"--stage handeye --split {folder.parent.name} --root {folder.parents[2]}"
                raise ValueError(f"{path} 缺少棋盘原点，请先运行 python3 label.py {args}")
            try:
                uv = orient_corners(uv, board, meta["origin_uv"])
            except ValueError as e:
                raise ValueError(f"{path} 原点标注无效，使用 label.py --redo 重新标注。{e}") from e
        views.append(View(path.name, xyz, uv, meta))
    if not views:
        raise ValueError(f"{folder} 无有效角点")
    return views, source
