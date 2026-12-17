#!/usr/bin/env python3
"""为未点选棋盘原点的外参图片离线补标。每张点击同一个物理内角点。"""
import argparse
import json
import os
from pathlib import Path

import cv2 as cv
import numpy as np

from target import detect, load_board, min_corners, orient_corners, origin_choices
from vision import read_sample
from workflow import recorded_board, sample_dir


def label(path, board, redo):
    image, meta = read_sample(path, board)
    if not redo and meta.get("origin_uv") is not None:
        return True
    _, uv = detect(image, board)
    if len(uv) < min_corners(board):
        print(f"跳过 {path}，角点不完整")
        return True
    h, w = image.shape[:2]
    scale = min(1280 / w, 840 / h, 1.5)
    preview = cv.resize(image, (round(w * scale), round(h * scale)))
    ratio = np.array([preview.shape[1] / w, preview.shape[0] / h])
    for p in origin_choices(uv, board):
        xy = tuple(np.rint(p * ratio).astype(int))
        cv.circle(preview, xy, 10, (0, 220, 255), 2, cv.LINE_AA)
    if meta.get("origin_uv") is not None:
        xy = tuple(np.rint(meta["origin_uv"] * ratio).astype(int))
        cv.circle(preview, xy, 6, (0, 220, 0), 2, cv.LINE_AA)
    window = "R1 Pro - click the same physical corner | q to stop"
    click = []

    def on_mouse(event, x, y, flags, param):
        if event == cv.EVENT_LBUTTONDOWN:
            click.append(([x, y] / ratio).tolist())

    print(f"请点选 {path} 内角点阵列四角中固定的那一个")
    cv.imshow(window, preview)
    cv.setMouseCallback(window, on_mouse)
    while True:
        if cv.waitKey(30) in (27, ord("q")) or cv.getWindowProperty(window, cv.WND_PROP_VISIBLE) < 1:
            return False
        if click:
            point = click.pop()
            try:
                orient_corners(uv, board, point)
            except ValueError as e:
                print(e)
                continue
            meta["origin_uv"] = point
            dest = path.with_suffix(".json")
            tmp = dest.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
            tmp.replace(dest)
            return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera", nargs="?", choices=["head", "head_right", "left", "right"])
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--stage", choices=["handeye", "extrinsics"], default="extrinsics")
    parser.add_argument("--split", choices=["train", "valid"], default="train")
    parser.add_argument("--board", type=Path, help="缺省时使用各路采集记录中的棋盘尺寸")
    parser.add_argument("--redo", action="store_true", help="也重新标注已点过的照片，绿色圆圈表示原标注")
    args = parser.parse_args()
    cv.setNumThreads(2)
    try:
        if not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
            parser.error("离线补标需要图形桌面，请在有桌面的电脑上运行")
        folder = sample_dir(args.root, args.stage, "", args.split)
        paths = sorted(folder.glob(f"{args.camera or '*'}/*.png"))
        if not paths:
            parser.error(f"{folder} 中找不到对应的外参图片")
        print("每张图点击同一个实体角点，自动保存并切换下一张。按 q 可暂停，重新运行可继续。")
        boards = {}
        for path in paths:
            if path.parent not in boards:
                boards[path.parent] = load_board(args.board) if args.board else recorded_board(path.parent)
            board = boards[path.parent]
            if board["type"] != "chessboard":
                parser.error("仅普通棋盘格需要点选原点")
            if not label(path, board, args.redo):
                return
        print("已处理所选图片。")
    except (OSError, ValueError, cv.error) as exc:
        parser.error(str(exc))
    finally:
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
