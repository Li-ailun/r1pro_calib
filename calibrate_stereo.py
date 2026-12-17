#!/usr/bin/env python3
"""从 GP600 原始左右图求解双目内外参、验收、输出两种分辨率校正映射。"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from capture import HEAD_TOPICS, RGB_SIZES
from capture_stereo import align_pair, is_duplicate
from solve import write
from target import detect, load_board, min_corners
from vision import View

DEFAULT_BOARD = Path(__file__).with_name("configs") / "gp600.json"


def read_pairs(folder, board, skew_ms):
    """按采集时配对的目录读取，拒绝换目、重用的图像和跨集合近重复姿态。"""
    if not 0 <= skew_ms <= 10:
        raise ValueError("时间差阈值须在 0–10 ms")
    sources, samples, manifest = {}, {}, []
    seen = {side: set() for side in HEAD_TOPICS}
    fingerprints = {side: set() for side in HEAD_TOPICS}
    for split, minimum in (("train", 15), ("valid", 5)):
        paths = sorted((folder / split).glob("*/pair.json"))
        paths = [p for p in paths if not p.parent.name.startswith(".")]
        if len(paths) < minimum:
            raise ValueError(f"{folder / split} 只有 {len(paths)} 对，至少需要 {minimum} 对。建议训练 35 对、验证 10 对")
        samples[split] = pairs = {s: [] for s in HEAD_TOPICS}
        print(f"核对 {split}，重新检测 {len(paths)} 对原图的角点…", flush=True)
        for index, path in enumerate(paths, 1):
            record = json.loads(path.read_text(encoding="utf8"))
            if record["board"] != board or record.get("split", split) != split:
                raise ValueError(f"{path} 板参数或训练/验证标记错误")
            eyes = {}
            for s, topic in HEAD_TOPICS.items():
                meta = record[s]
                t = meta["stamp_ns"]
                if type(t) is not int or t <= 0 or t in seen[s]:
                    raise ValueError(f"{path} {s} 时间戳无效或已用过")
                seen[s].add(t)
                image_path = path.parent / f"{s}.png"
                img = cv.imread(str(image_path), cv.IMREAD_COLOR)
                if img is None:
                    raise ValueError(f"无法读取 {image_path}")
                size = list(img.shape[1::-1])
                src = dict(size=size, topic=meta["topic"], frame_id=meta["frame_id"])
                if (src["topic"] != topic or size != [meta["width"], meta["height"]]
                        or tuple(size) != RGB_SIZES["head"] or src != sources.setdefault(s, src)):
                    raise ValueError(f"{image_path} 分辨率、话题或 frame_id 与原始 {s} 图不符")
                digest = hashlib.sha256(img).hexdigest()
                if digest in fingerprints[s]:
                    raise ValueError(f"{image_path} 与已使用的原图完全相同")
                fingerprints[s].add(digest)
                xyz, uv = detect(img, board)
                if len(uv) != min_corners(board):
                    raise ValueError(f"{image_path} 未完整检出棋盘，先复核此图像对")
                eyes[s] = View(path.parent.name, xyz, uv, meta)
            dt = abs(record["left"]["stamp_ns"] - record["right"]["stamp_ns"])
            if dt > skew_ms * 1e6:
                raise ValueError(f"{path} 双目时间差 {dt/1e6:.3f} ms 超限")
            left, right = eyes["left"], eyes["right"]
            right.uv = align_pair(left.uv, right.uv, board)
            if split == "valid" and any(is_duplicate(left.uv, v.uv, board) and
                                        is_duplicate(right.uv, w.uv, board)
                                        for v, w in zip(samples["train"]["left"], samples["train"]["right"])):
                raise ValueError(f"{path} 验证姿态与训练集重复，请另选新姿态")
            for s in HEAD_TOPICS:
                pairs[s].append(eyes[s])
            manifest.append(dict(split=split, pair=path.parent.name, skew_ns=dt))
            if index % 10 == 0:
                print(f"  {index}/{len(paths)}", flush=True)
    return samples, sources, manifest


def preview(args, maps, pair):
    """以同一张未参与拟合的双目图直观检查水平极线。"""
    output = []
    for side in HEAD_TOPICS:
        raw = cv.imread(str(args.root / "stereo" / "valid" / pair / f"{side}.png"))
        output.append(cv.remap(raw, maps[f"half_{side}_x"], maps[f"half_{side}_y"], cv.INTER_LINEAR))
    joined = np.hstack(output)
    for y in range(20, joined.shape[0], 40):
        cv.line(joined, (0, y), (joined.shape[1]-1, y), (0, 230, 40), 1, cv.LINE_AA)
    if not cv.imwrite(str(args.out / "epipolar_check.jpg"), joined):
        raise OSError("无法写入校正图预览")


def main():
    import stereo
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--board", type=Path, default=DEFAULT_BOARD)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--model", choices=["auto", "pinhole", "rational", "fisheye"], default="auto")
    p.add_argument("--max-skew-ms", type=float, default=5.)
    p.add_argument("--known-z", type=Path, help="可选 JSON，验证对目录名对应棋盘图案中心原始左目光轴 Z，单位米")
    args = p.parse_args()
    cv.setNumThreads(4)
    try:
        board = load_board(args.board)
        if board["type"] != "chessboard":
            raise ValueError("双目标定需要普通棋盘格")
        samples, sources, manifest = read_pairs(args.root / "stereo", board, args.max_skew_ms)
        result, maps = stereo.solve(samples["train"], samples["valid"], sources, board, args.model)
        result.update(pairs=manifest, board=board, max_skew_ms=args.max_skew_ms)
        args.out.mkdir(parents=True, exist_ok=True)
        for side, key in (("left", "head"), ("right", "head_right")):
            info = result[side]
            info.update(camera=key, board=board, square_mm=board["square_mm"],
                        sample_stamps_ns=[v.meta["stamp_ns"] for v in samples["train"][side]],
                        validation_stamps_ns=[v.meta["stamp_ns"] for v in samples["valid"][side]])
            print(f"{side}  {info['model']}  训练 RMS {info['rms_px']:.3f} px")
        check = result["verification"]
        if args.known_z and check["invalid_depth_points"] == 0:
            check["known_z"] = stereo.compare_known_z(check, json.loads(args.known_z.read_text(encoding="utf8")))
        print(f"基线 {result['baseline_m']*1000:.2f} mm，双目 RMS {result['stereo_rms_px']:.3f} px")
        print("独立验证", json.dumps({k: v for k, v in check.items() if k != "by_pair"},
                                     ensure_ascii=False, indent=2))
        if check["passed"] and not check["strict_passed"]:
            print("基础目标通过，但严格检查未通过，请检查 P95、逐对纵向误差和跨目重投影。")
        for warning in result.get("warnings", []):
            print(f"注意，{warning}")
        # 未通过时保留诊断与校正预览，但不覆盖任何在用参数。
        preview(args, maps, samples["valid"]["left"][0].name)
        if not check["passed"]:
            write(args.out / "stereo_rejected.json", result)
            p.error("双目验收未通过，未更新正式结果。请检查角点、板型、同步、标定范围和模型")
        temp = args.out / "rectify_maps.tmp.npz"
        np.savez_compressed(temp, **maps)
        result["maps_sha256"] = hashlib.sha256(temp.read_bytes()).hexdigest()
        temp.replace(args.out / "rectify_maps.npz")
        write(args.out / "head.json", result["left"])
        write(args.out / "head_right.json", result["right"])
        write(args.out / "stereo.json", result)
    except (ValueError, KeyError, OSError, RuntimeError, np.linalg.LinAlgError, cv.error) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
