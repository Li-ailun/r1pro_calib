#!/usr/bin/env python3
"""离线从原图重算 R1 Pro 单目内参、躯干和双腕手眼外参，并用独立样本验收。"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

import handeye as he
import lens
from target import load_board, validate_board
from vision import load_views
from workflow import board_path, check_intrinsic_split, recorded_board, sample_dir, stamps as sample_stamps
import wrist_intrinsics
import mounts


def write(path, result):
    payload = json.dumps(result, allow_nan=False, indent=2, ensure_ascii=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(payload, encoding="utf8")
    tmp.replace(path)
    print(f"已写入 {path}")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def intrinsics(args):
    results = {}
    for cam in (he.KEYS if args.camera == "all" else [args.camera]):
        board = load_board(args.board or board_path("intrinsics", cam))
        print(f"正在检测 {cam} 内参图像…", flush=True)
        views, source = load_views(args.root / "intrinsics" / cam, board)
        check_intrinsic_split(views, cam, "train")
        result = lens.calibrate(views, source, args.model, board["square_mm"])
        result.update(camera=cam, board=board, sample_stamps_ns=sample_stamps(views))
        print(f"{cam}  {result['model']}  有效 {len(views)} 张  重投影 RMS {result['rms_px']:.3f} px"
              f"  三折 RMS {result['holdout_rms_px']:.3f} px")
        valid = sample_dir(args.root, "intrinsics", cam, "valid")
        if cam in he.WRISTS and (valid.is_dir() or board["type"] == "chessboard" or args.wrist_source == "camera-info"):
            result, report = wrist_intrinsics.compare(cam, valid, result, args.reference, args.wrist_source)
            results[f"{cam}_comparison"] = report
        print("K =\n", np.array(result["K"]), "\nD =", np.array(result["D"]))
        results[cam] = result
    for name, result in results.items():
        write(args.out / f"{name}.json", result)


def check_intrinsics(intr):
    for cam, item in intr.items():
        board = validate_board(item.get("board"))
        if item.get("camera") != cam or item["square_mm"] != board["square_mm"]:
            raise ValueError(f"{cam} 内参的相机名或标定板元数据不匹配")
        lens.validate_model(item, item["source"]["size"])


def check_facing(views, board):
    """同一面上的固定原点不会在视图之间改变二维坐标轴的手性。"""
    if he.head_arm(views):
        for group in views.values():
            mounts.check_orientation(group, board)
    else:
        mounts.check_orientation([v for group in views.values() for v in group], board)


def batch(root, intr, board, seen, validating):
    views, poses, quality = {}, {}, {}
    for cam, info in intr.items():
        folder = root / "extrinsics" / cam
        views[cam], _ = load_views(folder, board, info)
        stamps = [v.meta["stamp_ns"] for v in views[cam]]
        if any(type(t) is not int or t <= 0 for t in stamps) or len(set(stamps)) != len(stamps):
            raise ValueError(f"{folder} 图像时间戳无效或重复")
        if set(stamps).intersection(seen[cam]):
            if validating:
                raise ValueError(f"{cam} 验收混入了标定用的图像，请另采一组")
            raise ValueError(f"{cam} 不同板位混入了相同的样本")
        seen[cam].extend(stamps)
        poses[cam] = [lens.pose(v, info) for v in views[cam]]
        errs = {v.name: lens.rms(lens.project(v.xyz, T, info) - v.uv)
                for v, T in zip(views[cam], poses[cam])}
        quality[cam] = errs
        print(f"{folder}  有效 {len(errs)} 张  单图 PnP 最大 RMS {max(errs.values()):.3f} px")
    check_facing(views, board)
    return views, poses, quality


def extrinsics(args):
    validating = args.stage == "verify"
    path = args.out / "extrinsics.json"
    model_hash = hashlib.sha256(args.urdf.read_bytes()).hexdigest()
    robot = he.Robot(args.urdf)
    if validating:
        saved = read(path)
        if saved["urdf_sha256"] != model_hash:
            raise ValueError("验收与标定使用的 URDF 不一致")
        intr = saved["intrinsics"]
        stamps = {s: saved["sample_stamps_ns"][s] + i["sample_stamps_ns"]
                  + i.get("validation_stamps_ns", []) for s, i in intr.items()}
    else:
        intr = {s: read(args.out / f"{s}.json") for s in he.KEYS}
        stamps = {s: [] for s in he.KEYS}
    check_intrinsics(intr)
    board = recorded_board(args.root / "extrinsics" / "head", intr["head"]["board"])
    views, poses, quality = batch(args.root, intr, board, stamps, validating)
    if validating and saved.get("head_mode") == "torso":
        if any(v.meta.get("stage") != "verify" or v.meta.get("camera") != c
               for c, batch_views in views.items() for v in batch_views):
            raise ValueError("综合验收请使用 capture.py verify 的独立数据")
        pairs = mounts.verify_common(robot, views, poses, saved["transforms"])
        for key, stats in pairs.items():
            report(key, stats)
        write(args.root / "verification.json",
              dict(pairs=pairs, pnp_rms_px=quality, component_goals_met=saved["component_goals_met"],
                   cross_camera_goals_met=all(r["passed"] for r in pairs.values()),
                   extrinsics_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        return
    if validating:
        checks = he.verify(robot, views, poses, saved["transforms"])
        for side, results in checks.items():
            mm, deg = [[r[k] for r in results.values()] for k in ("mm", "deg")]
            print(f"{side} 对头部  中位差 {np.median(mm):.2f} mm / {np.median(deg):.3f}°"
                  f"  最大差 {max(mm):.2f} mm / {max(deg):.3f}°")
        write(args.root / "verification.json",
              dict(vs_head=checks, pnp_rms_px=quality, extrinsics_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        return
    extra = []
    for idx, root in enumerate(args.extra_root, start=2):
        obs, cs, errs = batch(root, intr, board, stamps, False)
        extra.append((obs, cs))
        quality.update({f"{s}_{idx}": e for s, e in errs.items()})
    transforms, stats = he.solve(robot, views, intr, poses, extra)
    print("头部独立手眼标定" if stats["head_arm"] else "三路固定板联合标定")
    angle = robot.head_rotation_gap(np.asarray(transforms[he.KEYS["head"]]))
    if angle is not None:
        stats["head_vs_urdf_deg"] = angle
        if angle > 45:
            print(f"警告，头部光学系与 URDF 的 camera_head_left_link 方向相差 {angle:.1f}°。"
                  "请复核头部和腕部是否点选同一物理原点，并确认模型坐标轴约定。")
    for key, s in stats.items():
        if key.startswith("left_vs_right"):
            print(f"{key}  联合优化前两腕估计的板位姿差 {s['mm']:.2f} mm / {s['deg']:.3f}°")
        elif isinstance(s, dict) and "fit_rms_px" in s:
            print(f"{key}  板位姿中位偏差 {s['median_mm']:.2f} mm / {s['median_deg']:.3f}°"
                  f"  外参重投影 RMS {s['fit_rms_px']:.3f} px")
    print("请用新板位和新腕姿验收。")
    write(path, dict(convention="T_A_B maps B to A, metres, optical x right y down z forward",
                     urdf=str(args.urdf.resolve()), urdf_sha256=model_hash,
                     transforms=transforms, intrinsics=intr, diagnostics=stats,
                     roots=[str(p.resolve()) for p in [args.root, *args.extra_root]],
                     pnp_rms_px=quality, sample_stamps_ns=stamps))


def report(key, stats):
    median, worst = stats["median"], stats["max"]
    print(f"{key}  {stats['count']} 个样本，中位差 {median['mm']:.2f} mm / {median['deg']:.3f}°"
          f"  最大差 {worst['mm']:.2f} mm / {worst['deg']:.3f}°"
          f"  目标 {mounts.MAX_MM:g} mm、{mounts.MAX_DEG:g}° {'通过' if stats['passed'] else '未通过'}")


def report_wrist(cam, result):
    label = "左腕" if cam == "left" else "右腕"
    train, valid = result["training"], result["validation"]
    print(f"{label}  训练 {train['count']} 张，双轴覆盖 {train['rotation_spread_deg']:.2f}°"
          f"  训练重投影 RMS {train['fit_rms_px']:.3f} px")
    print(f"{he.KEYS[cam]}  从 RGB 光学系到同侧夹爪本体，平移单位米")
    print(np.array(result["transforms"][he.KEYS[cam]]))
    print(f"{label}  独立验证，检查固定棋盘在 torso_link4 下的位姿差")
    for index, (name, row) in enumerate(valid["board_deviation_by_image"].items(), 1):
        reasons = []
        if row["mm"] > mounts.MAX_MM:
            reasons.append("平移超限")
        if row["deg"] > mounts.MAX_DEG:
            reasons.append("旋转超限")
        print(f"  {index:02d}  {name}  {row['mm']:.3f} mm / {row['deg']:.4f}°"
              f"  {'、'.join(reasons) or '通过'}")
    report(f"{label}  正式结果（Park + 像素优化）", valid)
    report(f"{label}  仅 Park 对照（不替换正式矩阵）", result["park_only"]["validation"])
    if not valid["passed"]:
        print(f"{label} 未通过，请复核超限帧的棋盘原点、固定板位和关节反馈。保留现有验证图。")


def handeye(args):
    robot = he.Robot(args.urdf)
    model_hash = hashlib.sha256(args.urdf.read_bytes()).hexdigest()
    cameras = {"all": he.KEYS, "wrists": he.WRISTS}.get(args.camera, [args.camera])
    for cam in cameras:
        if cam in he.WRISTS:
            print(f"正在读取 {cam} 腕部手眼数据 {args.root / 'handeye'} …", flush=True)
        info = read(args.out / f"{cam}.json")
        check_intrinsics({cam: info})
        result = mounts.calibrate(robot, args.root, cam, info, model_hash)
        if cam in he.WRISTS:
            report_wrist(cam, result)
        else:
            print(f"{cam}  训练重投影 RMS {result['training']['fit_rms_px']:.3f} px")
            report(cam, result["validation"])
        if (result.get("head_vs_urdf_deg") or 0) > 45:
            print("警告，头部安装方向与 URDF 相差超过 45°，请核对坐标轴和反馈")
        write(args.out / f"handeye_{cam}.json", result)
    if args.camera == "all":
        combine(args)


def combine(args):
    parts = {cam: read(args.out / f"handeye_{cam}.json") for cam in he.KEYS}
    intr = {cam: read(args.out / f"{cam}.json") for cam in mounts.STEREO_KEYS}
    check_intrinsics(intr)
    result = mounts.combine(parts, read(args.out / "stereo.json"), intr, args.urdf)
    if not result["component_goals_met"]:
        print("注意，至少一项单目、双目或手眼验收未达到初步目标，请复核后再使用")
    write(args.out / "extrinsics.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage in ("intrinsics", "handeye", "combine", "extrinsics", "verify"):
        p = stages.add_parser(stage)
        p.add_argument("--root", type=Path, default=Path("validation" if stage == "verify" else "data"))
        p.add_argument("--out", type=Path, default=Path("results"), help="标定参数目录")
        if stage == "intrinsics":
            p.add_argument("camera", choices=[*he.KEYS, "all"], nargs="?", default="all")
            p.add_argument("--board", type=Path, help="默认头部 GP600、双腕 GP200")
            p.add_argument("--reference", type=Path, default=wrist_intrinsics.REFERENCE,
                           help="保存的 CameraInfo 对照文件，默认 reference/rgb_intrinsics.json")
            p.add_argument("--wrist-source", choices=["calibrated", "camera-info", "auto"], default="calibrated",
                           help="默认使用本次重新标定的结果，auto 按留出误差选择")
            p.add_argument("--model", choices=["auto", "pinhole", "rational", "fisheye"], default="auto")
        else:
            p.add_argument("--urdf", type=Path, default=he.DEFAULT_URDF)
        if stage == "handeye":
            p.add_argument("camera", choices=[*he.KEYS, "wrists", "all"], nargs="?", default="all",
                           help="wrists 仅求解左右腕，all 同时重算头部并合并")
        if stage == "extrinsics":
            p.add_argument("--extra-root", action="append", type=Path, default=[],
                           help="另一固定板位的采集根目录，可重复指定，需包含三路图像")
    args = parser.parse_args()
    cv.setNumThreads(2)
    try:
        if args.stage == "intrinsics":
            intrinsics(args)
        elif args.stage == "handeye":
            handeye(args)
        elif args.stage == "combine":
            combine(args)
        else:
            extrinsics(args)
    except (OSError, ValueError, KeyError, RuntimeError, cv.error, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
