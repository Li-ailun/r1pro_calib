#!/usr/bin/env python3
"""R1 Pro 四路共板验收。采集 3 × 16 张原图后自动比较 rigid 与 joint，支持独立离线复算。"""
import argparse
import os
from pathlib import Path

import cv2 as cv
import numpy as np

import capture
import common_report
from common_session import BOARD, COUNTS, NAMES, SITES, VERSIONS, Guide, Session, intrinsic, rc
import handeye as he
import lens
import mounts
from solve import write
from vision import load_views
from workflow import sample_dir
from wrist_model import metrics


# 每一个目标观测和该板位参考相机的平均位姿比较。没有跨板位平均，也不穷举帧对。
PAIRS = {
    "head_repeatability": ("head", "head"),
    "head_right_vs_head": ("head_right", "head"),
    "left_vs_head": ("left", "head"),
    "right_vs_head": ("right", "head"),
    "right_vs_left": ("right", "left"),
    "left_repeatability": ("left", "left"),
    "right_repeatability": ("right", "right"),
}


def observations(session):
    """每张图只做一次角点检测和 PnP。任何缺帧都停止，不选择性跳过。"""
    result = {}
    for site, name in SITES.items():
        print(f"正在复核{name}板位的原图和关节反馈…", flush=True)
        samples = result[site] = []
        for cam, count in COUNTS.items():
            folder = sample_dir(session.root/site, "verify", cam)
            info = intrinsic(cam)
            views, _ = load_views(folder, BOARD, info)
            if len(views) != count:
                raise ValueError(f"{folder} 有效图像不足 {count} 张，请检查角点与原点")
            for v in sorted(views, key=lambda v: v.meta["index"]):
                m = v.meta
                C = lens.pose(v, info)
                rms = lens.rms(lens.project(v.xyz, C, info) - v.uv)
                samples.append((m, C, rms))
    return result


def evaluate(samples, model):
    poses = {cam: {} for cam in COUNTS}
    rows = []
    for m, C, rms in samples:
        cam, ts = m["camera"], m["stamp_ns"]
        image = f"{ts}.png"
        torso = m["torso"]
        pose = model.pose(NAMES[cam], torso["q"], m.get("q"))
        T = poses[cam][image] = pose.torso_camera @ C
        rows.append(dict(camera=cam, image=image, index=m["index"], xyz_mm=(T[:3, 3]*1000).tolist(),
                         outside_training=pose.outside_training, pnp_rms_px=rms,
                         arm_ms=abs(ts-m["joint_stamp_ns"])/capture.MS if cam in capture.ARMS else None,
                         torso_ms=abs(ts-torso["joint_stamp_ns"])/capture.MS, T_torso_board=T.tolist()))
    means = {cam: he.average(list(group.values())) for cam, group in poses.items()}
    for row in rows:
        T = poses[row["camera"]][row["image"]]
        row.update(he.error(means["head"], T),
                   delta_mm=((T[:3, 3]-means["head"][:3, 3])*1000).tolist())
    stats = {key: metrics({name: he.error(means[ref], T) for name, T in poses[cam].items()})
             for key, (cam, ref) in PAIRS.items()}
    return rows, stats


def compare(sites, digest, models):
    report = dict(frame="torso_link4", pack_sha256=digest, board=BOARD,
                  limits=dict(mm=mounts.MAX_MM, deg=mounts.MAX_DEG), sites={}, overall={})
    for site in SITES:
        block = report["sites"][site] = dict(poses={}, metrics={})
        for version in VERSIONS:
            rows, stats = evaluate(sites[site], models[version])
            block["poses"][version] = rows
            block["metrics"][version] = stats
    for version in VERSIONS:
        overall = report["overall"][version] = {}
        for key, (cam, _) in PAIRS.items():
            overall[key] = metrics({f"{site}/{cam}/{file}": e
                                    for site, block in report["sites"].items()
                                    for file, e in block["metrics"][version][key]["by_image"].items()})
    return report


def write_report(root, report):
    html = common_report.render(report)
    write(root/"comparison.json", report)
    path = root/"comparison.html"
    tmp = path.with_suffix(".html.tmp")
    tmp.write_text(html, encoding="utf8")
    tmp.replace(path)
    print(f"交互报告  {path.resolve()}")


def verify(root):
    session = Session(root)
    pending = next(session.remaining(), None)
    if pending:
        site, cam = pending
        raise ValueError(f"采集未完成，下一组为{SITES[site]}板位 {NAMES[cam]}，请用同一 --root 续拍")
    models = {key: rc.Cameras(key) for key in VERSIONS}
    report = compare(observations(session), session.digest, models)
    write_report(root, report)
    print(f"同一板位在 torso_link4 下的一致性目标  ≤ {mounts.MAX_MM} mm 且 ≤ {mounts.MAX_DEG}°")
    for version, group in report["overall"].items():
        print(f"\n{version}   逐帧全部达标" if all(item["passed"] for item in group.values())
              else f"\n{version}   有超限帧")
        for key, label in common_report.PAIRS.items():
            item = group[key]
            mid, worst = item["median"], item["max"]
            print(f"  {label}  达标 {item['passed_count']}/{item['count']}  "
                  f"中位 {mid['mm']:.3f} mm / {mid['deg']:.4f}°  "
                  f"最大 {worst['mm']:.3f} mm / {worst['deg']:.4f}°")
        outside = sum(bool(row["outside_training"]) for site in report["sites"].values()
                      for row in site["poses"][version])
        if outside:
            print(f"  {outside} 张腕部图像超出训练范围，已保留并标注。")
    print("头部参数两版共用。共板一致性不能单独证明实际抓取点的绝对精度。")
    return report


def collect(node, session, allow_order):
    first = True
    for site, cam in session.remaining():
        guide = Guide(session, site, cam, allow_order, confirm=first or cam == "head")
        first = False
        args = argparse.Namespace(stage="verify", camera=cam, root=session.root/site, preview=True,
                                  guided=True, topic=None, head_arm=None, hdas_order=allow_order)
        if not capture._capture_stage(node, args, BOARD, cam, guide.split, common=guide):
            print("已暂停，保留所有已保存样本。板位、底盘和躯干未动时可用原命令续拍。")
            return False
    return True


def run_capture(root, allow_order):
    session = Session(root)
    if not any(session.remaining()):
        print("已采齐 48 张，直接复算。另采新一轮请更换 --root。")
        return True
    if not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        raise ValueError("请在有图形桌面的终端启动采集")
    try:
        import rclpy
    except ImportError as error:
        raise ValueError("采集前请先 source /opt/ros/humble/setup.bash") from error
    print(f"共板验收  {root}   只订阅原始 RGB 和实测关节，按 Q 暂停。")
    print("每板位按头部左目 3、右目 3、左腕 5、右腕 5 的顺序拍摄。请在同一实体角的白边做标记。")
    rclpy.init(args=[])
    node = rclpy.create_node("r1pro_common_verify", enable_rosout=False)
    try:
        return collect(node, session, allow_order)
    finally:
        cv.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["capture", "verify"], help="采集并自动验证，或仅离线验证")
    parser.add_argument("--root", type=Path, default=Path("validation/common_01"), help="默认 validation/common_01")
    parser.add_argument("--hdas-order", action="store_true", help="确认 HDAS 整组反馈顺序为手臂 1–7、躯干 1–4")
    args = parser.parse_args()
    cv.setNumThreads(min(cv.getNumThreads(), 4))
    try:
        if args.action == "verify" or run_capture(args.root, args.hdas_order):
            verify(args.root)
    except (ImportError, OSError, ValueError, cv.error) as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        print("已中断，保留已保存的样本。")


if __name__ == "__main__":
    main()
