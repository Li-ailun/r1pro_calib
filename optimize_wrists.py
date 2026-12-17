#!/usr/bin/env python3
"""多轮 GP200 腕部视觉定位实验。离线拟合、交叉检验并重放候选，不修改原标定。"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

import handeye as he
import lens
import mounts
from solve import read, write
import wrist_model as wm
import wrist_samples

FOLDS = 5


def digest_inputs(root, side):
    h = hashlib.sha256()
    for split in ("train", "valid"):
        for p in sorted((root / "handeye" / split / side).iterdir()):
            if p.suffix in (".png", ".json"):
                h.update(str(p.relative_to(root)).encode() + b"\0")
                h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def prepare(arm, views, intr):
    return wm.frames(arm, [v.name for v in views], [v.meta["q"] for v in views],
                     [mounts.torso_pose(v) for v in views], [lens.pose(v, intr) for v in views])


def folds(f):
    all_ids = np.arange(len(f.names))
    for test in np.array_split(all_ids, FOLDS):
        yield f.take(np.setdiff1d(all_ids, test)), f.take(test)


def _pooled(arm, train, kind):
    rows = {}
    for split in zip(*(folds(f) for f in train)):
        kept, tests = zip(*split)
        model, refs = wm.fit(arm, kept, kind)
        rows.update(wm.score(arm, model, refs, tests)["by_image"])
    return wm.metrics(rows)


def _transfer(arm, train, valid, kind):
    """目标轮仅用于定位新板 Y。全部安装参数、关节修正与归一化都冻结。"""
    rows, validation = {}, {}
    for i, target in enumerate(train):
        model, _ = wm.fit(arm, train[:i] + train[i+1:], kind)
        for kept, test in folds(target):
            Y = he.average(wm.board_poses(arm, model, kept))
            rows.update(wm.score(arm, model, [Y], [test])["by_image"])
        Y = he.average(wm.board_poses(arm, model, target))
        validation.update(wm.score(arm, model, [Y], [valid[i]])["by_image"])
    return wm.metrics(rows), wm.metrics(validation)


def experiment(arm, train, valid, kind):
    if len(train) < 2 or len(train) != len(valid):
        raise ValueError("多轮求解至少需要两个各含训练和验证样本的采集目录")
    names = [name for f in [*train, *valid] for name in f.names]
    if len(names) != len(set(names)):
        raise ValueError("不同分组的样本名重复")
    pooled = _pooled(arm, train, kind)
    model, refs = wm.fit(arm, train, kind)
    validation = wm.score(arm, model, refs, valid)
    transfer, transfer_valid = _transfer(arm, train, valid, kind)
    return dict(model=model.export(), T_base_boards=[y.tolist() for y in refs],
                training=wm.score(arm, model, refs, train), folds=pooled,
                transfer_folds=transfer, transfer_valid=transfer_valid, validation=validation)


def frozen_check(arm, record, reference, valid):
    """为全新板位取一个参考位姿，冻结 X 和关节修正。所有验证帧均参与评分。"""
    if set(reference.names) & set(valid.names):
        raise ValueError("新板位的参考图与验收图重复")
    model = wm.Model.restore(arm, record)
    Y = he.average(wm.board_poses(arm, model, reference))
    result = wm.score(arm, model, [Y], [valid])
    result["T_base_board"] = Y.tolist()
    result["reference_consistency"] = wm.score(arm, model, [Y], [reference])
    return result


def replay(arm, result, valid):
    """直接用导出模型和冻结板位重放，不从验证数据拟合任何量。"""
    model = wm.Model.restore(arm, result["model"])
    refs = [wm.rigid_matrix(y) for y in result["T_base_boards"]]
    if len(refs) != len(valid):
        raise ValueError("重放板位与采集轮数不一致")
    # 走与视觉应用相同的单帧路径，独立检查拟合时的批量 FK。
    rows = {}
    for ref, f in zip(refs, valid):
        f.check_arm(arm)
        for name, q, torso, C in zip(f.names, f.q, f.torso, f.C):
            pose = arm.camera_pose(model, q, torso)
            rows[name] = he.error(ref, pose.base_camera @ C)
    scores = wm.metrics(rows)
    original = result["validation"]["by_image"]
    if (scores["by_image"].keys() != original.keys() or
            any(abs(e[k] - original[name][k]) > 1e-5 for name, e in scores["by_image"].items()
                for k in ("mm", "deg"))):
        raise ValueError("重放与保存的逐图误差不一致，请核查板位、修正参数和输入文件")
    return scores


def report(label, entry):
    for name, key in (("训练五折", "folds"), ("跨轮五折", "transfer_folds"),
                      ("跨轮验证", "transfer_valid"), ("原验证", "validation")):
        m = entry[key]
        mid, worst = m["median"], m["max"]
        print(f"{label} {name} {m['passed_count']}/{m['count']}  "
              f"中位 {mid['mm']:.3f} mm / {mid['deg']:.4f}°  "
              f"最大 {worst['mm']:.3f} mm / {worst['deg']:.4f}°")
        if key in ("transfer_valid", "validation"):
            for img, e in m["by_image"].items():
                if e["mm"] > mounts.MAX_MM or e["deg"] > mounts.MAX_DEG:
                    print(f"  超限 {img}  {e['mm']:.3f} mm / {e['deg']:.4f}°")


def process(args, side):
    arm = wm.Arm(args.urdf, side)
    path = args.out / f"{side}_candidate.json"
    intr = read(args.intrinsics / f"{side}.json")
    saved = read(path) if args.mode != "fit" else None
    if saved is not None:
        if saved["intrinsics"] != intr:
            raise ValueError("当前内参与候选模型不匹配")
        roots = [Path(info["root"]) for info in saved["sessions"]]
        if args.mode == "verify":
            roots.append(args.roots[0].resolve())
    else:
        roots = [p.resolve() for p in args.roots]
    print(f"{side} 读取 {len(roots)} 轮样本…", flush=True)
    sessions = wrist_samples.load(arm.robot, side, roots, intr)
    # 新一轮与历史数据一起查重，再独立核验，不能混回拟合或历史验证。
    fresh = sessions.pop() if args.mode == "verify" else None
    inputs = [dict(root=str(s.root), files_sha256=digest_inputs(s.root, side),
                   train=[v.name for v in s.train], valid=[v.name for v in s.valid]) for s in sessions]
    if saved is not None and saved["sessions"] != inputs:
        raise ValueError("采集文件或训练验证划分与求解时不一致")
    valid = [prepare(arm, s.valid, intr) for s in sessions]
    if saved is None:
        train = [prepare(arm, s.train, intr) for s in sessions]
        saved = dict(status="offline_candidate", reference_frame="base_link", intrinsics=intr,
                     sessions=inputs, board=sessions[0].board, folds=FOLDS,
                     limits=dict(mm=mounts.MAX_MM, deg=mounts.MAX_DEG),
                     priors=dict(bias_rad=wm.BIAS_RAD, load_rad=wm.LOAD_RAD,
                                 gravity_scale_floor_nm=wm.TORQUE_FLOOR_NM))
        for name in ("rigid", "joint"):
            saved[name] = experiment(arm, train, valid, name)
        # 在写盘前，先按 JSON 精度验证序列化后的模型。
        saved = json.loads(json.dumps(saved, allow_nan=False))
    for name in ("rigid", "joint"):
        replay(arm, saved[name], valid)
        report(f"{side} {name}", saved[name])
    if fresh:
        reference = prepare(arm, fresh.train, intr)
        test = prepare(arm, fresh.valid, intr)
        comparison = dict(candidate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          files_sha256=digest_inputs(fresh.root, side))
        for name in ("rigid", "joint"):
            m = frozen_check(arm, saved[name]["model"], reference, test)
            comparison[name] = m
            print(f"{side} {name} 新板位验证 {m['passed_count']}/{m['count']}  "
                  f"最大 {m['max']['mm']:.3f} mm / {m['max']['deg']:.4f}°")
        write(fresh.root / f"frozen_check_{side}.json", comparison)
    elif args.mode == "fit":
        write(path, saved)
    else:
        print(f"{side} 冻结参数重放一致")
    print("候选只用于离线视觉定位，未修改手眼正式结果或机器人。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "replay", "verify"))
    parser.add_argument("--camera", choices=("wrists", *he.WRISTS), default="wrists")
    parser.add_argument("--roots", nargs="+", type=Path, help="拟合至少两轮，冻结验证传入一轮全新数据")
    parser.add_argument("--intrinsics", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/wrist_optimized"))
    parser.add_argument("--urdf", type=Path, default=he.DEFAULT_URDF)
    args = parser.parse_args()
    if args.mode == "fit" and (not args.roots or len(args.roots) < 2):
        parser.error("fit 需要 --roots 并给出至少两轮数据目录")
    if args.mode == "replay" and args.roots:
        parser.error("replay 使用已记录的数据路径，请省略 --roots")
    if args.mode == "verify" and (not args.roots or len(args.roots) != 1):
        parser.error("verify 需要 --roots 并给出一轮全新的采集目录")
    cv.setNumThreads(2)
    try:
        for side in (he.WRISTS if args.camera == "wrists" else [args.camera]):
            process(args, side)
    except (OSError, KeyError, ValueError, RuntimeError, cv.error, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
