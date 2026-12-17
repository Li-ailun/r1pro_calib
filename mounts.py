"""独立求三条运动链上的安装变换，再由左右目相对外参推导右目安装位姿。"""
import hashlib

import numpy as np

import handeye as he
import lens
from vision import load_views
from workflow import recorded_board, sample_dir, stamps

HEAD_LEFT = "T_torso_link4_head_left_optical"
HEAD_RIGHT = "T_torso_link4_head_right_optical"
STEREO_KEYS = {**he.KEYS, "head_right": HEAD_RIGHT}
TORSO = "/hdas/feedback_torso"
MAX_MM, MAX_DEG = 5., .5


def torso_pose(v):
    record = v.meta.get("torso")
    if (not record or record.get("joint_topic") != TORSO or not record.get("joint_stamp_ns")
            or abs(v.meta["stamp_ns"] - record["joint_stamp_ns"]) > 20_000_000):
        raise ValueError(f"{v.name} 缺少配对的躯干反馈，或时间差超过 20 ms")
    q = np.asarray(record["q"], dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError(f"{v.name} 需要四个躯干关节角")
    return q


def check_static_torso(views):
    qs = np.array([torso_pose(v) for v in views])
    if np.max(np.ptp(qs, axis=0)) > .003:
        raise ValueError("本组躯干姿态变化超过 0.003 rad，不能以 torso_link4 为静止参考")


def metrics(rows):
    values = list(rows.values())
    if not values:
        raise ValueError("没有可用于验收的独立姿态")
    a = np.array([[e["mm"], e["deg"]] for e in values])
    def pair(v):
        return dict(mm=float(v[0]), deg=float(v[1]))
    return dict(count=len(a), median=pair(np.median(a, axis=0)), p95=pair(np.percentile(a, 95, axis=0)),
                max=pair(a.max(axis=0)), passed=bool(np.all(a <= [MAX_MM, MAX_DEG])))


def check_orientation(views, board):
    if board["type"] == "chessboard":
        n = board["inner_cols"]
        signs = set()
        for v in views:
            dx, dy = v.uv[n-1] - v.uv[0], v.uv[-n] - v.uv[0]
            signs.add(np.sign(dx[0]*dy[1] - dx[1]*dy[0]))
        if len(signs) != 1 or 0 in signs:
            raise ValueError("训练与验证的棋盘原点方向不一致，请检查是否点选同一实体角点")


def group(robot, cam, views, info):
    if cam == "head":
        # T_base_board = T_base_torso(q) @ T_torso_head @ T_head_board
        gs = [robot.fk("torso", torso_pose(v)) for v in views]
        board_id = "T_base_link_board"
    else:
        # 每侧独立固定 GP200。组内要求躯干不变。
        gs = [he.arm_fk(robot, cam, v) for v in views]
        board_id = f"T_torso_link4_board_{cam}"
    poses = [lens.pose(v, info) for v in views]
    return he.Observations(cam, board_id, views, np.stack(gs), np.stack(poses))


def check_wrist_samples(robot, cam, train, valid):
    """重算时检查反馈侧别，防止改文件名、时间戳或角点顺序后把同一姿态当成留出图。"""
    other = "right" if cam == "left" else "left"
    seen = []
    for index, v in enumerate(train + valid):
        names = v.meta.get("joint_names_raw", [])
        # 旧的内存调用可能不带话题，落盘的手眼样本须可核对反馈来源。
        if ((v.meta.get("stage") == "handeye" and not v.meta.get("joint_topic"))
                or not isinstance(names, (list, tuple))
                or any(not isinstance(name, str) or other in name.lower() for name in names)):
            raise ValueError(f"{cam}/{v.name} 关节反馈侧别不符，请核对同侧手臂话题与关节名")
        q = np.asarray(v.meta.get("q"), float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError(f"{cam}/{v.name} 需要七个有效臂关节角")
        pose = he.arm_fk(robot, cam, v)
        if index >= len(train):
            board = v.meta.get("board") or {}
            for old, old_q, old_pose in seen:
                if np.max(np.abs(q - old_q)) <= .003:
                    raise ValueError(f"{cam} 验证图 {v.name} 和 {old.name} 的手臂姿态重复，请另采新姿态")
                duplicate = (he.wrist_view_duplicate(v.uv, old.uv, board, pose, old_pose)
                             if board.get("type") == "chessboard"
                             else np.array_equal(v.uv, old.uv))
                if duplicate:
                    raise ValueError(f"{cam} 验证图 {v.name} 和 {old.name} 的棋盘视角近重复，请另采新姿态")
        seen.append((v, q, pose))


def fit(robot, cam, info, train, valid):
    intr = {cam: info}
    if cam in he.WRISTS:
        check_static_torso(train + valid)
        check_wrist_samples(robot, cam, train, valid)
    train_group = group(robot, cam, train, info)
    x, y = he.initialize(train_group)
    solved = he.refine([train_group], {cam: x, train_group.board_id: y}, intr)
    X, Y = solved[cam], solved[train_group.board_id]
    training = he.diagnostics(train_group, X, Y, intr)
    # 新姿态只参与验收，从训练得到的板位姿 Y 不再拟合。
    held = group(robot, cam, valid, info)
    evaluation = he.diagnostics(held, X, Y, intr)
    evaluation.update(metrics(evaluation["board_deviation_by_image"]))
    result = dict(transforms={he.KEYS[cam]: X.tolist(), train_group.board_id: Y.tolist()},
                  training=training, validation=evaluation)
    if cam in he.WRISTS:
        training.update(count=len(train), rotation_spread_deg=he.rotation_spread_deg(train_group.G))
        # 验证组只评价，不能用于在两套参数之间选择。正式矩阵始终来自像素优化。
        park_eval = he.diagnostics(held, x, y, intr)
        park_eval.update(metrics(park_eval["board_deviation_by_image"]))
        result.update(method="park_then_pixel_refinement",
                      park_only=dict(training=he.diagnostics(train_group, x, y, intr), validation=park_eval))
    return result


def _paired_images(folder):
    images = {p.stem for p in folder.glob("*.png")}
    records = {p.stem for p in folder.glob("*.json")}
    if images != records:
        stem = min(images ^ records)
        missing = folder / (stem + (".json" if stem in images else ".png"))
        raise ValueError(f"腕部手眼样本未配对，缺少 {missing}，请先核对原图与关节记录")
    return {f"{stem}.png" for stem in images}


def calibrate(robot, root, cam, info, model_hash):
    train_dir, valid_dir = (sample_dir(root, "handeye", cam, part) for part in ("train", "valid"))
    if cam in he.WRISTS:
        _paired_images(train_dir)
        expected = _paired_images(valid_dir)
    board = recorded_board(train_dir)
    train, valid = [load_views(folder, board, info)[0] for folder in (train_dir, valid_dir)]
    if cam in he.WRISTS:
        omitted = expected - {v.name for v in valid}
        if omitted:
            paths = "、".join(str(valid_dir / name) for name in sorted(omitted))
            raise ValueError(f"验证图未能重新识别棋盘，不能跳过后验收。请复核原图 {paths}")
    for split, views in (("train", train), ("valid", valid)):
        if any(v.meta.get("stage") != "handeye" or v.meta.get("camera") != cam or
               v.meta.get("split") != split for v in views):
            raise ValueError(f"{cam} 的 {split} 目录混入了其他相机或其他阶段的图")
    if len(valid) < 3:
        raise ValueError(f"{cam} 请另采至少 3 个新姿态用于留出验证，并保持标定板不动")
    used = info["sample_stamps_ns"] + info.get("validation_stamps_ns", [])
    train_stamps = stamps(train, used)
    valid_stamps = stamps(valid, used + train_stamps)
    check_orientation(train + valid, board)
    result = fit(robot, cam, info, train, valid)
    result.update(camera=cam, board=board, urdf_sha256=model_hash, intrinsics=info,
                  sample_stamps_ns=train_stamps, validation_stamps_ns=valid_stamps)
    if cam == "head":
        result["head_vs_urdf_deg"] = robot.head_rotation_gap(np.array(result["transforms"][he.KEYS["head"]]))
    return result


def combine(parts, stereo, intr, urdf):
    model_hash = hashlib.sha256(urdf.read_bytes()).hexdigest()
    if stereo["left"] != intr["head"] or stereo["right"] != intr["head_right"]:
        raise ValueError("当前头部内参与双目文件不属于同一次求解")
    transforms, diagnostics, seen = {}, {}, {}
    for cam, key in he.KEYS.items():
        item = parts[cam]
        if (item["camera"] != cam or item["urdf_sha256"] != model_hash or item["intrinsics"] != intr[cam]):
            raise ValueError(f"{cam} 的手眼结果与当前 URDF 或内参不匹配，请重新求解")
        transforms[key] = item["transforms"][key]
        diagnostics[cam] = {k: item[k] for k in ("training", "validation")}
        seen[cam] = item["sample_stamps_ns"] + item["validation_stamps_ns"]
    left = np.array(transforms[he.KEYS["head"]])
    right_from_left = np.asarray(stereo["T_right_left"], dtype=float)
    if (right_from_left.shape != (4, 4) or not np.allclose(right_from_left[3], [0., 0., 0., 1.])
            or not np.isfinite(right_from_left).all() or not np.isclose(np.linalg.det(right_from_left[:3, :3]), 1.)
            or not np.allclose(right_from_left[:3, :3].T @ right_from_left[:3, :3], np.eye(3), atol=1e-6)):
        raise ValueError("双目 T_right_left 不是有效的刚体变换")
    transforms[HEAD_LEFT] = left.tolist()
    transforms[HEAD_RIGHT] = (left @ np.linalg.inv(right_from_left)).tolist()
    transforms["T_right_left"] = right_from_left.tolist()
    seen["head_right"] = []
    passed = (stereo["verification"]["passed"] and all(p["validation"]["passed"] for p in parts.values())
              and all(intr[c].get("evaluation", {}).get("rms_px", np.inf) <= .5 for c in he.WRISTS))
    return dict(convention="T_A_B maps B to A, metres, raw optical x right, y down, z forward",
                head_mode="torso", urdf=str(urdf.resolve()), urdf_sha256=model_hash, transforms=transforms,
                intrinsics=intr, sample_stamps_ns=seen, diagnostics=diagnostics,
                stereo_verification=stereo["verification"], component_goals_met=bool(passed))


def verify_common(robot, views, poses, transforms):
    """每路数据均以同一静止的 torso_link4 为参考，同时检查两腕之间的偏差。"""
    check_static_torso([v for batch in views.values() for v in batch])
    estimates = {}
    for cam, group_views in views.items():
        if len(group_views) < 2:
            raise ValueError(f"{cam} 综合验收需至少 2 张有效图像检查重复性，请在同一板位补拍")
        X = np.asarray(transforms[STEREO_KEYS[cam]])
        def estimate(v, C):
            return he.arm_fk(robot, cam, v) @ X @ C if cam in he.WRISTS else X @ C
        estimates[cam] = {v.name: estimate(v, C) for v, C in zip(group_views, poses[cam])}
    pairs = {}
    for ref, target in (("head", "head"), ("head", "left"), ("head", "right"),
                        ("head", "head_right"), ("left", "right")):
        mean = he.average(list(estimates[ref].values()))
        rows = {name: he.error(mean, M) for name, M in estimates[target].items()}
        key = "head_repeatability" if ref == target else f"{target}_vs_{ref}"
        pairs[key] = dict(**metrics(rows), by_image=rows)
    return pairs
