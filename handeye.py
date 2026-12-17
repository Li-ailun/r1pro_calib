"""T_A_B 将 B 系点映射至 A 系。长度为米，旋转用右手系。"""
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from lens import project, rms

DEFAULT_URDF = (Path(__file__).resolve().parents[1] / "R1PROVRTeleop/r1pro_model_baselines"
                / "04_galaxea_sdk_e1_non2026/r1pro_urdf/urdf/r1pro.urdf")
WRISTS = ("left", "right")
KEYS = {"head": "T_torso_link4_head_optical",
        **{s: f"T_{s}_gripper_link_{s}_optical" for s in WRISTS}}


class Robot:
    def __init__(self, path):
        import pinocchio as pin
        self.pin = pin
        if not path.is_file():
            raise ValueError("找不到 R1 Pro 模型，请通过 --urdf 指定匹配实机的 URDF 文件")
        self.model = m = pin.buildModelFromUrdf(str(path))
        self.data = m.createData()
        self.indices = {}
        for name in ("base_link", "torso_link4", "left_gripper_link", "right_gripper_link"):
            if not m.existFrame(name):
                raise ValueError(f"URDF 缺少 {name}")
        for group, n in (("torso", 4), ("left_arm", 7), ("right_arm", 7)):
            self.indices[group] = []
            for j in range(1, n+1):
                name = f"{group}_joint{j}"
                if not m.existJointName(name) or m.joints[m.getJointId(name)].nq != 1:
                    raise ValueError(f"URDF 缺少匹配的一轴关节 {name}")
                self.indices[group].append(m.joints[m.getJointId(name)].idx_q)

    def head_rotation_gap(self, measured):
        """仅对照默认模型的左目安装方向，用来发现头部棋盘原点选反等问题。"""
        if not self.model.existFrame("camera_head_left_link"):
            return None
        self.pin.framesForwardKinematics(self.model, self.data, self.pin.neutral(self.model))
        a, b = [self.data.oMf[self.model.getFrameId(n)] for n in ("torso_link4", "camera_head_left_link")]
        return error((a.inverse() * b).homogeneous, measured)["deg"]

    def fk(self, group, angles):
        q = self.pin.neutral(self.model)
        idx = self.indices[group]
        angles = np.asarray(angles, dtype=float)
        if angles.shape != (len(idx),) or not np.isfinite(angles).all():
            raise ValueError(f"{group} 需要 {len(idx)} 个关节角，单位 rad")
        q[idx] = angles
        self.pin.framesForwardKinematics(self.model, self.data, q)
        if group == "torso":
            parent, child = "base_link", "torso_link4"
        else:
            parent, child = "torso_link4", group.split("_")[0] + "_gripper_link"
        a, b = [self.data.oMf[self.model.getFrameId(n)] for n in (parent, child)]
        return (a.inverse() * b).homogeneous.copy()


def transform(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.ravel(t)
    return T


def average(Ts):
    M = np.stack(Ts)
    return transform(Rotation.from_matrix(M[:, :3, :3]).mean().as_matrix(),
                     M[:, :3, 3].mean(axis=0))


def error(a, b):
    d = np.linalg.inv(a) @ b
    return dict(mm=float(np.linalg.norm(d[:3, 3]) * 1000),
                deg=float(np.rad2deg(Rotation.from_matrix(d[:3, :3]).magnitude())))


def arm_fk(robot, side, view):
    m = view.meta
    if not m.get("joint_stamp_ns") or abs(m["stamp_ns"] - m["joint_stamp_ns"]) > 20_000_000:
        raise ValueError(f"{side}/{view.name} 关节与图像时间戳不匹配")
    if m.get("joint_topic") not in (None, f"/hdas/feedback_arm_{side}"):
        raise ValueError(f"{side}/{view.name} 关节反馈侧别不符")
    return robot.fk(side + "_arm", m["q"])


def wrist_view_duplicate(uv, old_uv, board, gripper, old_gripper):
    """小板居中时，绕板心换观察角仍可能只移动一两个像素。"""
    from capture_stereo import _distance, is_duplicate

    if not is_duplicate(uv, old_uv, board):
        return False
    # 近乎相同的图像始终拒绝；半格内的视图还需有明确的末端转角。
    return (_distance(uv, old_uv, board) <= .5
            or error(old_gripper, gripper)["deg"] < 4.)


def head_arm(views):
    arms = {v.meta.get("head_arm") for v in views["head"]}
    if len(arms) != 1 or not arms <= {None, *WRISTS}:
        raise ValueError("头部样本混用了不同的持板方式或手臂，请分目录采集")
    return arms.pop()


@dataclass
class Observations:
    # 对每一张图，都有 Y = G @ X @ C。X 是待求的安装外参，C 是相机看到的板。
    cam: str
    board_id: str
    views: list
    G: np.ndarray
    C: np.ndarray


def observations(robot, views, poses, cam, board_id, arm=None):
    if cam in WRISTS:
        G = np.stack([arm_fk(robot, cam, v) for v in views[cam]])
    elif arm:
        # 头部相机固定，标定板和夹爪刚性连接。Y = T_gripper_board。
        G = np.stack([np.linalg.inv(arm_fk(robot, arm, v)) for v in views[cam]])
    else:
        G = np.repeat(np.eye(4)[None], len(views[cam]), axis=0)
    return Observations(cam, board_id, views[cam], G, np.stack(poses[cam]))


MIN_SPREAD_DEG = 4.


def rotation_spread_deg(g):
    """训练集绕第二个独立方向的转动离散度，采集和求解共用。"""
    if len(g) < 3:
        return 0.
    rot = Rotation.from_matrix(g[0, :3, :3].T @ g[:, :3, :3]).as_rotvec()
    spread = np.linalg.svd(rot - rot.mean(axis=0), compute_uv=False) / np.sqrt(len(rot))
    return float(np.rad2deg(spread[1]))


def initialize(obs):
    g, c = obs.G, obs.C
    if len(g) < 12:
        raise ValueError(f"{obs.cam} 只有 {len(g)} 帧，主数据组要求至少 12 个姿态，建议 20–25 个")
    # 单轴运动不能确定沿该轴的手眼平移。
    if rotation_spread_deg(g) < MIN_SPREAD_DEG:
        raise ValueError(f"{obs.cam} 转动方向过于单一，请补拍绕另一条轴倾斜的姿态")
    R, t = cv.calibrateHandEye(list(g[:, :3, :3]), list(g[:, :3, 3]),
                               list(c[:, :3, :3]), list(c[:, :3, 3]),
                               method=cv.CALIB_HAND_EYE_PARK)
    if not np.isfinite(R).all() or not np.isfinite(t).all() or abs(np.linalg.det(R) - 1) > 1e-3:
        raise ValueError(f"{obs.cam} 手眼求解退化，请检查棋盘原点、关节顺序、图像配对及转动范围")
    X = transform(R, t)
    return X, average(g @ X @ c)


def residuals(obs, X, Y, intr, check=False):
    pred = np.linalg.inv(obs.G @ X) @ Y
    if check:
        for v, T in zip(obs.views, pred):
            if np.min(v.xyz @ T[2, :3] + T[2, 3]) <= 0:
                raise ValueError(f"{obs.cam}/{v.name} 预测角点落在相机后方，请检查关节顺序和棋盘原点")
    return np.vstack([project(v.xyz, T, intr[obs.cam]) - v.uv for T, v in zip(pred, obs.views)])


def refine(groups, start, intr):
    """一次优化所有相关安装外参和板位姿。每个板位有独立的 Y。"""
    slices = {key: slice(i*6, i*6+6) for i, key in enumerate(start)}

    def update(delta):
        result = {}
        for key, T in start.items():
            d = delta[slices[key]]
            result[key] = T @ transform(Rotation.from_rotvec(d[:3]).as_matrix(), d[3:])
        return result

    def residual(delta):
        updated = update(delta)
        return np.concatenate([residuals(o, updated[o.cam], updated[o.board_id], intr).ravel()
                               for o in groups])

    for o in groups:
        residuals(o, start[o.cam], start[o.board_id], intr, check=True)
    opt = least_squares(residual, np.zeros(6 * len(start)), loss="soft_l1", f_scale=1.5, max_nfev=100)
    if not opt.success:
        raise ValueError("外参优化未收敛，请检查板的固定方式、棋盘原点和躯干是否移动")
    return update(opt.x)


def diagnostics(o, X, Y, intr):
    delta = residuals(o, X, Y, intr, check=True)
    deviations = {v.name: error(Y, T) for v, T in zip(o.views, o.G @ X @ o.C)}
    worst = max(deviations, key=lambda name: deviations[name]["deg"])
    if deviations[worst]["deg"] > 60:
        raise ValueError(f"{o.cam}/{worst} 板方向严重不一致，请核对棋盘原点、关节顺序与板的固定方式")
    return dict(board_deviation_by_image=deviations, fit_rms_px=rms(delta),
                median_mm=float(np.median([d["mm"] for d in deviations.values()])),
                median_deg=float(np.median([d["deg"] for d in deviations.values()])))


def solve(robot, views, intr, poses, extra=()):
    arm = head_arm(views)
    if arm and extra:
        raise ValueError("--extra-root 仅支持三路观察同一块固定板的模式")
    stats = {"head_mode": "eye_to_hand" if arm else "shared_board", "head_arm": arm}
    solution = {}
    # 从主数据组独立估计每个活动手臂对应的安装变换。
    for cam in (KEYS if arm else WRISTS):
        board_id = f"T_{arm}_gripper_link_board" if cam == "head" else f"T_torso_link4_board_{cam}"
        o = observations(robot, views, poses, cam, board_id, arm)
        x, y = initialize(o)
        pair = refine([o], {cam: x, board_id: y}, intr)
        info = diagnostics(o, pair[cam], pair[board_id], intr)
        solution[cam] = pair[cam]
        if arm:
            solution[board_id] = pair[board_id]
            stats[cam] = info

    if not arm:
        # 每组棋盘可放在不同位置。组内所有相机共用 Y，所有组共用三路安装外参。
        estimates = []
        groups = []
        for i, (batch, cs) in enumerate([(views, poses), *extra]):
            if head_arm(batch):
                raise ValueError("固定板模式不能混入夹爪持板的头部样本")
            name = "T_torso_link4_board" + (f"_{i+1}" if i else "")
            wrists = [observations(robot, batch, cs, s, name) for s in WRISTS]
            independent = [average(o.G @ solution[o.cam] @ o.C) for o in wrists]
            gap = error(*independent)
            if gap["deg"] > 60:
                raise ValueError(f"第 {i+1} 组两腕估计的板方向相差 {gap['deg']:.1f}°，请检查棋盘原点和板位")
            stats["left_vs_right" + (f"_{i+1}" if i else "")] = gap
            solution[name] = average(independent)
            head = observations(robot, batch, cs, "head", name)
            estimates.append(solution[name] @ np.linalg.inv(average(head.C)))
            groups.extend([*wrists, head])
        solution["head"] = average(estimates)
        solution = refine(groups, solution, intr)
        for o in groups:
            suffix = o.board_id.removeprefix("T_torso_link4_board")
            stats[o.cam + suffix] = diagnostics(o, solution[o.cam], solution[o.board_id], intr)
    out = {KEYS.get(key, key): T.tolist() for key, T in solution.items()}
    return out, stats


def verify(robot, views, poses, out):
    # 不论训练时采用何种模式，验收时三路都看新的、固定不动的板。
    if head_arm(views):
        raise ValueError("验收需三路观察同一块静止板，头部采集请去掉 --head-arm")
    ref = np.array(out[KEYS["head"]]) @ average(poses["head"])
    results = {}
    for side in WRISTS:
        X = np.array(out[KEYS[side]])
        results[side] = {v.name: error(ref, arm_fk(robot, side, v) @ X @ T)
                         for v, T in zip(views[side], poses[side])}
    return results
