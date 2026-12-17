"""R1 Pro 腕部相机定位。只对视觉正运动学做等效修正，禁止将参数当作控制目标。"""
from dataclasses import dataclass
from pathlib import Path
import hashlib

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import handeye as he
import mounts

SCHEMA = "r1pro.wrist.optical.v1"
# 软先验尺度，与验证门限相互独立。小力矩变化时限制每 Nm 对预测的影响。
BIAS_RAD = np.deg2rad(1.)
LOAD_RAD = np.deg2rad(.5)
TORQUE_FLOOR_NM = .5


def _array(value, shape):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"需要形状为 {shape} 的有限数值")
    return a


def rigid_matrix(value):
    t = _array(value, (4, 4))
    r = t[:3, :3]
    if (not np.allclose(t[3], [0, 0, 0, 1]) or np.linalg.det(r) < 0 or
            not np.allclose(r.T @ r, np.eye(3), atol=1e-7)):
        raise ValueError("无效的刚体变换")
    return t


@dataclass
class Prediction:
    torso_camera: np.ndarray
    base_camera: np.ndarray
    outside_training: bool


class Arm:
    """每个实例持有一个机器人运动学上下文，输入角度按 HDAS 关节 1 到 7 排列。"""

    def __init__(self, urdf, side):
        if side not in he.WRISTS:
            raise ValueError("仅支持左右腕")
        self.side = side
        self.group = side + "_arm"
        self.robot = he.Robot(Path(urdf))
        self.digest = hashlib.sha256(Path(urdf).read_bytes()).hexdigest()
        m = self.robot.model
        self.iv = [m.joints[m.getJointId(f"{self.group}_joint{i}")].idx_v for i in range(1, 8)]

    def gravity(self, q, torso):
        bot = self.robot
        state = bot.pin.neutral(bot.model)
        state[bot.indices["torso"]] = _array(torso, (4,))
        state[bot.indices[self.group]] = _array(q, (7,))
        return bot.pin.computeGeneralizedGravity(bot.model, bot.data, state)[self.iv].copy()

    def camera_pose(self, model, q, torso):
        """模型和输入必须同侧。仅返回相机位姿和训练范围提示。"""
        model.check_arm(self)
        tau = self.gravity(q, torso)
        values = np.r_[q, torso, tau]
        low, high = model.envelope
        outside = bool(np.any((values < low) | (values > high)))
        T = self.robot.fk(self.group, model.adjust(q, tau)) @ model.X
        return Prediction(T, self.robot.fk("torso", torso) @ T, outside)


@dataclass
class Model:
    side: str
    digest: str
    X: np.ndarray
    bias: np.ndarray
    center: np.ndarray
    slope: np.ndarray
    envelope: np.ndarray

    def adjust(self, q, tau):
        return q + self.bias + self.slope * (tau - self.center)

    def check_arm(self, arm):
        if self.side != arm.side or self.digest != arm.digest:
            raise ValueError("视觉修正模型的机械臂侧别或 URDF 不匹配")

    def export(self):
        return dict(schema=SCHEMA, arm=self.side, urdf_sha256=self.digest,
                    T_gripper_optical=self.X.tolist(), bias_rad=self.bias.tolist(),
                    center_nm=self.center.tolist(), slope_rad_per_nm=self.slope.tolist(),
                    train_min_max_arm_rad_torso_rad_tau_nm=self.envelope.tolist())

    @classmethod
    def restore(cls, arm, record):
        if record.get("schema") != SCHEMA:
            raise ValueError("未知的腕部视觉模型格式")
        result = cls(record["arm"], record["urdf_sha256"], rigid_matrix(record["T_gripper_optical"]),
                     _array(record["bias_rad"], (7,)), _array(record["center_nm"], (7,)),
                     _array(record["slope_rad_per_nm"], (7,)),
                     _array(record["train_min_max_arm_rad_torso_rad_tau_nm"], (2, 18)))
        result.check_arm(arm)
        if np.any(result.envelope[0] > result.envelope[1]):
            raise ValueError("模型的训练范围无效")
        return result


@dataclass
class Frames:
    side: str
    digest: str
    names: list
    q: np.ndarray
    torso: np.ndarray
    tau: np.ndarray
    B: np.ndarray  # T_base_torso
    G: np.ndarray  # T_base_gripper，无修正
    C: np.ndarray  # T_optical_board，PnP

    def check_arm(self, arm):
        if (self.side, self.digest) != (arm.side, arm.digest):
            raise ValueError("数据侧别或 URDF 与求解模型不匹配")

    def take(self, indices):
        return Frames(self.side, self.digest, [self.names[i] for i in indices], self.q[indices], self.torso[indices],
                      self.tau[indices], self.B[indices], self.G[indices], self.C[indices])


def frames(arm, names, qs, torso, cameras):
    n = len(names)
    q, t = _array(qs, (n, 7)), _array(torso, (n, 4))
    tau = np.stack([arm.gravity(a, b) for a, b in zip(q, t)])
    B = np.stack([arm.robot.fk("torso", b) for b in t])
    G = B @ np.stack([arm.robot.fk(arm.group, a) for a in q])
    return Frames(arm.side, arm.digest, names, q, t, tau, B, G, _array(cameras, (n, 4, 4)))


def board_poses(arm, model, f):
    model.check_arm(arm)
    f.check_arm(arm)
    if not (model.bias.any() or model.slope.any()):
        return f.G @ model.X @ f.C
    qs = model.adjust(f.q, f.tau)
    corrected = np.stack([arm.robot.fk(arm.group, q) for q in qs])
    return f.B @ corrected @ model.X @ f.C


def _update(T, x):
    return T @ he.transform(Rotation.from_rotvec(x[:3]).as_matrix(), x[3:6])


def fit(arm, batches, kind="joint"):
    """每个 batches 元素只含一轮的训练帧。每侧共享 X，一轮一个基座下的板位姿 Y。"""
    if kind not in ("joint", "rigid") or not batches:
        raise ValueError("需要非空腕部训练数据以及 joint 或 rigid 模型")
    for f in batches:
        f.check_arm(arm)
        # AX=XB 两侧相对转角应相同。对角点误选会翻转 180°，二维手性检查发现不了。
        def angles(T):
            return Rotation.from_matrix(T[0, :3, :3].T @ T[:, :3, :3]).magnitude()
        if np.max(np.abs(angles(f.G) - angles(f.C))) > np.deg2rad(60):
            raise ValueError("相机与机械臂转角严重不符，请检查棋盘原点方向、板位和反馈")
    init = [he.initialize(he.Observations(arm.side, "board", [], f.G, f.C)) for f in batches]
    X0 = he.average([X for X, _ in init])
    values = np.vstack([np.c_[f.q, f.torso, f.tau] for f in batches])
    domain = np.stack([values.min(0), values.max(0)])
    tau = values[:, -7:]
    center = tau.mean(0)
    scale = np.maximum(tau.std(0), TORQUE_FLOOR_NM)
    offset = 6 * (1 + len(init))

    def decode(x):
        bias = np.zeros(7)
        slope = np.zeros(7)
        if kind == "joint":
            # 首尾轴的常量误差与 Y、X 耦合，仅拟合内部五轴的常量。
            bias[1:6] = BIAS_RAD * x[offset:offset+5]
            slope = LOAD_RAD * x[offset+5:] / scale
        model = Model(arm.side, arm.digest, _update(X0, x[:6]), bias, center, slope, domain)
        refs = [_update(Y, x[6*i:6*i+6]) for i, (_, Y) in enumerate(init, 1)]
        return model, refs

    def residual(x):
        model, refs = decode(x)
        terms = []
        for f, Y in zip(batches, refs):
            d = np.linalg.inv(Y) @ board_poses(arm, model, f)
            deg = np.rad2deg(Rotation.from_matrix(d[:, :3, :3]).as_rotvec())
            terms.append(np.c_[d[:, :3, 3]*1000/mounts.MAX_MM, deg/mounts.MAX_DEG].ravel())
        return np.concatenate([*terms, x[offset:]])

    opt = least_squares(residual, np.zeros(offset + (12 if kind == "joint" else 0)),
                        loss="soft_l1", max_nfev=120)
    if not opt.success or not np.all(np.isfinite(opt.x)):
        raise ValueError(f"腕部位姿优化失败 {opt.message}")
    return decode(opt.x)


def metrics(rows):
    result = mounts.metrics(rows)
    result["passed_count"] = sum(e["mm"] <= mounts.MAX_MM and e["deg"] <= mounts.MAX_DEG
                                 for e in rows.values())
    return dict(result, by_image=rows)


def score(arm, model, refs, sets):
    if len(refs) != len(sets):
        raise ValueError("各轮需要各自的棋盘参考位姿")
    rows = {}
    for Y, f in zip(refs, sets):
        for name, pose in zip(f.names, board_poses(arm, model, f)):
            if name in rows:
                raise ValueError(f"出现重复样本 {name}")
            rows[name] = he.error(Y, pose)
    return metrics(rows)
