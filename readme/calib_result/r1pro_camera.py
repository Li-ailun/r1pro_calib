"""只读加载 R1 Pro 标定快照。所有长度为米，关节角为弧度。"""
import argparse
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CAMERAS = ("head_left", "head_right", "wrist_left", "wrist_right")


def _read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def intrinsics(camera):
    """返回原始图像内参和标定记录。请只读使用。"""
    if camera not in CAMERAS:
        raise ValueError(f"未知相机 {camera}")
    return _read(f"intrinsic_param/{camera}.json")


def unproject(camera, u, v, z_m):
    """原图像素和沿该光学系 Z 轴的深度，返回原始光学系三维点。"""
    import cv2 as cv
    d = intrinsics(camera)
    w, h = d["source"]["size"]
    if not np.isfinite([u, v, z_m]).all() or not (0 <= u < w and 0 <= v < h and z_m > 0):
        raise ValueError("像素超出原图范围或 Z 深度无效")
    K, D = np.asarray(d["K"]), np.asarray(d["D"])
    points = np.array([[[u, v]]], dtype=np.float64)
    if d["model"] == "fisheye":
        xy = cv.fisheye.undistortPoints(points, K, D)
    elif d["model"] == "pinhole":
        xy = cv.undistortPoints(points, K, D)
    else:
        raise ValueError("未知镜头模型")
    x, y = xy.ravel()
    if not np.isfinite(xy).all() or max(abs(x), abs(y)) > 1e5:
        raise ValueError("反畸变没有收敛")
    return z_m * np.array([x, y, 1.])


def rectify_maps(camera, size="full"):
    """从全尺寸头部原图生成 full 或 half 的 cv.remap 映射，可在启动时缓存。"""
    import cv2 as cv
    if camera not in CAMERAS[:2] or size not in ("full", "half"):
        raise ValueError("请使用 head_left/head_right 和 full/half")
    i = "1" if camera == "head_left" else "2"
    r = _read("extrinsic_param/stereo.json")["rectification"][size]
    d = intrinsics(camera)
    return cv.fisheye.initUndistortRectifyMap(
        np.array(d["K"]), np.array(d["D"]), np.array(r["R"+i]),
        np.array(r["P"+i]), tuple(r["size"]), cv.CV_32FC1)


def _angles(q, n):
    a = np.asarray(q, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"需要 {n} 个有效实测关节角，单位 rad")
    return a


@dataclass
class Pose:
    torso_camera: np.ndarray  # 相机光学系到 torso_link4
    base_camera: np.ndarray   # 相机光学系到 base_link
    outside_training: bool | None  # 头部无腕部训练范围


class Cameras:
    """一个实例选择同一版左右腕参数。每个工作线程使用独立实例。"""

    def __init__(self, version):
        if version not in ("rigid", "joint"):
            raise ValueError("请选择 rigid 或 joint")
        import pinocchio as pin
        self.pin = pin
        self.version = version
        self.head = _read("extrinsic_param/head.json")
        urdf = ROOT / "support/r1pro.urdf"
        digest = hashlib.sha256(urdf.read_bytes()).hexdigest()
        if digest != self.head["urdf_sha256"]:
            raise ValueError("URDF 与头部标定不符")
        self.model = m = pin.buildModelFromUrdf(str(urdf))
        self.data = m.createData()
        self.torso_id = m.getFrameId("torso_link4")
        self.torso_q = [m.joints[m.getJointId(f"torso_joint{i}")].idx_q for i in range(1, 5)]
        self.arms = {}
        for side in ("left", "right"):
            name = "wrist_" + side
            p = _read(f"extrinsic_param/{version}/{name}.json")
            if (p["arm"] != side or p["urdf_sha256"] != digest or
                    p["schema"] != "r1pro.wrist.optical.v1"):
                raise ValueError("腕部侧别、模型版本或 URDF 不匹配")
            corrected = any(p["bias_rad"]) or any(p["slope_rad_per_nm"])
            if corrected != (version == "joint"):
                raise ValueError("腕部模型与所选版本不匹配")
            joints = [m.joints[m.getJointId(f"{side}_arm_joint{i}")] for i in range(1, 8)]
            self.arms[name] = (p, [j.idx_q for j in joints], [j.idx_v for j in joints],
                               m.getFrameId(side + "_gripper_link"))

    def pose(self, camera, torso, q=None):
        """torso 为四个躯干反馈角，腕相机还需同侧七个关节反馈角。"""
        t = _angles(torso, 4)
        pin, m, data = self.pin, self.model, self.data
        state = pin.neutral(m)
        state[self.torso_q] = t
        outside = None
        if camera in self.arms:
            p, iq, iv, grip_id = self.arms[camera]
            q = _angles(q, 7)
            state[iq] = q
            tau = pin.computeGeneralizedGravity(m, data, state)[iv].copy()
            low, high = np.asarray(p["train_min_max_arm_rad_torso_rad_tau_nm"])
            values = np.r_[q, t, tau]
            outside = bool(np.any((values < low) | (values > high)))
            if self.version == "joint":
                state[iq] = q + p["bias_rad"] + p["slope_rad_per_nm"] * (tau - p["center_nm"])
        elif camera not in CAMERAS[:2] or q is not None:
            raise ValueError("相机名错误或头部多传了手臂反馈")
        pin.framesForwardKinematics(m, data, state)
        B = data.oMf[self.torso_id].homogeneous.copy()
        if camera in self.arms:
            base_camera = data.oMf[grip_id].homogeneous @ p["T_gripper_optical"]
            return Pose(np.linalg.inv(B) @ base_camera, base_camera, outside)
        X = np.array(self.head[f"T_torso_link4_{camera}_optical"])
        return Pose(X, B @ X, outside)


def demo(version):
    cameras = Cameras(version)
    examples = _read("support/examples.json")
    for side, frame in examples.items():
        pose = cameras.pose("wrist_"+side, frame["torso_rad"], frame["arm_rad"])
        point = pose.base_camera @ np.r_[frame["check_point_camera_m"], 1.]
        np.testing.assert_allclose(point[:3], frame["expected_base_point_m"][version],
                                   atol=1e-9, rtol=0.)
        print(version, side, "测试点在 base_link 下的位置 (m)", point[:3].round(6),
              "超出逐轴训练范围", pose.outside_training)
    torso = examples["left"]["torso_rad"]
    L, R = [cameras.pose(name, torso) for name in CAMERAS[:2]]
    stereo = _read("extrinsic_param/stereo.json")
    np.testing.assert_allclose(R.base_camera @ stereo["T_right_left"], L.base_camera,
                               atol=1e-10, rtol=0.)
    for name in CAMERAS:
        K = np.array(intrinsics(name)["K"])
        np.testing.assert_allclose(unproject(name, K[0, 2], K[1, 2], .5), [0, 0, .5], atol=1e-9)
    print("四路主点反投影、双目变换方向和腕部示例复算通过。仅检查计算一致性。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=("rigid", "joint"))
    demo(parser.parse_args().version)
