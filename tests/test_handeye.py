"""合成独立真值，检查两种头部外参、矩阵方向、换板位验收和退化保护。"""
import unittest

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

import handeye as he
import lens
import solve
from vision import View


def rigid(angles, t):
    return he.transform(Rotation.from_rotvec(angles).as_matrix(), t)


MOUNTS = {"head": rigid([.12, -.11, .04], [.08, .01, .02]),
          "left": rigid([-.04, .03, .02], [-.03, .06, .07]),
          "right": rigid([.08, .02, -.09], [.07, .03, -.04])}
K = np.array([[490., 0, 322], [0, 489., 238], [0, 0, 1.]])
D = np.array([-.1, .02, -.001, .0003, -.001])
INTR = {s: dict(model="pinhole", K=K, D=D) for s in MOUNTS}
XYZ = np.zeros((48, 3))
XYZ[:, :2] = np.mgrid[:8, :6].T.reshape(-1, 2) * .02
BOARD = dict(type="chessboard", inner_rows=6, inner_cols=8, square_mm=20.)


class FakeRobot:
    def fk(self, group, q):
        return rigid(q[:3], q[3:6])


def samples(seed, arm=None, count=14):
    rng = np.random.default_rng(seed)
    world_board = rigid([.12, -.05, .11], [-.06, -.03, .68] + rng.normal(0, .02, 3))
    gripper_board = rigid([-.14, .09, .12], [-.04, -.05, .16])
    views, poses = {}, {}
    for cam, mount in MOUNTS.items():
        views[cam], poses[cam] = [], []
        for i in range(3 if cam == "head" and not arm else count):
            q = rng.uniform(-1, 1, 7) * [.24, .26, .29, .05, .04, .03, .02]
            if cam == "head" and arm:
                q[5] += .52
            G = FakeRobot().fk("", q)
            if cam == "head":
                C = np.linalg.inv(mount) @ (G @ gripper_board if arm else world_board)
            else:
                C = np.linalg.inv(G @ mount) @ world_board
            uv, _ = cv.projectPoints(XYZ, cv.Rodrigues(C[:3, :3])[0], C[:3, 3], K, D)
            stamp = (seed * 100 + i) * 10**9
            meta = dict(stamp_ns=stamp, joint_stamp_ns=stamp, q=q, head_arm=arm if cam == "head" else None)
            view = View(f"{i}.png", XYZ, uv.reshape(-1, 2), meta)
            views[cam].append(view)
            poses[cam].append(lens.pose(view, INTR[cam]))
    return views, poses


class HandeyeTests(unittest.TestCase):
    def check_solution(self, result):
        for cam, T in MOUNTS.items():
            np.testing.assert_allclose(result[he.KEYS[cam]], T, atol=1e-6)
        views, poses = samples(12, count=5)
        validation = he.verify(FakeRobot(), views, poses, result)
        for rows in validation.values():
            self.assertLess(max(v["mm"] for v in rows.values()), 1e-3)

    def test_two_board_locations(self):
        views, poses = samples(1)
        result, stats = he.solve(FakeRobot(), views, INTR, poses, [samples(2, count=4)])
        self.assertEqual(stats["head_mode"], "shared_board")
        self.assertIn("T_torso_link4_board_2", result)
        self.check_solution(result)

    def test_moving_board_in_head_view(self):
        views, poses = samples(2, "right")
        result, stats = he.solve(FakeRobot(), views, INTR, poses)
        self.assertEqual(stats["head_mode"], "eye_to_hand")
        self.assertIn("T_right_gripper_link_board", result)
        self.check_solution(result)
        with self.assertRaisesRegex(ValueError, "静止板"):
            he.verify(FakeRobot(), views, poses, result)
        views["head"][0].meta["head_arm"] = None
        with self.assertRaisesRegex(ValueError, "混用"):
            he.solve(FakeRobot(), views, INTR, poses)

    def test_reject_motion_degeneracy_stale_joints_and_mirrors(self):
        views, poses = samples(3)
        v = views["left"][0]
        v.meta["joint_stamp_ns"] += 21_000_000
        with self.assertRaisesRegex(ValueError, "时间戳"):
            he.arm_fk(FakeRobot(), "left", v)
        v.meta["joint_stamp_ns"] = v.meta["stamp_ns"]
        for shot in views["left"]:
            shot.meta["q"][:] = 0
        with self.assertRaisesRegex(ValueError, "转动方向"):
            he.solve(FakeRobot(), views, INTR, poses)
        solve.check_facing(views, BOARD)
        v.uv = v.uv.reshape(6, 8, 2)[:, ::-1].reshape(-1, 2)
        with self.assertRaisesRegex(ValueError, "方向不一致"):
            solve.check_facing(views, BOARD)
