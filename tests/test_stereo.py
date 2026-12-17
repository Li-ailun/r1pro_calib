"""用已知左右相机直接投影棋盘，独立验证外参方向、映射和留出误差。"""
import json
import unittest

import cv2 as cv
import numpy as np

import stereo
from vision import View


BOARD = dict(type="chessboard", inner_cols=11, inner_rows=8, square_mm=45.)
SIZE = [640, 480]
SOURCES = {s: dict(topic=f"/{s}", frame_id=s, size=SIZE) for s in ("left", "right")}


def synthetic(fish=False, tx=-.12, size=SIZE):
    rng = np.random.default_rng(361)
    shape = (BOARD["inner_cols"], BOARD["inner_rows"])
    grid = np.mgrid[:shape[0], :shape[1]].T.reshape(-1, 2)
    xyz = np.column_stack([grid, np.zeros(len(grid))]) * .045
    f = (351. if fish else 470.) * np.hypot(*size)/800
    cx, cy = np.array(size)/2
    K1 = np.array([[f, 0., cx-2.], [0., f+2., cy-3.], [0., 0., 1.]])
    K2 = np.array([[f-4., 0., cx+2.], [0., f-1., cy+1.], [0., 0., 1.]])
    D = np.array([-.03, .012, -.004, .0008] if fish else [-.08, .04, .0005, -.0003, -.001])
    project = cv.fisheye.projectPoints if fish else cv.projectPoints
    T = np.eye(4)
    T[:3, :3] = cv.Rodrigues(np.array([.013, -.018, .007]))[0]
    T[:3, 3] = [tx, .001, -.005]
    views = {s: [] for s in SOURCES}
    while len(views["left"]) < 23:
        R = cv.Rodrigues(rng.uniform(-.6, .6, 3))[0]
        z = rng.uniform(.65, 1.3)
        center = np.r_[rng.uniform(-.65, .65, 2), 1.] * z
        t = center - R @ xyz.mean(axis=0)
        uv1 = project(xyz[:, None], cv.Rodrigues(R)[0], t, K1, D)[0][:, 0]
        uv2 = project(xyz[:, None], cv.Rodrigues(T[:3, :3] @ R)[0],
                      T[:3, :3] @ t + T[:3, 3], K2, D)[0][:, 0]
        if any((uv < 2).any() or (uv >= np.array(size)-2).any() for uv in [uv1, uv2]):
            continue
        i = len(views["left"])
        for side, uv in zip(("left", "right"), (uv1, uv2)):
            uv += rng.normal(0., .012, uv.shape)
            views[side].append(View(f"{i}.png", xyz, uv, dict(stamp_ns=100+i)))
    return ({s: v[:18] for s, v in views.items()}, {s: v[18:] for s, v in views.items()}, T)


class StereoTests(unittest.TestCase):
    def test_auto_direction_intrinsics_and_both_rectified_sizes(self):
        train, valid, truth = synthetic()
        result, maps = stereo.solve(train, valid, SOURCES, BOARD)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["disparity_sign"], 1)
        self.assertAlmostEqual(result["baseline_m"], np.linalg.norm(truth[:3, 3]), delta=.0005)
        np.testing.assert_allclose(result["T_right_left"], truth, atol=.001)
        for side, camera in [("left", "head"), ("right", "head_right")]:
            intr = result[side]
            self.assertEqual(intr["model"], "pinhole")
            self.assertEqual(intr["camera"], camera)
            self.assertEqual(intr["source"], SOURCES[side])
            self.assertEqual(intr["board"], BOARD)
            self.assertEqual(intr["sample_stamps_ns"], list(range(100, 118)))
        v = result["verification"]
        self.assertTrue(v["passed"])
        self.assertEqual(v["pairs"], 5)
        self.assertEqual(v["points"], 5*88)
        self.assertLess(max(v["reprojection_rms_px"].values()), .06)
        self.assertAlmostEqual(v["grid_spacing_mm"]["median"], 45., delta=.1)
        self.assertLess(v["depth_vs_left_pnp_mm"]["p95"], 2.)
        epi = v["epipolar_abs_y_px"]
        self.assertLess(epi["full"]["p95"], .06)
        self.assertAlmostEqual(epi["half"]["mean"], epi["full"]["mean"]/2)
        for name, size in (("full", SIZE), ("half", [320, 240])):
            rect = result["rectification"][name]
            self.assertEqual(rect["size"], size)
            # 两个 P 将同一空间点投到左右目，Q 的逆运算必须还原米制坐标。
            point = np.array([.05, -.08, 1.25, 1.])
            pixels = []
            for idx, side in enumerate(("left", "right"), 1):
                P, R = np.array(rect[f"P{idx}"]), np.array(rect[f"R{idx}"])
                projected = P @ point
                pixels.append(projected[:2] / projected[2])
                x, y = (maps[f"{name}_{side}_{k}"] for k in "xy")
                self.assertEqual(x.shape, tuple(size[::-1]))
                self.assertEqual(x.dtype, np.float32)
                # 反查映射到原图的点并独立校正，检查源图分辨率、方向及半尺寸偏移。
                uv = np.array([[[x[93, 120], y[93, 120]]]], float)
                K, D = np.array(result[side]["K"]), np.array(result[side]["D"])
                back = cv.undistortPoints(uv, K, D, R=R, P=P)
                np.testing.assert_allclose(back.ravel(), [120, 93], atol=.001)
            q = np.array(rect["Q"]) @ [*pixels[0], pixels[0][0]-pixels[1][0], 1.]
            np.testing.assert_allclose(q / q[3], point, atol=1e-10)

    def test_fisheye_positive_tx_preserves_topic_order(self):
        size = [1920, 1080]
        sources = {s: dict(src, size=size) for s, src in SOURCES.items()}
        train, valid, truth = synthetic(fish=True, tx=.11, size=size)
        result, maps = stereo.solve(train, valid, sources, BOARD, "fisheye")
        self.assertEqual(result["disparity_sign"], -1)
        self.assertTrue(any("Tx" in s for s in result["warnings"]))
        np.testing.assert_allclose(result["T_right_left"], truth, atol=.001)
        self.assertTrue(result["verification"]["passed"])
        self.assertAlmostEqual(result["verification"]["grid_spacing_mm"]["median"], 45., delta=.1)
        self.assertEqual(maps["full_left_y"].shape, (1080, 1920))
        self.assertEqual(maps["half_right_x"].shape, (540, 960))
        self.assertTrue(np.isfinite(maps["half_right_x"]).all())

    def test_held_out_vertical_shift_fails_without_affecting_fit(self):
        train, valid, truth = synthetic()
        for right in valid["right"]:
            right.uv[:, 1] += 2.
        result, _ = stereo.solve(train, valid, SOURCES, BOARD, "pinhole")
        np.testing.assert_allclose(result["T_right_left"], truth, atol=.001)
        v = result["verification"]
        self.assertFalse(v["passed"])
        self.assertGreater(v["epipolar_abs_y_px"]["full"]["mean"], 1.)
        self.assertGreater(v["reprojection_rms_px"]["left_to_right"], 1.)
        self.assertLess(v["reprojection_rms_px"]["right"], .1)

    def test_mean_below_goal_can_still_fail_strict_check(self):
        train, valid, _ = synthetic()
        valid["right"][0].uv[:, 1] += 1.5
        result, _ = stereo.solve(train, valid, SOURCES, BOARD, "rational")
        v = result["verification"]
        self.assertTrue(v["passed"])
        self.assertFalse(v["strict_passed"])
        self.assertGreater(v["epipolar_abs_y_px"]["full"]["p95"], .5)

    def test_wrong_disparity_sign_produces_no_depth_estimate(self):
        train, _, _ = synthetic()
        _, valid, _ = synthetic(tx=.12)
        result, _ = stereo.solve(train, valid, SOURCES, BOARD, "pinhole")
        json.dumps(result, allow_nan=False)
        v = result["verification"]
        self.assertFalse(v["passed"])
        self.assertEqual(v["invalid_depth_points"], v["points"])
        self.assertIsNone(v["grid_spacing_mm"]["median"])
        self.assertIsNone(v["depth_vs_left_pnp_mm"])

    def test_same_camera_twice_has_no_baseline(self):
        train, valid, _ = synthetic()
        train["right"] = train["left"]
        with self.assertRaisesRegex(ValueError, "基线"):
            stereo.solve(train, valid, SOURCES, BOARD, "pinhole")

    def test_reject_empty_or_unpaired_holdout(self):
        train, valid, _ = synthetic()
        for bad in (dict(left=[], right=[]), dict(valid, right=valid["right"][:-1])):
            with self.assertRaisesRegex(ValueError, "成对"):
                stereo.solve(train, bad, SOURCES, BOARD)
