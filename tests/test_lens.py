"""合成角点直接用 OpenCV 投影，独立检验模型选择和板位姿。"""
import json
from types import SimpleNamespace
import unittest

import cv2 as cv
import numpy as np

import lens


SIZE = [640, 480]
BOARD = np.column_stack((np.indices((8, 6)).reshape(2, -1).T - [3.5, 2.5],
                         np.zeros(48))) * .027


def camera(model, distortion, f=500):
    return dict(model=model, K=[[f, 0, 318], [0, f-2, 243], [0, 0, 1]], D=distortion)


def sample(intr, r, t, name="image"):
    fn = cv.fisheye.projectPoints if intr["model"] == "fisheye" else cv.projectPoints
    pts, _ = fn(BOARD[:, None], r, t, np.array(intr["K"], float), np.array(intr["D"], float))
    uv = pts[:, 0]
    mask = ((uv >= 0) & (uv < SIZE)).all(axis=1)
    return SimpleNamespace(name=name, xyz=BOARD[mask], uv=uv[mask])


def series(intr, extent=1):
    rng = np.random.default_rng(75)
    views = []
    while len(views) < 18:
        r = rng.uniform(-.55, .55, 3)
        z = rng.uniform(.3, .48)
        x, y = rng.uniform(-1., 1., 2) * np.array([320., 240.]) * extent / intr["K"][0][0]
        v = sample(intr, r, z * np.array([x, y, 1]), f"{len(views)}.png")
        if len(v.xyz) >= 20:
            v.uv += rng.normal(0., .016, v.uv.shape)
            views.append(v)
    return views


class LensTests(unittest.TestCase):
    def test_auto_selects_pinhole_in_near_tie_and_reports_held_out_edges(self):
        intr = camera("pinhole", [0.] * 5)
        views = series(intr)
        result = lens.calibrate(views, {"size": SIZE}, "auto", 27)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["model"], "pinhole")
        self.assertEqual(set(result["model_comparison"]), {"pinhole", "fisheye", "rational"})
        self.assertEqual(len(result["D"]), 5)
        self.assertLess(result["holdout_edge_rms_px"], .05)
        self.assertLess(result["holdout_p95_px"], .08)
        self.assertGreater(result["holdout_edge_points"], 50)
        self.assertEqual(np.sum(result["coverage_grid_5x5"]), sum(len(v.uv) for v in views))
        np.testing.assert_allclose(result["K"], intr["K"], atol=.3)

    def test_auto_finds_wide_fisheye(self):
        intr = camera("fisheye", [-.03, .012, -.004, .0008], 335)
        result = lens.calibrate(series(intr, 1.35), {"size": SIZE}, "auto", 27)
        self.assertEqual(result["model"], "fisheye")
        self.assertEqual(len(result["D"]), 4)
        self.assertLess(result["holdout_rms_px"], .04)

    def test_rational_fit_returns_eight_coefficients(self):
        intr = camera("rational", [.8, .3, .001, -.0008, .015, 1.2, .5, .027], 420)
        result = lens.fit(series(intr, 1.2), SIZE, "rational")
        self.assertEqual(len(result["D"]), 8)
        self.assertLess(result["rms_px"], .04)

    def test_auto_recovers_wide_angle_with_tangential_distortion(self):
        intr = camera("rational", [.4, .05, .001, -.001, .01, .8, .1, .02], 420)
        result = lens.calibrate(series(intr, 1.15), {"size": SIZE}, "auto", 27)
        self.assertEqual(result["model"], "rational")
        self.assertLess(result["holdout_edge_rms_px"], .04)
        if result.get("fixed_coefficients"):
            self.assertEqual(result["fixed_coefficients"], ["k6"])
            self.assertEqual(result["D"][7], 0.)

    def test_reversed_points_at_wide_angles_are_in_front_of_camera(self):
        r, t = np.array([.21, -.43, .23]), np.array([.37, .2, .33])
        intr = camera("fisheye", [.01, -.012, .004, -.0008], 335)
        v = sample(intr, r, t)
        v.uv = v.uv[::-1]
        pose = lens.pose(v, intr)
        self.assertGreater(pose[2, 3], 0.)
        np.testing.assert_allclose(lens.project(v.xyz, pose, intr), v.uv, atol=1e-6)

    def test_rejects_folds_and_poles_between_center_and_corner(self):
        for intr in (camera("pinhole", [-.3, 0, 0, 0, 0]),
                     camera("pinhole", [0, 0, .2, 0, 0]),
                     camera("rational", [-4., 0, 0, 0, 0, -4., 0, 0]),
                     camera("fisheye", [-.4, 0., 0., 0.])):
            with self.subTest(model=intr["model"]):
                with self.assertRaises(ValueError):
                    lens.validate_model(intr, SIZE)

    def test_rejects_intrinsics_outside_supported_opencv_convention(self):
        intr = camera("pinhole", [0.] * 5)
        intr["K"][0][1] = .1
        with self.assertRaises(ValueError):
            lens.validate_model(intr, SIZE)

    def test_outlier_is_flagged_without_discarding_any_data(self):
        views = series(camera("pinhole", [0.] * 5, 450))
        views[1].uv[0] += 4.
        result = lens.calibrate(views, {"size": SIZE}, "pinhole", 27)
        self.assertIn(views[1].name, result["outlier_images"])
        self.assertEqual(len(result["rms_px_by_image"]), len(views))

    def test_no_edge_points_means_no_claim_of_edge_precision(self):
        views = series(camera("pinhole", [.12, 0., 0., 0., 0.], 450), .06)
        result = lens.calibrate(views, {"size": SIZE}, "pinhole", 27)
        self.assertIsNone(result["holdout_edge_rms_px"])
        self.assertEqual(result["coverage_grid_5x5"][0][0], 0)
        self.assertTrue(result["warnings"])
