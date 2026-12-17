"""以合成几何验证四路安装外参、留出验收、数据隔离与关节同步。"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

import capture
import handeye as he
import lens
import mounts
import stereo
import target
import workflow
import wrist_intrinsics
from vision import View


def rigid(r, t):
    return he.transform(cv.Rodrigues(np.asarray(r, float))[0], t)


class Robot:
    def fk(self, group, q):
        q = np.asarray(q)
        if group == "torso":
            return rigid([0., q[1] + q[2], q[3]], [.05*q[0], .01, .5 + .04*q[1]])
        return rigid(q[:3], q[3:6])


def observations(camera):
    board = target.load_board(workflow.board_path("handeye", camera))
    xyz = np.zeros((88, 3))
    xyz[:, :2] = np.mgrid[:11, :8].T.reshape(-1, 2) * board["square_mm"] / 1000.
    K = [[440., 0., 320.], [0., 435., 240.], [0., 0., 1.]]
    intr = dict(model="pinhole", K=K, D=[-.06, .01, .0002, .0001, -.001])
    rng = np.random.default_rng(459)
    X = rigid([.04, -.09, .05], [.02, -.05, .08])
    Y = rigid([.08, .14, -.03], [-.18, -.12, 1.7] if camera == "head" else [-.05, -.06, .6])
    views = []
    for i in range(21):
        angles = rng.uniform(-1., 1., size=7) * [.21, .22, .24, .23, .04, .03, .01]
        t = (i+1) * 10**9
        meta = dict(stamp_ns=t, joint_stamp_ns=t, q=angles.tolist(),
                    torso=dict(joint_stamp_ns=t, joint_topic=capture.TORSO, q=[0.]*4))
        if camera == "head":
            meta["torso"]["q"] = angles[:4].tolist()
            G = Robot().fk("torso", angles[:4])
        else:
            meta["joint_topic"] = capture.ARMS[camera]
            G = Robot().fk(camera + "_arm", angles)
        uv = lens.project(xyz, np.linalg.inv(G @ X) @ Y, intr)
        views.append(View(str(t), xyz, uv, meta))
    return intr, X, views


class WorkflowTest(unittest.TestCase):
    def test_board_selection(self):
        for cam, stage, size in (("head", "handeye", 45.), ("head", "verify", 15.),
                                 ("right", "intrinsics", 15.), ("left", "handeye", 15.)):
            b = target.load_board(workflow.board_path(stage, cam))
            self.assertEqual(target.min_corners(b), 88)
            self.assertEqual(b["square_mm"], size)

    def test_recover_mounts_and_keep_held_out_poses_independent(self):
        for camera in he.KEYS:
            intr, truth, views = observations(camera)
            train, valid = views[:16], views[16:]
            solved = mounts.fit(Robot(), camera, intr, train, valid)
            self.assertTrue(solved["validation"]["passed"])
            np.testing.assert_allclose(solved["transforms"][he.KEYS[camera]], truth, atol=1e-6)
            if camera == "head":
                valid[0].meta["torso"]["q"][3] += .05
            else:
                valid[0].meta["q"][2] += .05
            bad = mounts.fit(Robot(), camera, intr, train, valid)
            self.assertFalse(bad["validation"]["passed"])
            np.testing.assert_allclose(bad["transforms"][he.KEYS[camera]], truth, atol=1e-6)

    def test_torso_joint_order_stationary_window_and_sync(self):
        def msg(t, q):
            stamp = NS(sec=3, nanosec=t * capture.MS)
            return NS(header=NS(stamp=stamp), position=q, name=["torso"])
        history = [msg(t, [0., .2, .3, .4]) for t in range(0, 401, 20)]
        with self.assertRaisesRegex(ValueError, "hdas-order"):
            capture.torso_angles(history[0], False)
        matched = capture.matched_pose(history, 3300*capture.MS, "torso", True)
        self.assertEqual(matched["joint_topic"], capture.TORSO)
        history[2].position[0] = .005
        with self.assertRaisesRegex(ValueError, "运动"):
            capture.matched_pose(history, 3300*capture.MS, "torso", True)
        history[0].name = [f"torso_joint{i}" for i in (4, 2, 1, 3)]
        np.testing.assert_allclose(capture.torso_angles(history[0], False), [.3, .2, .4, 0.])
        _, _, views = observations("left")
        views[0].meta["torso"]["q"][2] = .004
        with self.assertRaisesRegex(ValueError, "躯干姿态变化"):
            mounts.check_static_torso(views)
        views[1].meta["torso"]["joint_stamp_ns"] += 21*capture.MS
        with self.assertRaisesRegex(ValueError, "20 ms"):
            mounts.torso_pose(views[1])

    def test_combine_applies_inverse_stereo_once(self):
        urdf = Path(__file__)
        digest = hashlib.sha256(urdf.read_bytes()).hexdigest()
        intr = {c: dict(camera=c, evaluation=dict(rms_px=.2)) for c in mounts.STEREO_KEYS}
        X = rigid([-.12, .04, .1], [.03, .09, .04])
        T = rigid([.01, .014, .001], [.122, -.003, -.005])
        stereo_fit = dict(left=intr["head"], right=intr["head_right"],
                          verification=dict(passed=True), T_right_left=T.tolist())
        parts = {c: dict(camera=c, transforms={key: X.tolist()}, training={}, validation=dict(passed=True),
                         sample_stamps_ns=[1, 2], validation_stamps_ns=[3], urdf_sha256=digest, intrinsics=intr[c])
                 for c, key in he.KEYS.items()}
        combined = mounts.combine(parts, stereo_fit, intr, urdf)
        self.assertTrue(combined["component_goals_met"])
        transforms = combined["transforms"]
        np.testing.assert_allclose(transforms[mounts.HEAD_RIGHT] @ T, X, atol=1e-10)
        parts["head"]["urdf_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "URDF"):
            mounts.combine(parts, stereo_fit, intr, urdf)

    def test_reference_jitter_is_not_hidden_by_averaging(self):
        views, poses = {}, {}
        transforms = {k: np.eye(4) for k in mounts.STEREO_KEYS.values()}
        for c in mounts.STEREO_KEYS:
            views[c] = observations("left" if c.startswith("head") else c)[2][:2]
            for v in views[c]:
                v.meta["q"] = [0.]*7
            poses[c] = [np.eye(4), np.eye(4)]
        poses["head"][0][0, 3] = .012
        poses["head"][1][0, 3] = -.012
        results = mounts.verify_common(Robot(), views, poses, transforms)
        self.assertFalse(results["head_repeatability"]["passed"])
        self.assertTrue(results["left_vs_head"]["passed"])
        views["head"].pop()
        with self.assertRaisesRegex(ValueError, "重复性"):
            mounts.verify_common(Robot(), views, poses, transforms)

    def test_validation_metadata_and_camera_info_selection(self):
        intr, _, views = observations("left")
        intr.update(camera="left", source=dict(size=[640, 480], frame_id="rgb", topic="color"),
                    board=target.load_board(workflow.GP200), square_mm=15., sample_stamps_ns=[901])
        reference = NS(read_text=lambda **_: json.dumps(dict(cameras=dict(left=intr))))
        with patch.object(wrist_intrinsics, "load_views", return_value=(views, None)):
            selected, report = wrist_intrinsics.compare("left", None, intr, reference, "calibrated")
            self.assertEqual(selected["selected"], "calibrated")
            self.assertLess(report["scores"]["camera-info"]["rms_px"], 1e-5)
            views[0].meta["split"] = "train"
            with self.assertRaisesRegex(ValueError, "标记"):
                wrist_intrinsics.compare("left", None, intr, reference, "calibrated")
            views[0].meta["split"] = "valid"
            intr["sample_stamps_ns"] = [views[0].meta["stamp_ns"]]
            with self.assertRaisesRegex(ValueError, "先前"):
                wrist_intrinsics.compare("left", None, intr, reference, "auto")

    def test_rectified_depth_is_rotated_back_before_comparing_z(self):
        rot = rigid([.12, .14, .04], [0, 0, 0])[:3, :3]
        points = np.array([[.03*x, .03*y, .9] for x in range(3) for y in range(3)]) @ rot.T
        left = points[:, :2] / points[:, 2:]
        right = left.copy()
        right[:, 0] -= .122 / points[:, 2]
        Q = np.array([[1., 0, 0, 0], [0, 1., 0, 0], [0, 0, 0, 1.], [0, 0, 1/.122, 0]])
        _, centers = stereo._geometry(left, right, Q, points[:, 2],
                                      dict(inner_rows=3, inner_cols=3, square_mm=30.), rot)
        check = dict(by_pair={"42": dict(center_z_m=centers[0, 2])})
        stats = stereo.compare_known_z(check, {"42": .899})
        self.assertAlmostEqual(stats["mean_bias_mm"], 1.)
        for obj in ({}, {"42": -1}, {"43": 1.}):
            with self.assertRaises(ValueError):
                stereo.compare_known_z(check, obj)
