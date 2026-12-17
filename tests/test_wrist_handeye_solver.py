"""双腕离线求解。用合成投影和实测格式的元数据，不连接 ROS。"""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

import capture
import handeye as he
import mounts
import solve
import target
from tests.test_workflow import observations, rigid, Robot
import workflow


BOARD = target.load_board(workflow.GP200)


def make_dataset(root, side):
    """在固定板的 25 个视角生成原图。用 5 个分散的位置独立验收。"""
    out = root / "results"
    out.mkdir(exist_ok=True)
    K = np.array([[540., 0., 320.], [0., 540., 240.], [0., 0., 1.]])
    src = dict(size=[640, 480], topic=capture.IMAGES[side], frame_id=side)
    info = dict(model="pinhole", camera=side, K=K.tolist(), D=[0.]*5, square_mm=15.,
                source=src, board=BOARD, sample_stamps_ns=[100])
    (out / f"{side}.json").write_text(json.dumps(info))
    board = np.repeat(np.repeat(np.indices((9, 12)).sum(0) % 2, 60, 0), 60, 1).astype(np.uint8)*255
    X = rigid([.04, -.09, .05], [.02 if side == "left" else -.02, -.05, .08])
    Y = rigid([.08, .14, -.03], [-.05, -.06, .6])
    for i, (u, v) in enumerate((x, y) for x in range(-2, 3) for y in range(-2, 3)):
        split = "valid" if u == v else "train"
        folder = workflow.sample_dir(root, "handeye", side, split)
        folder.mkdir(parents=True, exist_ok=True)
        C = rigid([-.14*v, .14*u, .03*u*v], [.03*u, .025*v, .45])
        C[:3, 3] -= C[:3, :3] @ [.075, .0525, 0.]
        G = Y @ np.linalg.inv(C) @ np.linalg.inv(X)
        q = np.r_[cv.Rodrigues(G[:3, :3])[0].ravel(), G[:3, 3], 0.]
        if side == "left" and i == 0:
            q[3] += .016  # 一张左腕留出图与关节不一致，不能被平均或用于重拟合。
        H = K @ C[:3, [0, 1, 3]]
        M = np.array([[1., 0., -59.5], [0., 1., -59.5], [0., 0., 4000.]])
        image = cv.warpPerspective(board, H @ M, (640, 480), borderValue=255)
        ts = (i+1) * 10**9
        meta = dict(stage="handeye", camera=side, split=split, topic=src["topic"], frame_id=side,
                    origin_uv=(H[:2, 2]/H[2, 2]).tolist(), board=BOARD, stamp_ns=ts,
                    joint_topic=capture.ARMS[side], joint_stamp_ns=ts, q=q.tolist(),
                    joint_names_raw=[side + "_arm"],
                    torso=dict(q=[0.]*4, joint_topic=capture.TORSO, joint_stamp_ns=ts))
        cv.imwrite(str(folder / f"{ts}.png"), image)
        (folder / f"{ts}.json").write_text(json.dumps(meta))
    return X


class WristHandeyeTests(unittest.TestCase):
    def test_cannot_silently_drop_unpaired_or_undetectable_validation_images(self):
        self.addCleanup(cv.setNumThreads, cv.getNumThreads())
        cv.setNumThreads(2)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_dataset(root, "right")
            intr = json.loads((root / "results/right.json").read_text())
            for split, suffix in [("valid", "png"), ("train", "json")]:
                folder = workflow.sample_dir(root, "handeye", "right", split)
                path = sorted(folder.glob(f"*.{suffix}"))[-1]
                saved = path.read_bytes()
                path.unlink()
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, path.stem):
                    mounts.calibrate(Robot(), root, "right", intr, "test")
                path.write_bytes(saved)
            corrupt = workflow.sample_dir(root, "handeye", "right", "valid") / "1000000000.png"
            cv.imwrite(str(corrupt), np.zeros((480, 640), np.uint8))
            with self.assertRaisesRegex(ValueError, corrupt.name):
                mounts.calibrate(Robot(), root, "right", intr, "test")

    def test_wrists_command_reports_both_sides_and_leaves_head_and_combined_intact(self):
        self.addCleanup(cv.setNumThreads, cv.getNumThreads())
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "results"
            truth = {side: make_dataset(root, side) for side in he.WRISTS}
            for name in ("handeye_head.json", "extrinsics.json"):
                (out / name).write_text("untouched")
            argv = ["solve.py", "handeye", "wrists", "--root", td, "--out", str(out), "--urdf", __file__]
            log = StringIO()
            with patch.object(sys, "argv", argv), patch.object(he, "Robot", return_value=Robot()), redirect_stdout(log):
                solve.main()
            for name in ("handeye_head.json", "extrinsics.json"):
                self.assertEqual((out / name).read_text(), "untouched")
            for side in he.WRISTS:
                path = out / f"handeye_{side}.json"
                data = json.loads(path.read_text())
                self.assertEqual(data["camera"], side)
                self.assertIn(str(path), log.getvalue())
                self.assertEqual(data["validation"]["passed"], side == "right")
                self.assertEqual(data["validation"]["count"], 5)
                self.assertGreater(data["training"]["rotation_spread_deg"], 4.)
                self.assertLess(he.error(truth[side], np.asarray(data["transforms"][he.KEYS[side]]))["mm"], 2.)
                self.assertIn("Park", log.getvalue())
                for name in data["validation"]["board_deviation_by_image"]:
                    self.assertIn(name, log.getvalue())
            self.assertIn("平移超限", log.getvalue())

    def test_park_diagnostic_and_final_mount_do_not_fit_the_validation_set(self):
        intr, truth, views = observations("right")
        clean = mounts.fit(Robot(), "right", intr, views[:16], views[16:])
        views[-1].meta["q"][3] += .012
        bad = mounts.fit(Robot(), "right", intr, views[:16], views[16:])
        np.testing.assert_allclose(bad["transforms"][he.KEYS["right"]], truth, atol=1e-6)
        self.assertEqual(clean["transforms"], bad["transforms"])
        for before, after in [(clean, bad), (clean["park_only"], bad["park_only"])]:
            self.assertTrue(before["validation"]["passed"])
            self.assertFalse(after["validation"]["passed"])
            self.assertAlmostEqual(after["validation"]["max"]["mm"], 12., places=4)
            self.assertEqual(before["training"], after["training"])

    def test_duplicate_validation_image_or_pose_even_with_fresh_timestamp(self):
        for kind in ("uv", "q", "previous_valid"):
            intr, _, views = observations("left")
            for v in views:
                v.meta["board"] = BOARD
            if kind == "uv":
                views[-1].uv = views[0].uv[::-1] + .1
            else:
                other = views[0] if kind == "q" else views[-2]
                views[-1].meta["q"] = np.array(other.meta["q"]) + .001
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "重复"):
                mounts.fit(Robot(), "left", intr, views[:16], views[16:])

    def test_reject_mixed_feedback_even_if_stamp_matches(self):
        for wrong in [dict(joint_topic=capture.ARMS["right"]),
                      dict(joint_names_raw=["right_arm"]), dict(joint_names_raw=["right_arm_joint1"]),
                      dict(joint_names_raw="right_arm"), dict(joint_names_raw=[None])]:
            intr, _, views = observations("left")
            views[-1].meta.update(wrong)
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, "另一侧|侧别"):
                mounts.fit(Robot(), "left", intr, views[:16], views[16:])

    def test_existing_in_memory_views_without_topic_still_fit(self):
        intr, truth, views = observations("left")
        for view in views:
            del view.meta["joint_topic"]
        result = mounts.fit(Robot(), "left", intr, views[:16], views[16:])
        np.testing.assert_allclose(result["transforms"][he.KEYS["left"]], truth, atol=1e-6)
