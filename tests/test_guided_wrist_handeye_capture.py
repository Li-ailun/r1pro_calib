"""双腕手眼命令通过模拟 ROS、桌面输入和临时文件运行，不连接实机。"""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
import pinocchio  # 在 patch.dict(sys.modules) 前只加载一次原生扩展。

import capture
from tests.test_wrist_preview import message

TORSO = "/hdas/feedback_torso"


class GuidedWristHandeyeCaptureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addCleanup(cv.setNumThreads, cv.getNumThreads())

    def run_cli(self, camera, key, spin=lambda: None, extra=(), guided=True):
        active, output = {}, StringIO()
        self.topics = []
        self.active = active
        self.mouse = None
        self.shown = 0
        deadline = time.monotonic() + 12

        def subscribe(cls, topic, callback, qos):
            self.assertNotIn(topic, active)
            self.topics.append(topic)
            active[topic] = callback
            return topic

        def spin_once(node, timeout_sec):
            self.assertLess(time.monotonic(), deadline, output.getvalue()[-800:])
            spin()
            time.sleep(.001)

        def show(title, image):
            # 只统计相机画面，不包含启动时的等待页。
            if np.all(image[460, 560] > 230):
                self.shown += 1

        node = NS(create_subscription=subscribe, destroy_subscription=active.pop, destroy_node=active.clear)
        ros = NS(init=lambda args: None, create_node=lambda *a, **k: node, spin_once=spin_once,
                 ok=lambda: True, shutdown=lambda: None)
        modules = {"rclpy": ros, "rclpy.qos": NS(qos_profile_sensor_data=None),
                   "sensor_msgs.msg": NS(CompressedImage=object, JointState=object)}
        args = ["capture.py", "handeye", camera, "--preview", "--hdas-order",
                "--root", str(self.root), *extra]
        if guided:
            args.append("--guided")
        with patch.dict(sys.modules, modules), patch.object(sys, "argv", args), \
                patch.dict(os.environ, {"DISPLAY": ":mock"}), \
                patch.object(capture.select, "select", return_value=([], [], [])), \
                patch.multiple(cv, namedWindow=lambda *a: None, imshow=show, waitKey=key,
                               setMouseCallback=lambda title, cb: setattr(self, "mouse", cb),
                               destroyAllWindows=lambda: None, destroyWindow=lambda title: None), \
                redirect_stdout(output), redirect_stderr(output):
            capture.main()
        return output.getvalue()

    def test_q_pauses_before_switching_sides(self):
        for camera, side in (("left", "left"), ("right", "right"), ("wrists", "left")):
            with self.subTest(camera=camera):
                self.run_cli(camera, lambda delay: ord("q"))
                self.assertCountEqual(self.topics, [
                    f"/hdas/camera_wrist_{side}/color/image_raw/compressed",
                    f"/hdas/feedback_arm_{side}", TORSO,
                ])
                self.assertFalse(list(self.root.rglob("*.png")))

    def test_rejects_topic_or_split_overrides(self):
        for extra in (("--topic", "/wrong/color"), ("--split", "valid")):
            with self.subTest(extra=extra), self.assertRaises(SystemExit) as failure:
                self.run_cli("left", lambda _: ord("q"), extra=extra)
            self.assertEqual(failure.exception.code, 2)
            self.assertFalse(self.topics)

    def test_single_wrist_manual_validation_still_uses_explicit_split(self):
        self.run_cli("right", lambda _: ord("q"), extra=("--split", "valid"), guided=False)
        self.assertTrue((self.root / "handeye/valid/right").is_dir())
        self.assertFalse((self.root / "handeye/train/right").exists())

    @staticmethod
    def pose(side, i):
        # 五行五列棋盘位置，倒数两个关节分别绕两个不同方向变化。
        row, col = divmod(i, 5)
        x, y = 48 + 48*col, 36 + 36*row
        q = [.1 if side == "left" else -.1, 0., 0., -1.56, 0., .16*(row-2), .16*(col-2)]
        return x, y, q

    def seed(self, side, n):
        board = dict(type="chessboard", inner_cols=11, inner_rows=8, square_mm=15.)
        for i in range(n):
            split = "train" if i < 20 else "valid"
            folder = self.root / "handeye" / split / side
            folder.mkdir(parents=True, exist_ok=True)
            x, y, q = self.pose(side, i)
            uv = (np.mgrid[:11, :8].T.reshape(-1, 2)*24 + [x+23.5, y+23.5]).tolist()
            stamp = (10 + i + (40 if side == "right" else 0)) * 10**9
            path = folder / f"{stamp}.png"
            self.assertTrue(cv.imwrite(str(path), capture.decode(message(stamp//10**6, x, y))))
            meta = dict(stage="handeye", camera=side, topic=capture.IMAGES[side], frame_id="rgb",
                        split=split, width=640, height=480, board=board, stamp_ns=stamp,
                        corners=88, uv=uv, origin_uv=uv[0], sharpness=800.,
                        q=q, joint_topic=capture.ARMS[side], joint_stamp_ns=stamp,
                        joint_names_raw=[side+"_arm"],
                        torso=dict(q=[.47, -1.12, -1.24, 0.], joint_topic=TORSO,
                                   joint_stamp_ns=stamp, joint_names_raw=["torso"]))
            path.with_suffix(".json").write_text(json.dumps(meta))

    def run_views(self, camera, poses, click=True, finish=False):
        # 每个新姿态发两张静止图，关节消息覆盖完整曝光窗口。
        state = NS(index=0, sent=0, last_joint=0, next_frame=0., keys=iter([32, 13, ord("q")]))

        def spin():
            if state.index == len(poses) or state.sent > self.shown or state.sent >= 2:
                return
            if time.monotonic() < state.next_frame:
                return
            state.next_frame = time.monotonic() + .18
            side, i = poses[state.index]
            x, y, q = self.pose(side, i)
            self.assertEqual(set(self.active), {capture.IMAGES[side], capture.ARMS[side], TORSO})
            ms = int(time.monotonic()*1000) + 200000 + 450*state.index
            for t in range(ms-300, ms+101, 10):
                if t > state.last_joint:
                    header = NS(stamp=NS(sec=t//1000, nanosec=t%1000*10**6), frame_id="")
                    self.active[TORSO](NS(header=header, name=["torso"], position=[.47, -1.12, -1.24, 0.]))
                    self.active[capture.ARMS[side]](NS(header=header, name=[side+"_arm"], position=q))
                    state.last_joint = t
            self.active[capture.IMAGES[side]](message(ms, x, y))
            state.sent += 1

        def key(delay):
            if state.index >= len(poses):
                self.assertFalse(finish, "两腕各五张验证图保存完成后应自动结束")
                return ord("q")
            if self.shown < 2:
                return -1
            if not click:
                return next(state.keys)
            x, y, _ = self.pose(*poses[state.index])
            # 一次有效点击紧接着一次侧栏误触，后一点击不得覆盖有效原点。
            self.mouse(cv.EVENT_LBUTTONDOWN, x+24, y+24, 0, None)
            self.mouse(cv.EVENT_LBUTTONDOWN, 680, y+24, 0, None)
            self.shown = state.sent = 0
            state.index += 1
            return -1

        return self.run_cli(camera, key, spin)

    def test_space_and_enter_without_origin_never_save(self):
        log = self.run_views("right", [("right", 0)], click=False)
        self.assertIn("READY", log)
        self.assertFalse(list(self.root.rglob("*.png")))
        self.assertFalse(list(self.root.rglob("*.json")))

    def test_click_saves_raw_image_and_both_joint_records_across_split(self):
        self.seed("left", 19)
        log = self.run_views("left", [("left", 19), ("left", 20)])
        for split, i, count in [("train", 19, 20), ("valid", 20, 1)]:
            folder = self.root / "handeye" / split / "left"
            saved = sorted(folder.glob("*.json"), key=lambda p: int(p.stem))
            self.assertEqual(len(saved), count, log)
            path = saved[-1]
            meta = json.loads(path.read_text())
            x, y, q = self.pose("left", i)
            self.assertEqual(meta["origin_uv"], [x+24, y+24])
            self.assertEqual((meta["split"], meta["pose_guide"]["number"]), (split, count))
            self.assertEqual(meta["q"], q)
            self.assertEqual(meta["joint_topic"], "/hdas/feedback_arm_left")
            self.assertEqual(meta["torso"]["q"], [.47, -1.12, -1.24, 0.])
            self.assertEqual(meta["torso"]["joint_topic"], TORSO)
            for record in (meta, meta["torso"]):
                self.assertEqual(record["joint_stamp_ns"], int(path.stem))
            original = capture.decode(message(0, x, y))
            np.testing.assert_array_equal(cv.imread(str(path.with_suffix(".png"))), original)

    def test_dual_resume_switches_all_topics_and_exits_after_right(self):
        for side in ("left", "right"):
            self.seed(side, 24)
        log = self.run_views("wrists", [("left", 24), ("right", 24)], finish=True)
        for side in ("left", "right"):
            folder = self.root / "handeye" / "valid" / side
            saved = sorted(folder.glob("*.json"), key=lambda p: int(p.stem))
            self.assertEqual(len(saved), 5, log)
            last = json.loads(saved[-1].read_text())
            self.assertEqual((last["camera"], last["q"]), (side, self.pose(side, 24)[2]))
        self.run_cli("wrists", lambda delay: self.fail("已完成的两腕不应再等待拍摄"))
        self.assertFalse(self.topics)
