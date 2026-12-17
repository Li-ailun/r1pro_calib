"""仅用合成图像、内存中的消息和模拟点击验证采集，不启动 ROS 或打开窗口。"""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

import capture
import vision


BOARD = dict(type="chessboard", inner_cols=6, inner_rows=5, square_mm=30.0)


def header(ms):
    return NS(stamp=NS(sec=ms // 1000, nanosec=ms % 1000 * capture.MS), frame_id="test")


class CaptureTests(unittest.TestCase):
    def test_head_and_wrist_topic_names(self):
        for side in ("left", "right"):
            self.assertEqual(capture.HEAD_TOPICS[side],
                             f"/hdas/camera_head/{side}_raw/image_raw_color/compressed")
            self.assertEqual(capture.IMAGES[side],
                             f"/hdas/camera_wrist_{side}/color/image_raw/compressed")
        self.assertEqual(capture.IMAGES["head"], capture.HEAD_TOPICS["left"])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "extrinsics/head"
        img = np.full((1080, 1920), 255, np.uint8)
        img[240:600, 300:720] = np.kron(np.indices((6, 7)).sum(axis=0) % 2, np.ones((60, 60))) * 255
        self.msg = NS(header=header(3000), data=cv.imencode(".jpg", img)[1])
        self.now = 3100
        self.topics = {}

    def simulate(self, click=None, arm=None, allow_order=True):
        def subscribe(cls, topic, callback, qos):
            self.topics[topic] = callback
            if topic == capture.IMAGES["head"]:
                callback(self.msg)
            else:
                for ms in range(2700, 3101, 20):
                    callback(NS(header=header(ms), name=[arm + "_arm"], position=list(range(7))))

        node = NS(create_subscription=subscribe,
                  get_clock=lambda: NS(now=lambda: NS(nanoseconds=self.now * capture.MS)))
        until = time.monotonic() + 6
        fake_ros = NS(ok=lambda: time.monotonic() < until, spin_once=lambda *a, **k: time.sleep(.001))
        modules = {"rclpy": fake_ros, "rclpy.qos": NS(qos_profile_sensor_data=None),
                   "sensor_msgs.msg": NS(CompressedImage=object, JointState=object)}
        args = NS(root=self.root, board=capture.DEFAULT_BOARD, camera="head", stage="extrinsics", preview=click is not None,
                  topic=None, head_arm=arm, hdas_order=allow_order)
        stdin = StringIO("" if args.preview else "\nq\n")
        output = StringIO()
        imshow, mouse = Mock(), Mock()

        def wait_key(ms):
            if not imshow.called:
                return -1
            if self.now == 4100:
                return ord("q")
            # 点击前收到更新一秒的图像，保存的图和关节仍须对应屏幕上旧帧的曝光时间。
            self.now = 4100
            self.topics[capture.IMAGES["head"]](NS(header=header(4000), data=self.msg.data))
            mouse.call_args.args[1](cv.EVENT_LBUTTONDOWN, *click, 0, None)
            return -1

        with patch.dict(sys.modules, modules), patch.object(sys, "stdin", stdin), \
                patch.object(capture.select, "select", return_value=([stdin], [], [])), \
                patch.multiple(cv, imshow=imshow, namedWindow=Mock(), setMouseCallback=mouse, waitKey=wait_key), \
                redirect_stdout(output):
            capture.capture(node, args, BOARD)
        self.assertTrue(time.monotonic() < until, output.getvalue())
        return output.getvalue()

    def test_click_keeps_displayed_frame_original_pixels_and_arm(self):
        self.simulate(click=(180, 150), arm="right")
        meta = json.loads((self.folder / "3000000000.json").read_text())
        self.assertEqual(meta["origin_uv"], [360, 300])
        self.assertEqual(meta["stamp_ns"], meta["joint_stamp_ns"])
        self.assertEqual(meta["head_arm"], "right")
        self.assertEqual(meta["joint_topic"], capture.ARMS["right"])
        self.assertEqual(meta["q"], list(range(7)))
        self.assertEqual(meta["board"], BOARD)
        self.assertEqual(meta["corners"], 30)
        png = cv.imread(str(self.folder / "3000000000.png"))
        np.testing.assert_array_equal(png, capture.decode(self.msg))
        src = dict(frame_id="test", topic=capture.IMAGES["head"], size=[1920, 1080])
        views, _ = vision.load_views(self.folder, BOARD, intr={"source": src})
        np.testing.assert_allclose(views[0].uv[0], meta["origin_uv"], atol=1)

    def test_middle_corner_is_rejected(self):
        output = self.simulate(click=(240, 210))
        self.assertIn("未保存", output)
        self.assertFalse(list(self.folder.iterdir()))

    def test_headless_static_board_can_be_labeled_later(self):
        output = self.simulate()
        meta = json.loads((self.folder / "3000000000.json").read_text())
        self.assertIsNone(meta["q"])
        self.assertIsNone(meta["head_arm"])
        self.assertNotIn("origin_uv", meta)
        self.assertEqual(list(self.topics), [capture.IMAGES["head"]])
        self.assertIn(f"python3 label.py head --root {self.root}", output)

    def test_common_clock_offset_preserves_raw_image_timestamp(self):
        self.now = 44270
        out = self.simulate()
        self.assertTrue((self.folder / "3000000000.png").exists(), out)
        self.assertEqual(json.loads((self.folder / "3000000000.json").read_text())["stamp_ns"], 3000000000)

    def test_head_arm_requires_hdas_order_for_group_name(self):
        output = self.simulate(arm="left", allow_order=False)
        self.assertIn("--hdas-order", output)
        self.assertFalse(list(self.folder.iterdir()))

    def test_head_arm_disallowed_for_other_stages_and_wrist(self):
        for cmd in ("intrinsics head", "extrinsics right", "check"):
            argv = ["capture.py", *cmd.split(), "--head-arm", "left"]
            with patch.object(sys, "argv", argv), patch.dict(sys.modules, {"rclpy": None}), \
                    redirect_stderr(StringIO()) as stderr:
                with self.assertRaises(SystemExit):
                    capture.main()
                self.assertIn("--head-arm 仅用于 extrinsics head", stderr.getvalue())
