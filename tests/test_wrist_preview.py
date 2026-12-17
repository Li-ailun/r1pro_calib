"""用 GP200 合成原图和模拟的 ROS 消息，检查实际按键、提示及续拍。"""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

import capture
import target
from workflow import GP200, sample_dir


BOARD = target.load_board(GP200)


def message(ms, x=160, y=120):
    grid = np.kron(np.indices((9, 12)).sum(axis=0) % 2, np.ones((24, 24))) * 230 + 12
    image = np.full((480, 640), 244, np.uint8)
    image[y:y+216, x:x+288] = grid
    header = NS(stamp=NS(sec=ms//1000, nanosec=(ms%1000)*capture.MS), frame_id="rgb")
    return NS(header=header, data=cv.imencode(".jpg", image)[1], format="jpeg")


class WristCaptureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def simulate(self, side, split, start, x, preview=True):
        frames, callbacks = [], {}
        def subscribe(cls, topic, callback, qos):
            callbacks[topic] = callback
            callback(message(start, x))
        def key(delay):
            if len(frames) < 2:   # 初始等待，随后显示第一次检测结果
                return -1
            if len(frames) == 2 and not getattr(key, "delivered", False):
                key.delivered = True
                callbacks[capture.IMAGES[side]](message(start + 200, x))
                return ord(" ")   # 尚未验证静止，不能写入
            if len(frames) < 3:
                return -1
            if not getattr(key, "pressed", False):
                key.pressed = True
                return ord(" ")
            return ord("q")
        end = time.monotonic() + 4
        modules = {"rclpy": NS(ok=lambda: time.monotonic() < end, spin_once=lambda *a, **k: time.sleep(.002)),
                   "rclpy.qos": NS(qos_profile_sensor_data=None),
                   "sensor_msgs.msg": NS(CompressedImage=object, JointState=object)}
        args = NS(stage="intrinsics", root=self.root, camera=side, split=split,
                  topic=None, preview=preview, head_arm=None, board=GP200)
        stdin = StringIO("" if preview else "\nq\n")
        with patch.dict(sys.modules, modules), patch.object(sys, "stdin", stdin), \
                patch.object(capture.select, "select", return_value=([stdin], [], [])), \
                patch.multiple(cv, namedWindow=lambda *a: None,
                               imshow=lambda title, image: frames.append(image), waitKey=key), \
                redirect_stdout(StringIO()) as output:
            capture.capture(NS(create_subscription=subscribe), args, BOARD)
        self.assertLess(time.monotonic(), end, output.getvalue())
        self.assertEqual(list(callbacks), [capture.IMAGES[side]])
        return frames, output.getvalue()

    def test_train_raw_pixels_step_and_resume(self):
        frames, log = self.simulate("left", "train", 1000, 160)
        folder = sample_dir(self.root, "intrinsics", "left")
        self.assertEqual([p.name for p in folder.glob("*.png")], ["1200000000.png"], log)
        self.assertGreater(frames[0].shape[1], 640)
        self.assertGreater(frames[0].shape[0], 480)
        self.assertFalse(np.array_equal(frames[2][480:], frames[-1][480:]))
        np.testing.assert_array_equal(cv.imread(str(folder/"1200000000.png")), capture.decode(message(1200)))
        meta = json.loads((folder/"1200000000.json").read_text())
        self.assertEqual(meta["pose_guide"]["number"], 1)
        self.assertEqual(meta["pose_guide"]["total"], 30)
        self.assertIn("02/30", log)
        _, log = self.simulate("left", "train", 2000, 292)
        self.assertIn("02/30", log)
        meta = json.loads((folder/"2200000000.json").read_text())
        self.assertEqual(meta["pose_guide"]["number"], 2)

    def test_other_split_checks_for_duplicates_but_does_not_inherit_count(self):
        self.simulate("right", "train", 3000, 140, preview=False)
        folder = sample_dir(self.root, "intrinsics", "right", "valid")
        _, log = self.simulate("right", "valid", 4000, 140)
        self.assertIn("重复", log)
        self.assertFalse(list(folder.glob("*.png")))
        _, log = self.simulate("right", "valid", 5000, 22)
        self.assertIn("01/10", log)
        meta = json.loads((folder/"5200000000.json").read_text())
        self.assertEqual((meta["camera"], meta["split"]), ("right", "valid"))
        self.assertEqual(meta["pose_guide"]["total"], 10)
        self.assertEqual(meta["pose_guide"]["index"], 1)
        _, log = self.simulate("left", "valid", 5000, 22, preview=False)
        self.assertIn("01/10", log)
        self.assertIn("02/10", log)
