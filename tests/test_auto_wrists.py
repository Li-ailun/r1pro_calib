"""在临时目录中走完两腕训练、验证和续采，不连接 ROS 或打开窗口。"""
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
from tests.test_wrist_preview import message
from workflow import GP200, sample_dir


BOARD = target.load_board(GP200)
LEFT, RIGHT = capture.IMAGES["left"], capture.IMAGES["right"]
# 每侧验证阶段先故意重复第一张训练图。该帧不能计入 10 张验证图。
POSES = [*range(30), 0, *range(30, 40)] * 2


def prepare(msg, side, board):
    # 位置由合成图的格距确定，省去 80 次角点搜索。其余清晰度、去重和落盘仍走真实采集逻辑。
    grid = np.mgrid[:11, :8].T.reshape(-1, 2)
    xyz = np.column_stack([grid*.015, np.zeros(88)]).astype(np.float32)
    uv = (msg.offset + 23.5 + grid*24).astype(np.float32)
    return capture.Frame(msg, capture.decode(msg), xyz, uv)


class AutomaticWristTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def simulate(self, start=0, stop=len(POSES)):
        # 用完最后一次回车后没有 q 和 EOF。采满后应自行退出。
        stdin = StringIO("\n" * (stop-start) + ("q\n" if stop < len(POSES) else ""))
        output = StringIO()
        active, topics = {}, []
        sent = None
        deadline = time.monotonic() + 12

        def subscribe(cls, topic, callback, qos):
            nonlocal sent
            self.assertFalse(active, "切换阶段前应先释放上一段订阅")
            sent = None
            topics.append(topic)
            active[topic] = callback
            return topic

        def destroy(topic):
            del active[topic]
            return True

        def spin_once(node, timeout_sec):
            nonlocal sent
            self.assertLess(time.monotonic(), deadline, output.getvalue()[-500:])
            i = start + stdin.tell()
            if not active or i >= stop or sent == i:
                time.sleep(.001)
                return
            topic, callback = next(iter(active.items()))
            pose = POSES[i]
            x, y = 20 + 44*(pose % 8) + 5*(topic == RIGHT), 20 + 56*(pose // 8)
            msg = message(50000 + 25*i, x, y)
            msg.header.frame_id = "left_rgb" if topic == LEFT else "right_rgb"
            msg.offset = np.array([x, y])
            callback(msg)
            sent = i

        def ready(*args):
            available = stdin.tell() < len(stdin.getvalue())
            return ([stdin] if available else [], [], [])

        node = NS(create_subscription=subscribe, destroy_subscription=destroy)
        fake = {"rclpy": NS(ok=lambda: time.monotonic() < deadline, spin_once=spin_once),
                "rclpy.qos": NS(qos_profile_sensor_data=None),
                "sensor_msgs.msg": NS(CompressedImage=object, JointState=object)}
        args = NS(stage="intrinsics", camera="wrists", split="train", preview=False,
                  topic=None, board=GP200, head_arm=None, root=self.root)
        with patch.dict(sys.modules, fake), patch.object(sys, "stdin", stdin), \
                patch.object(capture.select, "select", ready), patch.object(capture, "prepare_frame", prepare), \
                redirect_stdout(output):
            capture.capture(node, args, BOARD)
        self.assertLess(time.monotonic(), deadline, output.getvalue()[-500:])
        self.assertFalse(active, "结束时未释放相机订阅")
        self.assertEqual(stdin.tell(), len(stdin.getvalue()), output.getvalue()[-500:])
        return topics

    def check_samples(self):
        for side in ("left", "right"):
            stamps, corners = set(), set()
            for split, total in (("train", 30), ("valid", 10)):
                folder = sample_dir(self.root, "intrinsics", side, split)
                files = sorted(folder.glob("*.png"))
                self.assertEqual(len(files), total)
                self.assertEqual(len(list(folder.glob("*.json"))), total)
                for i, path in enumerate(files, 1):
                    meta = json.loads(path.with_suffix(".json").read_text())
                    self.assertEqual((meta["camera"], meta["split"], meta["topic"], meta["frame_id"]),
                                     (side, split, capture.IMAGES[side], side + "_rgb"))
                    self.assertEqual(meta["pose_guide"]["number"], i)
                    self.assertEqual(meta["pose_guide"]["total"], total)
                    stamps.add(meta["stamp_ns"])
                    corners.add(tuple(meta["uv"][0]))
            self.assertEqual(len(stamps), 40)
            self.assertEqual(len(corners), 40)

    def test_all_four_stages_then_restart_without_subscribing(self):
        self.assertEqual(self.simulate(), [LEFT, LEFT, RIGHT, RIGHT])
        self.check_samples()
        self.assertEqual(self.simulate(start=len(POSES)), [])
        self.check_samples()

    def test_resume_from_partial_left_validation(self):
        self.assertEqual(self.simulate(stop=35), [LEFT, LEFT])
        folder = sample_dir(self.root, "intrinsics", "left", "valid")
        self.assertEqual(len(list(folder.glob("*.png"))), 4)
        self.assertEqual(self.simulate(start=35), [LEFT, RIGHT, RIGHT])
        self.check_samples()

    def test_preview_switches_all_four_stages_and_finishes_without_q(self):
        self.simulate()
        reserved = self.root / "reserved"
        reserved.mkdir()
        for side in ("left", "right"):
            for split in ("train", "valid"):
                folder = sample_dir(self.root, "intrinsics", side, split)
                last = sorted(folder.glob("*.png"))[-1]
                for path in (last, last.with_suffix(".json")):
                    path.rename(reserved / path.name)
        # 每段只差最后一张。第一次显示等待页，两次稳定检测后再按空格。
        active, topics = {}, []
        deadline = time.monotonic() + 8
        def deliver(ms):
            i = len(topics) - 1
            x, y = (240, 188) if i % 2 == 0 else (328, 244)
            msg = message(ms + i * 1000, x, y)
            msg.header.frame_id = "left_rgb" if i < 2 else "right_rgb"
            active["callback"](msg)
        def subscribe(cls, topic, callback, qos):
            self.assertFalse(active)
            topics.append(topic)
            active.update(callback=callback, frames=0)
            deliver(70000)
            return topic
        def show(title, image):
            self.assertEqual(image.shape[:2], (634, 1152))
            active["frames"] += 1
            if active["frames"] == 2:
                deliver(70200)
        node = NS(create_subscription=subscribe, destroy_subscription=lambda topic: active.clear())
        fake = {"rclpy": NS(ok=lambda: time.monotonic() < deadline, spin_once=lambda *a, **k: time.sleep(.002)),
                "rclpy.qos": NS(qos_profile_sensor_data=None),
                "sensor_msgs.msg": NS(CompressedImage=object, JointState=object)}
        args = NS(stage="intrinsics", camera="wrists", preview=True, topic=None, root=self.root,
                  board=GP200, head_arm=None)
        with patch.dict(sys.modules, fake), patch.object(capture.select, "select", return_value=([], [], [])), \
                patch.multiple(cv, namedWindow=lambda *a: None, imshow=show,
                               waitKey=lambda delay: ord(" ") if active["frames"] == 3 else -1), \
                redirect_stdout(StringIO()) as log:
            capture.capture(node, args, BOARD)
        self.assertLess(time.monotonic(), deadline, log.getvalue()[-500:])
        self.assertFalse(active)
        self.assertEqual(topics, [LEFT, LEFT, RIGHT, RIGHT])
        self.check_samples()
