"""使用模拟 ROS 和鼠标覆盖头部手眼采集、自动分组及断点续拍。"""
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
# 先加载 C++ 扩展及其 rpy 子模块。模拟 ROS 的 patch.dict 会还原 sys.modules，
# Pinocchio 的扩展无法在同一进程二次初始化。
import pinocchio

import capture
import target
from workflow import GP600

BOARD = target.load_board(GP600)
TOPIC = "/hdas/camera_head/left_raw/image_raw_color/compressed"
TORSO = "/hdas/feedback_torso"
GRID = np.mgrid[:11, :8].T.reshape(-1, 2)
XYZ = np.column_stack([GRID * .045, np.zeros(88)]).astype(np.float32)
PATTERN = np.kron(np.indices((9, 12)).sum(axis=0) % 2, np.ones((40, 40))) * 220 + 20


def sample(i):
    x, y = 440 + (i % 5)*120, 100 + (i // 5)*130
    image = np.full((1080, 1920), 244, np.uint8)
    image[y:y+360, x:x+480] = PATTERN
    uv = (GRID*40 + [x+39.5, y+39.5]).astype(np.float32)
    q = [.47, -1.12, float(-1.24 + np.deg2rad(6*(i//5-2))), float(np.deg2rad(6*(i%5-2)))]
    return image, uv, q


def header(ms):
    return NS(stamp=NS(sec=ms//1000, nanosec=(ms%1000)*1_000_000), frame_id="")


class GuidedHeadCaptureTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.train = self.root / "handeye/train/head"
        self.valid = self.root / "handeye/valid/head"
        self.train.mkdir(parents=True)
        # 已有 19 组，避免重复执行大量 1080p 棋盘搜索。
        for i in range(19):
            image, uv, q = sample(i)
            ts = (100+i)*10**9
            path = self.train / f"{ts}.png"
            self.assertTrue(cv.imwrite(str(path), image))
            meta = dict(camera="head", stage="handeye", split="train", board=BOARD, topic=TOPIC,
                        frame_id="", stamp_ns=ts, width=1920, height=1080, corners=88,
                        origin_uv=uv[0].tolist(), uv=uv.tolist(), sharpness=1500.,
                        torso=dict(q=q, joint_stamp_ns=ts, joint_topic=TORSO, joint_names_raw=["torso"]),
                        pose_guide=dict(split="train", number=i+1, total=20))
            path.with_suffix(".json").write_text(json.dumps(meta))

    def simulate(self, start, stop):
        callbacks = {}
        output = StringIO()
        state = NS(i=start, shown=0, next_frame=0., last_joint=0, mouse=None)
        deadline = time.monotonic() + 10

        def subscribe(cls, topic, callback, qos):
            callbacks[topic] = callback
            return topic

        def spin_once(node, timeout_sec):
            now = time.monotonic()
            self.assertLess(now, deadline, output.getvalue()[-800:])
            if now < state.next_frame or state.i >= stop:
                time.sleep(.002)
                return
            state.next_frame = now + .18
            # 每个姿态含连续静止帧，角度随相邻姿态改变。每次切换预留 0.4 秒。
            ms = 200_000 + int(now*1000) + state.i*400
            image, uv, q = sample(state.i)
            for t in range(ms-300, ms+101, 10):
                if t > state.last_joint:
                    callbacks[TORSO](NS(header=header(t), name=["torso"], position=q))
                    state.last_joint = t
            callbacks[TOPIC](NS(header=header(ms), format="jpeg", data=cv.imencode(".jpg", image)[1], uv=uv))

        def show(title, image):
            # 仅计新姿态的预览。保存后可能重绘上一张，不能当作下一姿态的静止帧。
            x, y = 230 + 60*(state.i%5), 60 + 65*(state.i//5)
            if np.all(image[120, 50] > 230) and np.all(image[y, x] < 30):
                state.shown += 1

        def key(delay):
            if state.i == stop:
                self.assertLess(stop, 25, "验证满 5 张后应自动退出")
                return ord("q")
            if state.shown >= 2:
                x, y = 240 + 60*(state.i%5), 70 + 65*(state.i//5)
                state.mouse(cv.EVENT_LBUTTONDOWN, x, y, 0, None)
                state.i += 1
                state.shown = 0
            return -1

        def prepare(msg, side, board):
            return capture.Frame(msg, capture.decode(msg), XYZ, msg.uv)

        node = NS(create_subscription=subscribe, destroy_subscription=callbacks.pop)
        modules = {"rclpy": NS(ok=lambda: True, spin_once=spin_once),
                   "rclpy.qos": NS(qos_profile_sensor_data=None),
                   "sensor_msgs.msg": NS(CompressedImage=object, JointState=object)}
        args = NS(stage="handeye", camera="head", guided=True, preview=True, split="train",
                  hdas_order=True, topic=None, root=self.root, head_arm=None, board=GP600)
        with patch.dict(sys.modules, modules), patch.object(capture, "prepare_frame", prepare), \
                patch.object(capture.select, "select", return_value=([], [], [])), \
                patch.multiple(cv, namedWindow=lambda *a: None, imshow=show, waitKey=key,
                               setMouseCallback=lambda title, cb: setattr(state, "mouse", cb)), \
                redirect_stdout(output):
            capture.capture(node, args, BOARD)
        return output.getvalue()

    def test_click_twentieth_then_pause_and_resume_validation(self):
        log = self.simulate(19, 21)
        self.assertEqual(len(list(self.train.glob("*.png"))), 20, log)
        self.assertEqual(len(list(self.valid.glob("*.png"))), 1, log)
        saved = next(self.valid.glob("*.json"))
        original = saved.read_bytes()
        log = self.simulate(21, 25)
        self.assertEqual(saved.read_bytes(), original)
        for split, folder, count in (("train", self.train, 20), ("valid", self.valid, 5)):
            records = sorted(folder.glob("*.json"), key=lambda p: int(p.stem))
            self.assertEqual(len(records), count, log)
            for number, path in enumerate(records, 1):
                i = number-1 if split == "train" else 19+number
                if i < 19:
                    continue
                meta = json.loads(path.read_text())
                self.assertEqual((meta["split"], meta["pose_guide"]["number"]), (split, number))
                self.assertEqual(meta["origin_uv"], [480 + 120*(i%5), 140 + 130*(i//5)])
                self.assertEqual(meta["torso"]["q"], sample(i)[2])
                self.assertLessEqual(abs(meta["stamp_ns"] - meta["torso"]["joint_stamp_ns"]), 20_000_000)
                self.assertEqual(cv.imread(str(path.with_suffix(".png"))).shape, (1080, 1920, 3))
