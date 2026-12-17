"""多轮数据隔离与样本完整性。只替换角点检测，保留 PNG 和 JSON 读写。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

import capture
import target
from tests.test_workflow import observations, Robot
import vision
import workflow
import wrist_samples


class WristSampleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.intr, _, self.views = observations("left")
        self.board = target.load_board(workflow.GP200)
        source = dict(topic=capture.IMAGES["left"], size=[640, 480], frame_id="left")
        self.intr.update(camera="left", board=self.board, square_mm=15., source=source,
                         sample_stamps_ns=[1], validation_stamps_ns=[2])
        detect = patch.object(vision, "detect", self.detect)
        detect.start()
        self.addCleanup(detect.stop)
        self.paths = self.make_round(self.root, 0)

    def detect(self, image, board):
        code = int(image[0, 0, 0])
        if code == 255:
            return np.empty((0, 3)), np.empty((0, 2))
        v = self.views[code % 20]
        return v.xyz, v.uv

    def make_round(self, root, index):
        paths = []
        for i, v in enumerate(self.views[:19]):
            split = "train" if i < 16 else "valid"
            folder = workflow.sample_dir(root, "handeye", "left", split)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{i}.png"
            stamp = v.meta["stamp_ns"] + index * 100_000_000_000
            meta = dict(v.meta, stage="handeye", camera="left", split=split, board=self.board,
                        topic=capture.IMAGES["left"], frame_id="left", origin_uv=v.uv[0].tolist(),
                        stamp_ns=stamp, joint_stamp_ns=stamp,
                        torso=dict(v.meta["torso"], q=[index*.1, 0., 0., 0.], joint_stamp_ns=stamp))
            path.with_suffix(".json").write_text(json.dumps(meta))
            cv.imwrite(str(path), np.full((480, 640), i + 20*index, np.uint8))
            paths.append(path)
        return paths

    def load(self, *extra):
        return wrist_samples.load(Robot(), "left", [self.root, *extra], self.intr)

    def test_sessions_preserve_distinct_torso_and_chronological_order(self):
        second = self.root / "other"
        self.make_round(second, 1)
        first, last = self.load(second)
        self.assertEqual([first.root, last.root], [self.root, second])
        self.assertEqual(first.board, self.board)
        self.assertEqual([v.name for v in first.train + first.valid], [p.name for p in self.paths])
        self.assertEqual((len(last.train), len(last.valid)), (16, 3))
        self.assertEqual(last.valid[0].meta["torso"]["q"][0], .1)

    def test_reencoded_copy_with_new_stamp_is_rejected_across_rounds(self):
        second = self.root / "other"
        paths = self.make_round(second, 1)
        cv.imwrite(str(paths[-1]), cv.imread(str(self.paths[-1])), [cv.IMWRITE_PNG_COMPRESSION, 9])
        with self.assertRaisesRegex(ValueError, "重复图像"):
            self.load(second)

    def test_reject_stamp_reuse_including_intrinsic_validation(self):
        with self.assertRaisesRegex(ValueError, "先前使用"):
            self.load(self.root)
        self.intr["validation_stamps_ns"] = [self.views[18].meta["stamp_ns"]]
        with self.assertRaisesRegex(ValueError, "先前使用"):
            self.load()

    def test_missing_pair_and_missed_detections_are_fatal_in_both_splits(self):
        for path in (self.paths[0], self.paths[-1]):
            record = path.with_suffix(".json")
            original = record.read_bytes()
            record.unlink()
            with self.assertRaisesRegex(ValueError, "未配对"):
                self.load()
            record.write_bytes(original)
            pixels = path.read_bytes()
            cv.imwrite(str(path), np.full((480, 640), 255, np.uint8))
            with self.assertRaisesRegex(ValueError, path.name):
                self.load()
            path.write_bytes(pixels)
            record.unlink()
            path.unlink()
            with self.assertRaisesRegex(ValueError, "至少需要"):
                self.load()
            record.write_bytes(original)
            path.write_bytes(pixels)

    def test_invalid_meta_and_camera(self):
        path = self.paths[-1].with_suffix(".json")
        meta = json.loads(path.read_text())
        cases = [(dict(camera="right"), "相机"), (dict(split="train"), "分组"),
                 (dict(board=dict(self.board, square_mm=45.)), "标定板"),
                 (dict(frame_id="wrong"), "frame_id"), (dict(joint_topic=capture.ARMS["right"]), "侧别"),
                 (dict(torso=dict(meta["torso"], q=[.01]*4)), "躯干姿态"),
                 (dict(origin_uv=self.views[18].uv[10].tolist()), "原点方向")]
        for changes, message in cases:
            path.write_text(json.dumps(dict(meta, **changes)))
            with self.subTest(change=changes), self.assertRaisesRegex(ValueError, message):
                self.load()
        self.intr["camera"] = "right"
        with self.assertRaisesRegex(ValueError, "同侧"):
            self.load()
