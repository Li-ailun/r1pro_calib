"""模拟无桌面采集后的补标、尺寸比对与验收隔离，不启动 ROS 和 GUI。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

import label
import solve
import vision


class SampleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "extrinsics/head"
        self.folder.mkdir(parents=True)
        self.path = self.folder / "1.png"
        self.board = dict(type="chessboard", inner_cols=8, inner_rows=6, square_mm=25.)
        raw = np.kron(np.indices((7, 9)).sum(axis=0) % 2, np.ones((40, 40), np.uint8)) * 255
        self.image = np.pad(raw, 40, constant_values=255)
        cv.imwrite(str(self.path), self.image)
        meta = dict(topic="rgb", frame_id="head", stamp_ns=1000, board=self.board)
        self.path.with_suffix(".json").write_text(json.dumps(meta))
        self.info = dict(source=dict(size=[440, 360], topic="rgb", frame_id="head"))

    def test_offline_label_and_validation_overlap(self):
        with self.assertRaisesRegex(ValueError, "缺少棋盘原点"):
            vision.load_views(self.folder, self.board, self.info)
        mouse = Mock()

        def click(delay):
            # 预览放大为原图的 1.5 倍，模拟选取网格的右上角。
            mouse.call_args.args[1](cv.EVENT_LBUTTONDOWN, 539, 119, 0, None)
            return -1

        with patch.multiple(cv, imshow=Mock(), setMouseCallback=mouse, waitKey=click,
                            getWindowProperty=Mock(return_value=1)):
            self.assertTrue(label.label(self.path, self.board, redo=False))
        views, _ = vision.load_views(self.folder, self.board, self.info)
        np.testing.assert_allclose(views[0].uv[0], [359.5, 79.5], atol=.3)
        np.testing.assert_allclose(views[0].xyz[1], [.025, 0., 0.])
        np.testing.assert_array_equal(cv.imread(str(self.path), 0), self.image)
        with self.assertRaisesRegex(ValueError, "验收混入"):
            solve.batch(self.root, {"head": self.info}, self.board, {"head": [1000]}, True)

    def test_mixed_board_and_topic(self):
        with self.assertRaisesRegex(ValueError, "标定板"):
            vision.load_views(self.folder, dict(self.board, square_mm=20.))
        self.info["source"]["topic"] = "other"
        with self.assertRaisesRegex(ValueError, "话题"):
            vision.load_views(self.folder, self.board, self.info)
