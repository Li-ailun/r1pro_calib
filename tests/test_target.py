"""用合成黑白棋盘和仓库中的模拟 ChArUco 样本检查角点顺序及尺度。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import cv2 as cv
import numpy as np

import target


ROOT = Path(target.__file__).parent
BOARD = dict(type="chessboard", inner_cols=9, inner_rows=6, square_mm=25.5)


def synthetic(cols, rows, pitch=32):
    tiles = np.indices((rows + 1, cols + 1)).sum(axis=0) % 2
    image = np.kron(tiles, np.ones((pitch, pitch))).astype(np.uint8) * 255
    return np.pad(image, pitch, constant_values=255)


class TargetTest(unittest.TestCase):
    def test_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "board.json"
            path.write_text(json.dumps(dict(BOARD, square_mm=None)))
            with self.assertRaisesRegex(ValueError, "square_mm"):
                target.load_board(path)
            path.write_text(json.dumps(BOARD))
            self.assertEqual(target.load_board(path), BOARD)
        for bad in (dict(inner_cols=2), dict(inner_rows=3.5), dict(inner_rows=True),
                    dict(square_mm=True), dict(square_mm=0), dict(square_mm=float("nan")),
                    dict(square_mm=float("inf")), dict(type="unknown"), dict(extra=10)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                target.validate_board(dict(BOARD, **bad))

    def test_detect_without_aruco(self):
        image = cv.cvtColor(synthetic(9, 6), cv.COLOR_GRAY2BGR)
        with patch.object(cv, "aruco", None, create=True):
            xyz, uv = target.detect(image, target.validate_board(BOARD))
        self.assertEqual(target.min_corners(BOARD), 54)
        self.assertEqual(xyz.dtype, np.float32)
        self.assertEqual(uv.dtype, np.float32)
        xy = np.array([(x, y) for y in range(6) for x in range(9)])
        np.testing.assert_allclose(xyz[:, :2], xy * .0255)
        np.testing.assert_array_equal(xyz[:, 2], 0)
        np.testing.assert_allclose(uv, (xy + 2) * 32 - .5, atol=.4)

    def test_classic_fallback_and_empty(self):
        image = synthetic(9, 6)
        with patch.object(cv, "findChessboardCornersSB", None, create=True):
            _, uv = target.detect(image, BOARD)
        np.testing.assert_allclose(uv[[0, -1]], [[63.5, 63.5], [319.5, 223.5]], atol=.4)
        xyz, uv = target.detect(np.zeros_like(image), BOARD)
        self.assertEqual((xyz.shape, uv.shape), ((0, 3), (0, 2)))

    def test_larger_grid_rejected(self):
        board = dict(BOARD, inner_cols=4, inner_rows=4)
        with patch.object(cv, "findChessboardCornersSB", create=True,
                          return_value=(True, np.zeros((54, 1, 2), np.float32))):
            _, uv = target.detect(synthetic(9, 6), board)
        self.assertEqual(uv.shape, (0, 2))

    def test_rotated_rectangular_grid_keeps_columns(self):
        image = np.rot90(synthetic(9, 6))
        _, uv = target.detect(image, BOARD)
        origin = [63.5, image.shape[0] - 64.5]
        ordered = target.orient_corners(uv, BOARD, origin)
        np.testing.assert_allclose(ordered[0], origin, atol=.4)
        np.testing.assert_allclose(ordered[[1, 9]] - ordered[0], [[0, -32], [32, 0]], atol=.5)

    def test_click_all_four_origins(self):
        for rows in (6, 9):
            board = dict(BOARD, inner_rows=rows)
            _, uv = target.detect(synthetic(9, rows), board)
            grid = uv.reshape(rows, 9, 2)
            choices = target.origin_choices(uv, board)
            for i, point in enumerate(choices):
                ordered = target.orient_corners(uv, board, point + [.5, -.5])
                if rows == 9:
                    expected = np.rot90(grid, i)
                else:
                    expected = (grid, grid[:, ::-1], grid[::-1, ::-1], grid[::-1])[i]
                np.testing.assert_array_equal(ordered, expected.reshape(-1, 2))
            for bad in (grid[1, 1], [0, 0], [np.nan, 1], None):
                with self.assertRaises(ValueError):
                    target.orient_corners(uv, board, bad)

    @unittest.skipUnless(hasattr(cv, "aruco"), "ChArUco 示例需要 cv.aruco")
    def test_demo(self):
        board = target.load_board(ROOT / "demo_board.json")
        with ZipFile(ROOT / "demo.zip") as archive:
            data = archive.read("data/extrinsics/left/00.png")
        xyz, uv = target.detect(cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_GRAYSCALE), board)
        self.assertEqual(target.min_corners(board), 12)
        self.assertEqual(uv.shape, (48, 2))
        np.testing.assert_allclose(xyz[[0, -1]], [[.027, .027, 0], [.216, .162, 0]], atol=1e-6)
