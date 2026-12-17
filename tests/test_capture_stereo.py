"""离线模拟双目消息、图像和按键，不启动 ROS 或打开 GUI。"""
from contextlib import redirect_stdout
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

import capture_stereo as stereo
from capture import HEAD_TOPICS, MS, decode


BOARD = dict(type="chessboard", inner_cols=6, inner_rows=5, square_mm=30.0)


def msg(ms, image=None):
    header = NS(stamp=NS(sec=ms // 1000, nanosec=ms % 1000 * MS), frame_id="head")
    return NS(header=header, data=image, format="jpeg")


class CorrespondenceTests(unittest.TestCase):
    def test_rotations_flips_and_both_disparity_signs(self):
        for rows in (5, 6):
            board = dict(BOARD, inner_rows=rows)
            grid = np.indices((rows, 6))[::-1].transpose(1, 2, 0) * 40.0 + [300, 200]
            left = grid.reshape(-1, 2)
            for dx in (-160, 160):
                right_grid = grid @ [[.97, -.015], [.045, 1.01]] + [dx, 8]
                transforms = [right_grid, right_grid[:, ::-1], right_grid[::-1], right_grid[::-1, ::-1]]
                if rows == 6:
                    transforms.extend([np.rot90(right_grid), right_grid.transpose(1, 0, 2)])
                for candidate in transforms:
                    aligned = stereo.align_pair(left, candidate.reshape(-1, 2), board)
                    self.assertTrue(aligned.flags.c_contiguous)
                    np.testing.assert_allclose(aligned, right_grid.reshape(-1, 2), atol=1e-4)
                    self.assertTrue(stereo.is_duplicate(aligned, candidate.reshape(-1, 2), board))
                    self.assertFalse(stereo.is_duplicate(left, aligned, board))

    def test_reject_ambiguous_vertical_degenerate_and_missing_corners(self):
        grid = np.indices((5, 6))[::-1].transpose(1, 2, 0).reshape(-1, 2) * 40.0
        scrambled = grid.copy()
        scrambled[[1, 2]] = grid[[2, 1]]
        for right in (grid + [5, 170], grid @ [[0, -1], [1, 0]] + [0, 180],
                      grid * [1, 0], grid[:-1], np.zeros_like(grid), grid * np.nan, scrambled):
            with self.assertRaises(ValueError):
                stereo.align_pair(grid, right, BOARD)

    def test_sharpness_measures_board_instead_of_background(self):
        image = np.random.default_rng(22).integers(0, 255, (500, 500), np.uint8)
        image[100:400, 100:400] = np.kron(np.indices((6, 6)).sum(0) % 2, np.ones((50, 50))) * 255
        uv = np.indices((5, 5)).reshape(2, -1).T * 50.0 + 150
        self.assertGreater(stereo.sharpness(image, uv), stereo.MIN_SHARPNESS)
        image[100:400, 100:400] = cv.GaussianBlur(image[100:400, 100:400], (0, 0), 5)
        self.assertLess(stereo.sharpness(image, uv), stereo.MIN_SHARPNESS)
        self.assertEqual(stereo.sharpness(image, []), 0)


class SyncTests(unittest.TestCase):
    def test_host_clock_offset_cannot_block_a_live_stereo_pair(self):
        for offset in (41170, -41170):
            sync = stereo.Synchronizer(5 * MS)
            for side in ("left", "right"):
                sync.push(side, msg(60000 + offset), 60000 * MS)
            self.assertEqual(sync.count, 1)
            self.assertEqual([stereo.stamp(m) for m in sync.latest], [(60000+offset)*MS]*2)
            sync.push("left", msg(60100 + offset), 60100 * MS)
            sync.push("right", msg(60106 + offset), 60100 * MS)
            self.assertEqual(sync.count, 1)
            stereo.check_fresh(sync.latest, sync.now(60200 * MS))
            with self.assertRaises(ValueError):
                stereo.check_fresh(sync.latest, sync.now(61100 * MS))

    def test_timestamps_not_arrival_order(self):
        sync = stereo.Synchronizer(5 * MS)
        sync.push("left", msg(1000), 1090 * MS)
        sync.push("left", msg(1033), 1091 * MS)
        sync.push("right", msg(1005), 1092 * MS)
        self.assertEqual([stereo.stamp(m) for m in sync.latest], [1000 * MS, 1005 * MS])
        sync.push("right", msg(1027), 1093 * MS)  # 差 6 ms，不能更新
        self.assertEqual(sync.count, 1)
        sync.push("right", msg(1031), 1094 * MS)
        self.assertEqual([stereo.stamp(m) for m in sync.latest], [1033 * MS, 1031 * MS])
        for side in ("left", "right"):
            for ms in (1031, 1033, 0, 2000, 4000):
                sync.push(side, msg(ms), 3000 * MS)
        self.assertEqual(sync.count, 2)
        self.assertEqual(sync.invalid_time, 10)
        with self.assertRaises(ValueError):
            stereo.check_fresh(sync.latest, 3000 * MS)

    def test_no_reuse_or_repeated_stamps(self):
        sync = stereo.Synchronizer(5 * MS)
        for side in ("right", "left", "right", "left"):
            sync.push(side, msg(1000), 1090 * MS)
        self.assertEqual(sync.count, 1)
        sync.push("left", msg(1001), 1090 * MS)
        self.assertEqual(sync.count, 1)


class CaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images = {}
        for side, x in (("left", 560), ("right", 440)):
            image = np.full((1080, 1920, 3), 255, np.uint8)
            tiles = np.kron(np.indices((6, 7)).sum(0) % 2, np.ones((60, 60))) * 255
            image[300:660, x:x+420] = tiles[:, :, None]
            image[:50, :50] = [30, 60, 90]
            cls.images[side] = cv.imencode(".jpg", image)[1]

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def pair(self, ms=1000):
        return msg(ms, self.images["left"]), msg(ms + 2, self.images["right"])

    def test_default_gp600_with_real_detector(self):
        board = stereo.target.load_board(stereo.DEFAULT_BOARD)
        frames = []
        for x in (400, 515):
            image = np.full((1080, 1920), 255, np.uint8)
            image[320:680, x:x+480] = np.kron(np.indices((9, 12)).sum(0) % 2, np.ones((40, 40))) * 255
            frames.append(msg(1000, cv.imencode(".jpg", image)[1]))
        pair = stereo.analyze(frames, board)
        self.assertFalse(pair.reason)
        self.assertEqual(pair.left.points.shape, (88, 2))
        np.testing.assert_allclose(pair.right.points - pair.left.points,
                                   np.tile([115., 0.], (88, 1)), atol=.25)

    def test_lossless_atomic_save_and_leakage(self):
        left, right = self.pair()
        pair = stereo.analyze((left, right), BOARD)
        self.assertFalse(pair.reason)
        self.assertTrue(stereo.motion_reason(pair, None, BOARD))
        prev = stereo.analyze(self.pair(550), BOARD)
        self.assertFalse(stereo.motion_reason(pair, prev, BOARD))
        prev.left.points += 10
        self.assertTrue(stereo.motion_reason(pair, prev, BOARD))
        with patch.object(cv, "imwrite", side_effect=[True, False]), self.assertRaises(OSError):
            stereo.save_pair(pair, self.root, "train", BOARD)
        self.assertFalse(list((self.root / "stereo/train").iterdir()))
        self.assertEqual(stereo._saved_count(self.root, "train", BOARD, 5 * MS), 0)
        path = stereo.save_pair(pair, self.root, "train", BOARD)
        self.assertEqual(path, self.root / "stereo/train/1000000000")
        meta = json.loads((path / "pair.json").read_text())
        self.assertEqual(meta["board"], BOARD)
        self.assertEqual(meta["split"], "train")
        self.assertEqual(meta["skew_ns"], 2 * MS)
        for side, source in zip(("left", "right"), (left, right)):
            self.assertEqual(meta[side]["topic"], HEAD_TOPICS[side])
            self.assertEqual(meta[side]["frame_id"], "head")
            self.assertEqual(meta[side]["stamp_ns"], stereo.stamp(source))
            self.assertEqual([meta[side]["width"], meta[side]["height"]], [1920, 1080])
            np.testing.assert_array_equal(cv.imread(str(path / f"{side}.png")), decode(source))
        with self.assertRaises(ValueError):
            stereo.save_pair(pair, self.root, "train", BOARD)
        later = stereo.analyze(self.pair(3000), BOARD)
        with self.assertRaisesRegex(ValueError, "重复"):
            stereo.save_pair(later, self.root, "valid", BOARD)
        self.assertFalse(list(self.root.glob("stereo/valid/*/pair.json")))
        self.assertEqual(stereo._saved_count(self.root, "train", BOARD, 5 * MS), 1)
        self.assertEqual(stereo._saved_count(self.root, "valid", BOARD, 5 * MS), 0)
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(stereo._saved_count(self.root, "train", BOARD, MS), 0)
            (path / "right.png").write_bytes(b"invalid")
            self.assertEqual(stereo._saved_count(self.root, "train", BOARD, 5 * MS), 0)
        self.assertIn("未计入有效对数", output.getvalue())

    def test_invalid_inputs_never_saved(self):
        bad = msg(1000, cv.imencode(".png", np.zeros((480, 640), np.uint8))[1])
        with self.assertRaises(ValueError):
            stereo.analyze((bad, self.pair()[1]), BOARD)
        with patch.object(stereo.target, "detect", return_value=(None, np.empty((0, 2)))):
            pair = stereo.analyze(self.pair(), BOARD)
        with self.assertRaises(ValueError):
            stereo.save_pair(pair, self.root, "train", BOARD)
        self.assertFalse(list(self.root.iterdir()))

    def simulate(self, check=False, terminal=False, stale=False, split="train", wait_for_save=False):
        callbacks = {}
        now = 1010

        def subscribe(cls, topic, callback, qos):
            callbacks[topic] = callback

        def deliver(start):
            nonlocal now
            now = start + 10
            for side, sample in zip(("left", "right"), self.pair(start)):
                callbacks[HEAD_TOPICS[side]](sample)

        def spin(*args, **kwargs):
            if not hasattr(spin, "seen"):
                deliver(1000)
                spin.seen = True
            time.sleep(.001)

        node = NS(create_subscription=subscribe,
                  get_clock=lambda: NS(now=lambda: NS(nanoseconds=now * MS)))
        until = time.monotonic() + 9
        modules = {"rclpy": NS(ok=lambda: time.monotonic() < until, spin_once=spin),
                   "rclpy.qos": NS(qos_profile_sensor_data=object()),
                   "sensor_msgs.msg": NS(CompressedImage=object)}
        args = NS(root=self.root, split=split, max_skew_ms=5., no_preview=terminal, check=check)
        imshow = Mock()
        self.preview = Mock(wraps=stereo._preview)
        report = Mock(wraps=stereo._report)
        stdin = StringIO("\nq\n")

        def next_key():
            # 等两帧真正完成检测，启动时的等待提示不算图像。
            count = report.call_count
            if count == 1 and now == 1010:
                deliver(1450)
            if count >= 2:
                if now == 1460:
                    deliver(4500 if stale else 1500)
                    return ord(" ")
                if wait_for_save and self.preview.call_args.args[-1] == 0:
                    return -1
                return ord("q")
            return -1

        def select(*args):
            return ([stdin] if terminal and next_key() != -1 else [], [], [])

        with patch.dict(sys.modules, modules), patch.object(stereo.select, "select", side_effect=select), \
                patch.object(time, "monotonic_ns", side_effect=lambda: now * MS), \
                patch.object(stereo, "_report", report), patch.object(sys, "stdin", stdin), \
                patch.object(stereo, "_preview", self.preview), \
                patch.multiple(cv, imshow=imshow, namedWindow=Mock(), waitKey=lambda ms: next_key()), \
                redirect_stdout(StringIO()) as output:
            stereo.capture(node, args, BOARD)
        self.assertLess(time.monotonic(), until, output.getvalue())
        self.assertEqual(set(callbacks), set(HEAD_TOPICS.values()))
        self.assertEqual(imshow.called, not check and not terminal)
        return output.getvalue()

    def test_check_reports_without_writes(self):
        output = self.simulate(check=True)
        self.assertIn("2.00 ms", output)
        self.assertIn("1920", output)
        self.assertIn("清晰", output)
        self.assertIn("角点顺序", output)
        self.assertIn("只读检查，不保存图像", output)
        self.assertIn("同步与单对棋盘检查通过", output)
        self.assertFalse(list(self.root.iterdir()))

    def test_key_saves_shown_pair(self):
        output = self.simulate()
        paths = list(self.root.glob("stereo/train/*/pair.json"))
        self.assertEqual([p.parent.name for p in paths], ["1450000000"], output)

    def test_enter_saves_analyzed_pair_without_preview(self):
        output = self.simulate(terminal=True)
        paths = list(self.root.glob("stereo/train/*/pair.json"))
        self.assertEqual([p.parent.name for p in paths], ["1450000000"], output)
        guide = json.loads(paths[0].read_text())["pose_guide"]
        self.assertEqual((guide["split"], guide["number"], guide["index"], guide["count"]),
                         ("train", 1, 1, 5))
        self.assertIn(stereo.pose_guide.format_prompt("train", 1), output)

    def test_waiting_for_stream_still_renders_instructions(self):
        panel = stereo._preview(None, "等待同步图像", "train", 17)
        self.assertEqual(panel.shape[1], 1440)
        self.assertGreater(panel[405:].std(), 10)
        updated = stereo._preview(None, "等待同步图像", "train", 18)
        self.assertGreater(np.count_nonzero(panel[405:] != updated[405:]), 100)

    def test_live_split_count_updates_after_commit_and_survives_restart(self):
        output = self.simulate(split="valid", wait_for_save=True)
        self.assertIn("valid 累计 1 对", output)
        self.assertEqual(self.preview.call_args_list[0].args[-2:], ("valid", 0))
        self.assertEqual(self.preview.call_args.args[-2:], ("valid", 1))
        again = self.simulate(split="valid")
        self.assertIn("valid 已保存 1 对", again)
        self.assertIn("未保存", again)
        self.assertNotIn("累计 2 对", again)
        self.assertIn(stereo.pose_guide.format_prompt("valid", 1), again)
        self.assertNotIn(stereo.pose_guide.format_prompt("valid", 2), again)
        self.assertEqual(self.preview.call_args_list[0].args[-2:], ("valid", 1))

    def test_new_messages_cannot_make_stale_displayed_pair_valid(self):
        output = self.simulate(stale=True)
        self.assertIn("过期", output)
        self.assertIn("过期", self.preview.call_args.args[1])
        self.assertFalse(list(self.root.iterdir()))
