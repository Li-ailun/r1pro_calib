"""不需要 ROS、摄像头或窗口，验证综合验收预览与实际点击的一致性。"""
import unittest
from unittest.mock import patch

import numpy as np

import common_preview as panel
import pose_guide
from capture import Frame, IMAGES
from target import load_board, orient_corners, origin_choices
from workflow import GP200


class CommonPreviewTests(unittest.TestCase):
    def setUp(self):
        self.board = load_board(GP200)
        self.state = dict(site="center", camera="left", counts=dict(head=3, head_right=3, left=1),
                          frame=None, board=self.board, sharpness=481., torso_ms=.2, arm_ms=1.3,
                          reason="", instruction="左侧斜看板心", tip="固定底盘、躯干和棋盘。",
                          confirm=False, topic=IMAGES["left"])

    @staticmethod
    def frame(w=640, h=480):
        uv = np.mgrid[:11, :8].T.reshape(-1, 2).astype(np.float32)
        uv = uv * 20 + [w/2-100, h/2-70]
        return Frame(None, np.full((h, w, 3), (135, 47, 54), np.uint8), None, uv)

    def test_original_pixel_clicks_match_all_four_markers_and_only_picture(self):
        self.assertIsNone(panel.point(None, 480, 330))
        for w, h, x0, scale in [(1920, 1080, 0, .5), (640, 480, 120, 1.125)]:
            frame = self.frame(w, h)
            original = frame.image.copy()
            view = panel.render({**self.state, "frame": frame, "camera": "head" if w == 1920 else "left"})
            self.assertEqual(view.shape, (760, 1280, 3))
            self.assertEqual(view.dtype, np.uint8)
            np.testing.assert_array_equal(view[65, x0+5], original[0, 0])
            np.testing.assert_array_equal(frame.image, original)
            for x, y in [(x0-1, 360), (960-x0, 360), (480, 59), (480, 600)]:
                self.assertIsNone(panel.point(frame, x, y))
            for x, y in [(x0, 60), (959-x0, 599)]:
                u, v = panel.point(frame, x, y)
                self.assertTrue(0 <= u <= w-1 and 0 <= v <= h-1)
            for corner in origin_choices(frame.points, self.board):
                x, y = np.rint([x0, 60] + corner * scale).astype(int)
                blue, green, red = view[y-12:y+13, x-12:x+13].transpose(2, 0, 1)
                self.assertGreater(((green > 220) & (red > 225) & (blue < 90)).sum(), 14)
                click = panel.point(frame, x, y)
                np.testing.assert_allclose(click, corner, atol=1.1)
                np.testing.assert_array_equal(orient_corners(frame.points, self.board, click)[0], corner)
            greens = view[60:600, :960, 1] > 185
            for pixel in frame.points:
                x, y = np.rint([x0, 0] + pixel * scale).astype(int)
                self.assertTrue(greens[y-1:y+2, x-1:x+2].any())

    def test_progress_counts_previous_sites_and_this_site(self):
        counts = dict(head=3, head_right=3, left=5, right=4)
        for index, site in enumerate(("left", "center", "right")):
            self.assertEqual(panel.progress(site, {}), (16*index, 48))
            self.assertEqual(panel.progress(site, counts), (16*index+15, 48))
        self.assertEqual(panel.progress("right", {**counts, "right": 5}), (48, 48))

    def test_no_stream_shows_topic_and_waits_even_if_no_reason(self):
        for font in (pose_guide.FONT_PATH, "/missing-font.ttc"):
            with patch.object(pose_guide, "FONT_PATH", font):
                waiting = panel.render(self.state)
                self.assertGreater(np.ptp(waiting[60:600, :960]), 100)
                changed = panel.render({**self.state, "topic": IMAGES["right"]})
                self.assertFalse(np.array_equal(waiting[60:600, :960], changed[60:600, :960]))
                explicit = panel.render({**self.state, "reason": "等待图像"})
                np.testing.assert_array_equal(waiting[600:650, 840:], explicit[600:650, 840:])

    def test_metrics_diagnostics_and_confirmation_do_not_cover_picture_or_controls(self):
        self.state["frame"] = self.frame()
        ready = panel.render(self.state)
        for key in ("sharpness", "arm_ms", "torso_ms"):
            missing = panel.render({**self.state, key: None})
            self.assertFalse(np.array_equal(ready[60:600, 960:], missing[60:600, 960:]))
        for change in (dict(confirm=True), dict(reason="等待关节反馈" * 40),
                       dict(instruction="向左移动" * 40, tip="保持不动" * 40)):
            changed = panel.render({**self.state, **change})
            np.testing.assert_array_equal(ready[60:600, :960], changed[60:600, :960])
            self.assertFalse(np.array_equal(ready[600:], changed[600:]))
            np.testing.assert_array_equal(ready[720:, 1140:], changed[720:, 1140:])

    def test_missing_board_never_advertises_ready_or_origin_choices(self):
        frame = self.frame()
        frame.points = np.empty((0, 2))
        self.state["frame"] = frame
        view = panel.render(self.state)
        waiting = panel.render({**self.state, "reason": "请让棋盘完整入镜"})
        np.testing.assert_array_equal(view[600:650, 840:], waiting[600:650, 840:])
        np.testing.assert_array_equal(view[60:600, 120:840, 1], 47)

    def test_rejected_detection_leaves_camera_visible(self):
        frame = self.frame()
        frame.points[5, 1] = np.nan
        view = panel.render({**self.state, "frame": frame, "reason": "角点无效"})
        np.testing.assert_array_equal(view[60:600, 120:840, 1], 47)

    def test_snap_only_inside_drawn_rings_including_on_small_head_board(self):
        self.assertIsNone(panel.origin_point(None, self.board, 480, 330))
        for w, h, x0, scale, radius in [(1920, 1080, 0, .5, 6), (640, 480, 120, 1.125, 8)]:
            frame = self.frame(w, h)
            frame.points += .72
            def snap(x, y):
                return panel.origin_point(frame, self.board, x, y)
            self.assertIsNone(snap(480, 330))
            self.assertIsNone(snap(480, 660))
            for corner in origin_choices(frame.points, self.board):
                x, y = [x0, 60] + np.rint((corner+.5)*scale-.5).astype(int)
                # 头部 10 像素一格，直接按半格作点击阈值会误拒绝合法点击。
                if w == 1920:
                    with self.assertRaises(ValueError):
                        orient_corners(frame.points, self.board, panel.point(frame, x+radius, y))
                self.assertEqual(snap(x+radius, y), corner.tolist())
                self.assertEqual(snap(x, y-radius), corner.tolist())
                self.assertIsNone(snap(x+radius+1, y))
                self.assertIsNone(snap(x+radius, y+radius))
            frame.points = frame.points[:-1]
            self.assertIsNone(snap(x, y))
