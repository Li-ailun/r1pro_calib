"""检查头部外参窗口；不连接 ROS，也不需要显示器。"""
import unittest
from unittest.mock import patch

import numpy as np

import pose_guide
from head_preview import render


class HeadPreviewTests(unittest.TestCase):
    def setUp(self):
        self.render = render
        self.step = dict(split="train", number=9, total=20, group=2, groups=4,
                         title="左右偏航", index=4, count=5, instruction="回到初始俯仰，向右转动躯干",
                         note="固定底盘和 GP600。每次调整后停稳 1–2 秒。")
        self.stats = dict(train=8, valid=0, corners=88, sharpness=187.3, dt_ms=1.26,
                          pitch_deg=-3.2, yaw_deg=-11.5, height_mm=7.3, spread_deg=3.12)
        self.image = np.zeros((540, 960, 3), np.uint8)
        self.image[::21, ::27] = (0, 255, 255)

    def test_click_targets_keep_pixel_positions_and_do_not_modify_source(self):
        original = self.image.copy()
        for reason in ("", "曝光附近关节仍在运动，停稳后再采集"):
            view = self.render(self.image, self.step, self.stats, reason)
            self.assertEqual(view.shape, (720, 1280, 3))
            self.assertEqual(view.dtype, np.uint8)
            np.testing.assert_array_equal(view[:540, :960], original)
            np.testing.assert_array_equal(self.image, original)

    def test_waiting_for_camera_still_displays_instructions(self):
        stats = dict.fromkeys(self.stats)
        stats.update(train=0, valid=0, corners=0)
        view = self.render(None, self.step, stats, "等待头部左目图像")
        self.assertGreater(np.ptp(view[:540, :960]), 80)
        self.assertGreater(np.ptp(view[540:]), 80)

    def test_live_feedback_and_progress_survive_missing_font(self):
        for path in (pose_guide.FONT_PATH, "/missing-font.ttc"):
            with patch.object(pose_guide, "FONT_PATH", path):
                base = self.render(self.image, self.step, self.stats, "")
                for key in self.stats:
                    with self.subTest(path=path, metric=key):
                        changed = dict(self.stats)
                        changed[key] = 1 if key in ("train", "valid", "corners") else None
                        view = self.render(self.image, self.step, changed, "")
                        self.assertFalse(np.array_equal(base[:540, 960:], view[:540, 960:]))
                wait = self.render(self.image, self.step, self.stats, "请保持静止")
                self.assertFalse(np.array_equal(base[540:], wait[540:]))
                valid = dict(self.step, split="valid", number=1, total=5, index=1, title="独立验证")
                self.assertFalse(np.array_equal(base[540:], self.render(self.image, valid, self.stats, "")[540:]))
