"""仅检查 GP200 腕部手眼引导和显示，不需要相机、ROS 或桌面。"""
import unittest
from unittest.mock import patch

import numpy as np

import pose_guide
import wrist_handeye_preview as panel


class WristHandEyePreviewTests(unittest.TestCase):
    def setUp(self):
        self.image = np.arange(480*640*3, dtype=np.uint8).reshape(480, 640, 3)
        self.step = panel.current("left", "train", 15)
        self.stats = dict(train=15, valid=0, corners=88, sharpness=566.,
                          arm_dt_ms=1.2, torso_dt_ms=.5, torso_drift_rad=.0015,
                          rotation_deg=16.7, displacement_mm=118.5,
                          spread_deg=3.61, projected_deg=4.17)

    def test_steps_and_groups_advance_only_by_saved_count(self):
        self.assertEqual(panel.LIMIT, {"train": 20, "valid": 5})
        for side in ("left", "right"):
            for split, total in panel.LIMIT.items():
                steps = [panel.current(side, split, n) for n in range(total)]
                self.assertEqual(len({s['instruction'] for s in steps}), total)
                for n, s in enumerate(steps, 1):
                    self.assertEqual((s["side"], s["split"], s["number"], s["total"]),
                                     (side, split, n, total))
                    group = [i for i in steps if i["group"] == s["group"]]
                    self.assertEqual((s["index"], s["count"]), (group.index(s) + 1, len(group)))
                    self.assertTrue(s["title"] and s["note"])
                self.assertEqual({s["group"] for s in steps}, set(range(1, steps[0]["groups"]+1)))
        extra = panel.current("right", "train", 23)
        self.assertEqual((extra["title"], extra["number"], extra["index"]), ("补拍", 24, 4))
        self.assertIn("4°", extra["note"])
        for args in (("head", "valid", 1), ("left", "other", 0), ("left", "train", -1)):
            with self.assertRaises(ValueError):
                panel.current(*args)

    def test_validation_complete_never_requests_a_sixth_pose_or_switch_after_right(self):
        for side in ("left", "right"):
            step = panel.current(side, "valid", 5)
            self.assertEqual(step["number"], 5)
            self.assertIn("完成", step["title"])
        self.assertNotIn("下一侧", panel.current("right", "valid", 4)["note"])

    def test_missing_rgb_never_advertises_ready(self):
        waiting = panel.render(None, self.step, self.stats, "等待图像")
        no_image = panel.render(None, self.step, self.stats, "")
        np.testing.assert_array_equal(waiting[480:550], no_image[480:550])

    def test_click_coordinates_do_not_shift_after_stage_or_font_change(self):
        original = self.image.copy()
        for font in (pose_guide.FONT_PATH, "/missing-font.ttc"):
            with patch.object(pose_guide, "FONT_PATH", font):
                for split, count in (("train", 0), ("train", 22), ("valid", 4)):
                    for reason in ("", "请检查关节反馈。"*40):
                        step = panel.current("right", split, count)
                        view = panel.render(self.image, step, self.stats, reason)
                        self.assertEqual(view.shape, (720, 1280, 3))
                        self.assertEqual(view.dtype, np.uint8)
                        np.testing.assert_array_equal(view[:480, :640], original)
                        np.testing.assert_array_equal(self.image, original)

    def test_pending_stream_still_shows_status_and_next_pose(self):
        stats = dict.fromkeys(self.stats)
        stats.update(train=0, valid=0)
        view = panel.render(None, self.step, stats, "等待图像")
        for region in (view[:480, :640], view[:480, 640:], view[480:]):
            self.assertGreater(np.ptp(region), 80)

    def test_live_metrics_and_status_in_both_renderers(self):
        for font in (pose_guide.FONT_PATH, "/missing-font.ttc"):
            with patch.object(pose_guide, "FONT_PATH", font):
                def show(step=self.step, stats=self.stats, reason=""):
                    return panel.render(self.image, step, stats, reason)
                base = show()
                for key in self.stats:
                    with self.subTest(font=font, metric=key):
                        modified = dict(self.stats)
                        modified[key] = 2 if key in ("train", "valid") else None
                        self.assertFalse(np.array_equal(base[:480], show(stats=modified)[:480]))
                self.assertFalse(np.array_equal(base[480:], show(reason="请停稳")[480:]))
                self.assertFalse(np.array_equal(base, show(step=panel.current("right", "train", 15))))
                self.assertFalse(np.array_equal(base[480:], show(step=panel.current("left", "valid", 2))[480:]))
