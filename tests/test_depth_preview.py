"""无桌面渲染 GP200 双腕预览，颜色图和测量数据应始终保持原样。"""
import unittest
from unittest.mock import patch

import numpy as np

import depth_preview as preview
import pose_guide


class DepthPreviewTests(unittest.TestCase):
    def setUp(self):
        self.step = dict(number=1, total=10, group=1, groups=3, title="中心距离", index=1,
                         count=3, instruction="棋盘放在画面中央，正对镜头，距离约 35 cm",
                         note="完整露出外框，板后留出至少 10 cm，手指避开板边。")
        self.counts = dict(left=0, right=0)
        self.image = np.full((480, 640, 3), [60, 73, 240], np.uint8)
        self.z = np.full((480, 640), .4)

    def render(self, reason="", side="left", **kwargs):
        return preview.render(side, self.counts, self.step, reason, **kwargs)

    def test_each_missing_stream_leaves_the_other_visible(self):
        wait = self.render("等待图像")
        self.assertEqual(wait.shape, (720, 1280, 3))
        self.assertEqual(wait.dtype, np.uint8)
        rgb = self.render("等待深度", image=self.image)
        depth = self.render("等待彩色图", z=self.z)
        np.testing.assert_array_equal(rgb[56:536, :640], self.image)
        np.testing.assert_array_equal(depth[56:536, :640], wait[56:536, :640])
        np.testing.assert_array_equal(rgb[56:536, 640:], wait[56:536, 640:])
        self.assertFalse(np.array_equal(depth[56:536, 640:], wait[56:536, 640:]))

    def test_invalid_depth_is_black_and_range_is_fixed_across_frames(self):
        self.z[0, :4] = [np.nan, np.inf, -.1, 0.]
        self.z[0, 4] = .9
        original = self.z.copy()
        frame = self.render(z=self.z)
        np.testing.assert_array_equal(self.z, original)
        np.testing.assert_array_equal(frame[56, 640:644], np.zeros((4, 3)))
        self.assertTrue(frame[56, 644].any())
        self.assertFalse(np.array_equal(frame[56, 644], frame[56, 645]))
        self.z[0, 4] = 5.
        np.testing.assert_array_equal(frame[56, 645], self.render(z=self.z)[56, 645])

    def test_same_corner_and_outline_on_both_sides_without_altering_source(self):
        original = self.image.copy()
        points = np.array([[73., 81.]])
        outline = np.array([[23., 15.], [200., 15.], [200., 119.], [23., 119.]])
        base = self.render(image=self.image, z=self.z)
        with_markers = self.render(image=self.image, z=self.z, points=points, outline=outline,
                                   delta_ms=1.37, score=377., valid_fraction=.987, median_mm=401.)
        np.testing.assert_array_equal(self.image, original)
        for offset in (0, 640):
            for x, y in ((73, 81), (65, 15)):
                self.assertFalse(np.array_equal(base[56+y, offset+x], with_markers[56+y, offset+x]))

    def test_only_used_edges_are_solid_green_in_both_views(self):
        self.step.update(total=5)
        # 从右下角开始编号，索引 3 和 0 跨过数组末尾。高支持数的拒绝边也应显示为虚线。
        outline = np.array([[470, 350], [170, 350], [170, 100], [470, 100]])
        edge = dict(status="partial", support_by_edge=[22, 0, 23, 19], used_edges=[3, 0])
        original = self.image.copy()
        frame = self.render(image=self.image, z=self.z, outline=outline, edge=edge)
        base = self.render(image=self.image, z=self.z)
        np.testing.assert_array_equal(original, self.image)
        for offset in (0, 640):
            view = frame[56:536, offset:offset+640].astype(int)
            old = base[56:536, offset:offset+640]
            green = view[:, :, 1] > np.maximum(view[:, :, 0], view[:, :, 2]) + 50
            self.assertTrue(green[110:340, 470].all())
            self.assertTrue(green[350, 180:460].all())
            self.assertFalse(green[100, 180:460].any())
            self.assertFalse(green[110:340, 170].any())
            gaps = (view[100, 180:460] == old[100, 180:460]).all(axis=1)
            self.assertTrue(gaps.any() and not gaps.all())

    def test_recheck_distinguishes_z_only_from_alignment_without_blocking_save(self):
        self.step.update(total=5)
        weak = dict(status="indeterminate", support_by_edge=[18, 0, 17, 0], used_edges=[0, 2])
        partial = dict(status="partial", support_by_edge=[18, 17, 0, 0], used_edges=[0, 1])
        all_edges = dict(status="measured", support_by_edge=[21]*4, used_edges=[0, 1, 2, 3])
        ready = self.render(edge=weak)
        pair = self.render(edge=partial)
        full = self.render(edge=all_edges)
        self.assertFalse(np.array_equal(ready[580:], pair[580:]))
        self.assertFalse(np.array_equal(pair[580:], full[580:]))
        self.assertFalse(np.array_equal(ready, self.render("移动中", edge=weak)))
        with patch.object(pose_guide, "FONT_PATH", "/missing/noto.ttc"):
            self.assertFalse(np.array_equal(self.render(edge=weak), self.render(edge=partial)))

    def test_visible_contours_are_amber_even_when_not_localized(self):
        outline = np.array([[100, 100], [380, 100], [380, 290], [100, 290]])
        edge = dict(status="indeterminate", visible_edges=[0, 1, 2], used_edges=[1])
        frame = self.render(image=self.image, z=self.z, outline=outline, edge=edge)
        for offset in (0, 640):
            area = frame[56:536, offset:offset+640].astype(int)
            for y in (100, 290):
                blue, green, red = area[y, 115:365].T
                self.assertTrue(((red > green) & (green > blue + 60)).all())
            self.assertGreater(area[155, 380, 1], area[155, 380, 2] + 50)
            self.assertTrue((area[115:275, 100] == area[115:275, 50]).all(axis=1).any())

    def test_depth_samples_only_draw_on_right_without_modifying_source(self):
        edge = dict(status="indeterminate", visible_edges=[0, 1, 2, 3], used_edges=[1])
        traces = [[[70., 53.]], [[600., 138.]], [], []]
        z = self.z.copy()
        before = self.render(image=self.image, z=self.z, edge=edge)
        after = self.render(image=self.image, z=self.z, edge=dict(edge, depth_traces=traces))
        np.testing.assert_array_equal(z, self.z)
        np.testing.assert_array_equal(before[56:536, :640], after[56:536, :640])
        for x, y in ((70, 53), (600, 138)):
            self.assertFalse(np.array_equal(before[56+y, 640+x], after[56+y, 640+x]))

    def test_caption_updates_visibility_and_localization_independently(self):
        edge = dict(status="indeterminate", visible_edges=[0, 1, 2, 3], used_edges=[1])
        for path in (pose_guide.FONT_PATH, "/missing/noto.ttc"):
            with patch.object(pose_guide, "FONT_PATH", path):
                base = self.render(edge=edge)[580:]
                for change in [dict(visible_edges=[1]), dict(used_edges=[])]:
                    self.assertFalse(np.array_equal(base, self.render(edge=dict(edge, **change))[580:]))

    def test_edge_failure_before_sampling_and_inconsistent_shift_refresh_guidance(self):
        self.step.update(total=5)
        early = dict(status="indeterminate", reason="有效深度过少")
        outline = np.array([[100, 100], [200, 100], [200, 200], [100, 200]])
        frame = self.render("无深度", image=self.image, outline=outline, edge=early)
        self.assertEqual(frame.shape, (720, 1280, 3))
        full = dict(status="measured", support_by_edge=[21]*4, used_edges=[0, 1, 2, 3])
        rough = dict(full, status="partial")
        inconsistent = dict(full, status="indeterminate", reason="不同板边的偏移不一致，请换一个握板位置")
        self.assertFalse(np.array_equal(self.render(edge=full), self.render(edge=rough)))
        self.assertFalse(np.array_equal(self.render(edge=inconsistent),
                                        self.render(edge=dict(inconsistent, reason="识别失败"))))

    def test_wait_reason_pose_and_stats_update_on_redraw(self):
        ready = self.render()
        self.assertFalse(np.array_equal(ready, self.render("尚未停稳" * 60)))
        self.assertFalse(np.array_equal(ready, self.render(side="right")))
        self.assertFalse(np.array_equal(ready, self.render(delta_ms=4.32)))
        self.counts["left"] = 1
        self.step.update(number=2, index=2, instruction="将棋盘向左移")
        self.assertFalse(np.array_equal(ready, self.render()))

    def test_no_font_still_shows_progress_and_wait_state(self):
        with patch.object(pose_guide, "FONT_PATH", "/missing/noto.ttc"):
            ready = self.render(image=self.image)
            np.testing.assert_array_equal(ready[56:536, :640], self.image)
            self.assertFalse(np.array_equal(ready, self.render("等待同步", image=self.image)))
            self.counts["left"] = 1
            self.step.update(number=2, index=2)
            self.assertFalse(np.array_equal(ready, self.render(image=self.image)))

    def test_fallback_legend_and_stats_fit_inside_frame(self):
        with patch.object(pose_guide, "FONT_PATH", "/missing/noto.ttc"):
            frame = self.render(side="right", score=13888., delta_ms=20.,
                                valid_fraction=1., median_mm=1570.)
            self.assertLess(frame[:56, -10:].max(), 100)
            self.assertLess(frame[536:580, -10:].max(), 100)
