"""合成 GP200、模拟消息及临时目录。无需 ROS、相机或桌面。"""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

import capture
import lens
import target
import wrist_depth as wd


def header(ms=3000):
    return NS(stamp=NS(sec=ms // 1000, nanosec=ms % 1000 * capture.MS),
              frame_id="/hdas/camera_wrist_left_color_optical_frame")


def message(z, ms=3005, encoding="16UC1"):
    return NS(data=z.tobytes(), step=z.strides[0], width=z.shape[1], height=z.shape[0],
              is_bigendian=False, encoding=encoding, header=header(ms))


class DepthTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "depth/left"
        self.board = target.load_board(wd.BOARD)
        self.src = dict(size=[640, 480], topic=capture.IMAGES["left"], frame_id=header().frame_id)
        self.intr = dict(camera="left", model="pinhole", source=self.src, D=[0.]*5,
                         K=[[600, 0, 319.5], [0, 600, 239.5], [0, 0, 1]])
        self.topic = "/hdas/camera_wrist_left/aligned_depth_to_color/image_raw"
        img = np.full((480, 640), 255, np.uint8)
        img[132:348, 176:464] = np.kron(np.indices((9, 12)).sum(axis=0) % 2, np.ones((24, 24))) * 255
        self.rgb = NS(header=header(), data=cv.imencode(".jpg", img)[1], format="jpeg")
        self.z = np.full((480, 640), 750, np.uint16)
        # 前景相对 RGB 平移 (+4, -3) px，板面比 PnP 预期的 375 mm 深 4 mm。
        self.z[77:397, 164:484] = 379
        self.z[200:220, 300:360] = 0
        self.depth = message(self.z)

    def test_endian_padding_float_and_scale(self):
        msg = NS(data=b"\x00\x03\x01\x02xx"*2, encoding="16UC1", width=2,
                 height=2, step=6, is_bigendian=True)
        np.testing.assert_array_equal(wd.decode_depth(msg), [[3, 258], [3, 258]])
        msg.step = 3
        with self.assertRaises(ValueError):
            wd.decode_depth(msg)
        z = np.array([[np.nan, .25, np.inf]], np.float32)
        np.testing.assert_array_equal(wd.decode_depth(message(z, encoding="32FC1")), z)
        self.assertEqual(wd.unit("16UC1", .0001), .0001)
        self.assertEqual(wd.unit("32FC1", None), 1.)
        for encoding, scale in [("mono16", None), ("16UC1", 0), ("16UC1", np.nan), ("32FC1", .001)]:
            with self.assertRaises(ValueError):
                wd.unit(encoding, scale)

    def test_nearest_pair_and_invalid_streams(self):
        now = 3100*capture.MS
        pair = wd.match([self.rgb], [self.depth, message(self.z, 3010)], now)
        self.assertIs(pair[1], self.depth)
        for ms in [0, 3021, 2979]:
            with self.assertRaises(ValueError):
                wd.match([self.rgb], [message(self.z, ms)], now)
        with self.assertRaises(ValueError):
            wd.match([self.rgb], [self.depth], 4000*capture.MS)
        self.depth.header.frame_id = "depth_optical_frame"
        with self.assertRaisesRegex(ValueError, "frame_id"):
            wd.prepare(self.rgb, self.depth, "left", self.topic, None)
        with self.assertRaisesRegex(ValueError, "尺寸"):
            wd.prepare(self.rgb, message(self.z[:400].copy()), "left", self.topic, None)
        with self.assertRaisesRegex(ValueError, "对齐"):
            wd.prepare(self.rgb, message(self.z), "left", "/hdas/camera_wrist_left/depth/image_raw", None)

    def simulate_capture(self, topic=None, delay_ms=0, repeat=False, late_topic=None):
        callbacks = {}
        color_topic = topic or capture.IMAGES["left"]
        local_ns = 1_000_000_000
        def subscribe(cls, topic, callback, qos):
            callbacks[topic] = callback
            if topic != late_topic:
                callback(self.rgb if topic == color_topic else self.depth)
        def spin_once(node, timeout_sec):
            nonlocal local_ns
            local_ns += delay_ms * capture.MS
            if repeat:
                callbacks[color_topic](self.rgb)
                callbacks[self.topic](self.depth)
            elif late_topic:
                callbacks[late_topic](self.rgb if late_topic == color_topic else self.depth)
        node = NS(create_subscription=subscribe,
                  get_clock=lambda: NS(now=lambda: NS(nanoseconds=3100*capture.MS)))
        args = NS(side="left", root=self.root, depth_scale=None, depth_topic=None, preview=False, topic=topic)
        fake = {"rclpy": NS(ok=lambda: True, spin_once=spin_once),
                "rclpy.qos": NS(qos_profile_sensor_data=None),
                "sensor_msgs.msg": NS(Image=object, CompressedImage=object)}
        stdin = StringIO("\nq\n")
        out = StringIO()
        with patch.dict(sys.modules, fake), patch.object(sys, "stdin", stdin), redirect_stdout(out), \
                patch.object(wd.time, "monotonic_ns", lambda: local_ns), \
                patch.object(wd.select, "select", return_value=([stdin], [], [])):
            wd.capture(node, args, self.board)
        self.assertEqual(set(callbacks), {color_topic, self.topic})
        return out.getvalue()

    def capture_one(self, topic=None):
        self.simulate_capture(topic)
        np.testing.assert_array_equal(np.load(self.folder/"3000000000.npy"), self.z)

    def test_camera_41170ms_ahead_of_ros_keeps_original_timestamps(self):
        self.rgb.header = header(44270)
        self.depth.header = header(44275)
        output = self.simulate_capture()
        path = self.folder / "44270000000.json"
        self.assertTrue(path.is_file(), output)
        meta = json.loads(path.read_text())
        self.assertEqual((meta["stamp_ns"], meta["depth_stamp_ns"]), (44_270_000_000, 44_275_000_000))

    def test_repeated_stale_messages_do_not_refresh_stream(self):
        output = self.simulate_capture(delay_ms=1000, repeat=True)
        self.assertFalse(list(self.folder.iterdir()), output)

    def test_either_stream_can_expire_waiting_for_the_other(self):
        for topic in (self.topic, capture.IMAGES["left"]):
            with self.subTest(late=topic):
                output = self.simulate_capture(delay_ms=1000, late_topic=topic)
                self.assertFalse(list(self.folder.iterdir()), output)

    def test_simultaneous_receipt_does_not_hide_21ms_skew(self):
        self.depth.header = header(3021)
        output = self.simulate_capture()
        self.assertFalse(list(self.folder.iterdir()), output)

    def test_reject_duplicate_depth_before_writing_second_rgb(self):
        self.depth = message(self.z, ms=3016)
        self.capture_one()
        self.rgb.header = header(3033)
        pair = wd.prepare(self.rgb, self.depth, "left", self.topic, None)
        with self.assertRaisesRegex(ValueError, "深度"):
            wd.save(self.folder, self.board, *pair)
        self.assertFalse(list(self.folder.glob("3033000000.*")))

    def test_custom_rgb_requires_matching_source_and_side(self):
        topic = "/remapped/wrist_left/color/compressed"
        self.capture_one(topic)
        with self.assertRaisesRegex(ValueError, "来源"):
            wd.verify(self.folder, "left", self.board, self.intr, False)
        self.intr["source"]["topic"] = topic
        self.assertAlmostEqual(self.run_verify()["median_bias_mm"], 4, delta=.3)
        for wrong in (capture.IMAGES["right"], capture.IMAGES["head"], "/remapped/wrist_right/compressed"):
            with self.assertRaisesRegex(ValueError, "同侧"):
                wd.prepare(self.rgb, self.depth, "left", self.topic, None, wrong)

    def run_verify(self, centered=True):
        (self.root/"left.json").write_text(json.dumps(self.intr))
        argv = ["wrist_depth.py", "verify", "left", "--root", str(self.root), "--out", str(self.root)]
        if centered:
            argv.append("--centered-gp200")
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
            wd.main()
        result = json.loads((self.root/"depth_left.json").read_text())
        return result["samples"][0]

    def test_capture_and_verify_shifted_edges(self):
        self.capture_one()
        report = self.run_verify()
        self.assertAlmostEqual(report["median_bias_mm"], 4, delta=.3)
        self.assertAlmostEqual(report["p95_abs_mm"], 4, delta=.3)
        self.assertTrue(.9 < report["valid_fraction"] < 1.)
        edges = report["alignment"]
        self.assertEqual(edges["status"], "measured")
        np.testing.assert_allclose(edges["shift_xy_px"], [4, -3], atol=.35)
        self.assertEqual(self.run_verify(False)["alignment"]["status"], "indeterminate")

    def test_no_edge_or_no_valid_depth_is_indeterminate(self):
        self.capture_one()
        for z in (375, 0):
            np.save(self.folder/"3000000000.npy", np.full_like(self.z, z))
            report = self.run_verify()
            self.assertEqual(report["alignment"]["status"], "indeterminate")
            if not z:
                self.assertEqual(report["valid_fraction"], 0)
                self.assertIsNone(report["median_bias_mm"])

    def test_rejects_wrong_source_or_calibration_sample(self):
        self.capture_one()
        for change in [dict(source=dict(self.src, frame_id="other")), dict(camera="right"),
                       dict(validation_stamps_ns=[3000000000]),
                       dict(sample_stamps_ns=[3000000000])]:
            with self.assertRaises(ValueError):
                wd.verify(self.folder, "left", self.board, dict(self.intr, **change), False)

    def test_float_metres_and_holes(self):
        self.z = self.z.astype(np.float32) / 1000.
        self.z[200:210, 300:360] = np.nan
        self.z[210:220, 300:360] = np.inf
        self.depth = message(self.z, encoding="32FC1")
        self.capture_one()
        result = self.run_verify()
        self.assertEqual(result["roi_pixels"]-result["valid_pixels"], 1200)
        self.assertAlmostEqual(result["median_bias_mm"], 4., delta=.3)
        np.testing.assert_allclose(result["alignment"]["shift_xy_px"], [4, -3], atol=.35)

    def test_single_missing_edge_and_ambiguous_background(self):
        self.z[:77] = 0
        self.depth = message(self.z)
        self.capture_one()
        report = self.run_verify()
        self.assertEqual(report["alignment"]["status"], "indeterminate")
        self.assertIn(0, report["alignment"]["support_by_edge"])
        self.z[self.z != 379] = 399
        np.save(self.folder/"3000000000.npy", self.z)
        report = self.run_verify()
        self.assertEqual(report["alignment"]["status"], "indeterminate")

    def test_tilted_fisheye_compares_optical_z(self):
        intr = dict(self.intr, model="fisheye", D=[-.05, .002, .001, 0])
        T = np.eye(4)
        T[:3, :3] = cv.Rodrigues(np.array([.37, -.28, .1]))[0]
        T[:3, 3] = [-.09, -.05, .45]
        xyz = np.column_stack([np.mgrid[:11, :8].T.reshape(-1, 2)*.015, np.zeros(88)])
        uv = lens.project(xyz, T, intr)
        np.testing.assert_allclose(wd.plane_z(uv, T, intr), xyz @ T[2, :3] + T[2, 3], atol=1e-6)

    def test_tilted_distorted_outer_edges(self):
        intr = dict(self.intr, D=[-.06, .01, .002, -.001, 0])
        K, D = np.array(intr["K"]), np.array(intr["D"])
        T = np.eye(4)
        T[:3, :3] = cv.Rodrigues(np.array([.2, .3, .4]))[0]
        T[:3, 3] = [.035, .015, .53]
        y, x = np.indices(self.z.shape, dtype=float)
        uv = np.column_stack([x.ravel(), y.ravel()])
        xy = cv.undistortPoints(uv, K, D).reshape(-1, 2)
        rays = np.column_stack([xy, np.ones(len(xy))])
        n, t = T[:3, 2], T[:3, 3]
        z = (n @ t)/(rays @ n)
        coords = (rays*z[:, None]-t) @ T[:3, :3]
        z[np.max(abs(coords[:, :2]), axis=1) > .1] = .97
        shifted = np.roll(z.reshape(self.z.shape), [-3, 4], axis=(0, 1))
        report = wd.edge_alignment(shifted, T, intr, np.zeros(3), 0)
        np.testing.assert_allclose(report["shift_xy_px"], [4, -3], atol=.15)

    def test_partial_adjacent_edges_allow_small_holes_and_occlusion(self):
        self.z[:77] = 0
        self.z[:, :164] = 0
        self.z[395:398, :] = 0
        self.z[:, 483:485] = 0
        pair = wd.prepare(self.rgb, message(self.z), "left", self.topic, None)
        self.folder.mkdir(parents=True, exist_ok=True)
        wd.save(self.folder, self.board, *pair)
        report = wd.verify(self.folder,"left",self.board,self.intr,True,partial_edges=True)
        edge = report["samples"][0]["alignment"]
        self.assertEqual(edge["status"], "partial")
        self.assertEqual(edge["used_edges"], [1,2])
        np.testing.assert_allclose(edge["shift_xy_px"], [4, -3], atol=.75)
        self.assertEqual(self.run_verify()["alignment"]["status"], "indeterminate")

    def test_partial_rejects_parallel_edges_no_depth_and_wide_unknown_strip(self):
        for mode in ("parallel", "empty", "gap", "no_background"):
            z = self.z.copy()
            if mode == "parallel":
                z[:77] = 0
                z[:, :164] = 750
                z[397:] = 0
            elif mode == "empty":
                z[:] = 0
            elif mode == "gap":
                z[71:83,:] = z[391:403,:] = z[:,158:170] = z[:,478:490] = 0
            else:
                z[z==750]=390
            xyz, uv = target.detect(capture.decode(self.rgb), self.board)
            view = wd.View("test", xyz, uv, dict(stamp_ns=1, depth_stamp_ns=1))
            edge = wd.measure(view,z*.001,self.intr,True,partial_edges=True)["alignment"]
            self.assertEqual(edge["status"],"indeterminate", mode)
            self.assertNotIn("shift_xy_px",edge)

    def test_recheck_wide_search_distinguishes_translation_from_expansion(self):
        for expansion in (False, True):
            z = np.full_like(self.z, 800)
            if expansion:
                z[63:417, 132:508] = 379  # 上下各扩 17，左右各扩 28
            else:
                z[63:383, 188:508] = 379  # 整体右移 28，上移 17
            _, _, meta = wd.prepare(self.rgb, message(z), "left", self.topic, None)
            xyz, uv = target.detect(capture.decode(self.rgb), self.board)
            view = wd.View("wide", xyz, uv, meta)
            self.assertEqual(wd.measure(view, z*.001, self.intr, True)["alignment"]["status"],
                             "indeterminate")
            edge = wd.measure(view, z*.001, self.intr, True, partial_edges=True)["alignment"]
            self.assertEqual(edge["visible_edges"], [0, 1, 2, 3])
            self.assertEqual(edge["used_edges"], [0, 1, 2, 3])
            self.assertTrue(all(len(line) >= 16 for line in edge["depth_traces"]))
            if expansion:
                self.assertEqual(edge["status"], "indeterminate")
                self.assertNotIn("shift_xy_px", edge)
                np.testing.assert_allclose(edge["offset_by_edge_px"], [17, 28, 17, 28], atol=.3)
            else:
                self.assertEqual(edge["status"], "measured")
                np.testing.assert_allclose(edge["shift_xy_px"], [28,-17], atol=.3)

    def test_recheck_detects_silhouette_without_inventing_locations_in_depth_holes(self):
        # 模拟实拍。右侧可定位，另三侧有约 15 px 的空洞。
        z = np.full_like(self.z, 800)
        z[63:412, 140:508] = 0
        z[78:397, 155:508] = 379
        xyz, uv = target.detect(capture.decode(self.rgb), self.board)
        view = wd.View("gaps", xyz, uv, dict(stamp_ns=1, depth_stamp_ns=1))
        edge = wd.measure(view, z*.001, self.intr, True, partial_edges=True)["alignment"]
        self.assertEqual(edge["visible_edges"], [0, 1, 2, 3])
        self.assertEqual(edge["used_edges"], [1])
        self.assertEqual(edge["status"], "indeterminate")
        self.assertNotIn("shift_xy_px", edge)
        self.assertAlmostEqual(edge["offset_by_edge_px"][1], 28, delta=.3)
        self.assertIsNone(edge["offset_by_edge_px"][3])
        self.assertEqual(edge["median_gap_by_edge_px"], [15,0,15,15])

    def test_recheck_clips_search_to_valid_image_and_rejects_no_background(self):
        T = np.eye(4)
        T[:3, 3] = [-.09, 0, .375]
        z = np.full(self.z.shape, .750)
        z[80:400, 16:336] = .375
        edge = wd.edge_alignment(z, T, self.intr, np.zeros(3), 0, partial_edges=True)
        self.assertEqual(edge["used_edges"], [0,1,2,3])
        z[:] = .375
        edge = wd.edge_alignment(z, T, self.intr, np.zeros(3), 0, partial_edges=True)
        self.assertFalse(edge["visible_edges"])
        self.assertNotIn("shift_xy_px", edge)
