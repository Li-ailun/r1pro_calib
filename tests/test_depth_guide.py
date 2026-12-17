"""合成消息驱动双腕采集、续拍和双腕验证，不访问真机。"""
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

import capture
import target
import wrist_depth as wd
from tests.test_wrist_preview import message as rgb_msg
from tests.test_wrist_depth import message as depth_msg


BOARD = target.load_board(wd.BOARD)


def messages(side, ms, x=160, y=120):
    color = rgb_msg(ms, x, y)
    raw = np.full((480, 640), 900, np.uint16)
    # 24 px/格，板边长为 320 px。保留一个空洞来检查原始深度的保存。
    raw[y-52:y+268, x-16:x+304] = 379
    raw[y+80:y+85, x+100:x+105] = 0
    depth = depth_msg(raw, ms+5)
    color.header.frame_id = depth.header.frame_id = side + "_color"
    return color, depth


class GuidedDepthTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = NS(side="wrists", root=self.root, out=self.root, depth_scale=None,
                       topic=None, depth_topic=None, preview=True)
        for side in ("left", "right"):
            intr = dict(camera=side, source=dict(topic=capture.IMAGES[side], frame_id=side+"_color",
                                                 size=[640, 480]), model="pinhole", D=[0.]*5,
                        K=[[600, 0, 319.5], [0, 600, 239.5], [0, 0, 1]])
            (self.root/f"{side}.json").write_text(json.dumps(intr))

    def pair(self, ms, x=160, y=120):
        return wd.prepare(*messages("left", ms, x, y), "left", wd.TOPICS["left"], None)

    def test_no_progress_on_motion_holes_or_an_incomplete_outer_border(self):
        guide = wd.depth_guides(self.args, BOARD)["left"]
        guide.observe(self.pair(1000))
        self.assertTrue(guide.reason)
        guide.observe(self.pair(1200, 200))
        self.assertIn("移动", guide.reason)
        guide.observe(self.pair(1400, 200))
        self.assertFalse(guide.reason)
        self.assertAlmostEqual(guide.fields["median_mm"], 379)
        self.assertGreater(guide.fields["valid_fraction"], .99)
        self.assertAlmostEqual(guide.fields["delta_ms"], 5)
        pair = self.pair(1600, 200)
        pair[1][:] = 0
        guide.observe(pair)
        self.assertIn("深度", guide.reason)
        guide.observe(self.pair(1800, 200, 54))
        self.assertIn("外框", guide.reason)
        self.assertEqual(guide.counts["left"], 0)

    def test_centered_tilt_counts_but_hand_jitter_does_not(self):
        guide = wd.depth_guides(self.args, BOARD)["left"]
        # 仿照腕部 f=394 px。距离 45 cm、绕中心俯仰 20° 时平均角点位移不足半格。
        def tilted(ms, angle, shift=0):
            _, raw, meta = self.pair(ms)
            squares = np.kron(np.indices((9, 12)).sum(axis=0) % 2, np.ones((60, 60))) * 230 + 12
            xyz = np.array([[-90., -67.5, 0], [90., -67.5, 0], [90., 67.5, 0], [-90., 67.5, 0]])
            K = np.array([[394., 0, 320+shift], [0, 394., 240], [0, 0, 1]])
            dst = cv.projectPoints(xyz, np.array([np.deg2rad(angle), 0, 0]),
                                   np.array([0., 0, 450.]), K, None)[0]
            src = np.float32([[0, 0], [720, 0], [720, 540], [0, 540]])
            H = cv.getPerspectiveTransform(src, dst.astype(np.float32))
            plane = cv.warpPerspective(squares.astype(np.uint8), H, (640, 480), borderValue=244)
            return cv.cvtColor(plane, cv.COLOR_GRAY2BGR), raw, meta

        guide.observe(tilted(1000, 0))
        guide.record(guide.pair[2], guide.fields["points"])
        guide.observe(tilted(1200, 0, 2))
        self.assertIn("重复", guide.reason)
        guide.observe(tilted(1400, 20))
        guide.observe(tilted(1600, 20))
        self.assertFalse(guide.reason)

    def test_failed_depth_write_leaves_no_half_sample_or_count(self):
        folder = self.root/"depth/left"
        folder.mkdir(parents=True)
        guide = wd.depth_guides(self.args, BOARD)["left"]
        guide.observe(self.pair(1000))
        guide.observe(self.pair(1200))
        with patch.object(np, "save", side_effect=OSError("disk full")), self.assertRaises(OSError):
            wd.save(folder, BOARD, *guide.pair, guide=guide)
        self.assertEqual(guide.counts["left"], 0)
        self.assertEqual(list(folder.iterdir()), [])

    def test_reject_unusable_samples_on_resume(self):
        folder = self.root/"depth/left"
        folder.mkdir(parents=True)
        pair = self.pair(1000)
        wd.save(folder, BOARD, *pair)
        guide = wd.depth_guides(self.args, BOARD)["left"]
        self.assertEqual(guide.counts["left"], 1)
        guide.observe(self.pair(2000))
        self.assertIn("重复", guide.reason)
        wrong = self.pair(2100, 220)
        wrong[2]["depth_scale_m"] = .01
        guide.observe(wrong)
        self.assertIn("单位", guide.reason)
        (folder/"1000000000.npy").unlink()
        with self.assertRaisesRegex(ValueError, "不完整"):
            wd.depth_guides(self.args, BOARD)

    def test_missing_stream_and_skew_leave_useful_preview(self):
        a, b = messages("left", 1000)
        for colors, depths, missing in [([a], [], "深度"), ([], [b], "RGB")]:
            fields, reason = wd.diagnostics(colors, depths, 1050*capture.MS, None)
            self.assertIn(missing, reason)
            self.assertEqual(fields.get("image") is None, not colors)
            self.assertEqual(fields.get("z") is None, not depths)
        b.header.stamp.nanosec = 25*capture.MS
        fields, reason = wd.diagnostics([a], [b], 1050*capture.MS, None)
        self.assertEqual(fields["delta_ms"], 25)
        self.assertIn("20 ms", reason)
        self.assertIn("25", reason)
        fields, reason = wd.diagnostics([a], [b], 1900*capture.MS, None)
        self.assertIsNone(fields.get("image"))
        self.assertIsNone(fields.get("z"))
        self.assertIn("停流", reason)

    def test_recheck_pause_resume_auto_verify_keeps_previous_run(self):
        left = [capture.IMAGES["left"], wd.TOPICS["left"]]
        right = [capture.IMAGES["right"], wd.TOPICS["right"]]
        self.args.recheck = True
        for side in ("left", "right"):
            old = self.root/"depth"/side
            old.mkdir(parents=True)
            (old/"example.json").write_text("previous")
            (self.root/f"depth_{side}.json").write_text("previous result")
        self.assertEqual(self.simulate(stop=6), left + right)
        self.assertFalse(list(self.root.glob("depth_recheck_*.json")))
        self.assertEqual(self.simulate(start=6, stop=10), right)
        self.assertEqual(self.simulate(start=10, stop=10), [])
        for side in ("left","right"):
            self.assertEqual((self.root/"depth"/side/"example.json").read_text(), "previous")
            self.assertEqual((self.root/f"depth_{side}.json").read_text(), "previous result")
            paths = sorted((self.root/"depth_recheck"/side).glob("*.json"), key=lambda p: int(p.stem))
            saved = [json.loads(p.read_text()) for p in paths]
            self.assertEqual([m["pose_guide"]["number"] for m in saved], [1,2,3,4,5])
            self.assertEqual({m["pose_guide"]["total"] for m in saved}, {5})
            self.assertEqual(len({m["pose_guide"]["instruction"] for m in saved}), 5)
            self.assertTrue(all("edge_preview" in m for m in saved))
            for m in saved:
                info = m["observed_camera_info"]
                self.assertAlmostEqual(info["color"]["k"][0], 394.0)
                self.assertAlmostEqual(info["aligned_depth_to_color"]["k"][0], 434.0)
                self.assertEqual(info["color"]["frame_id"], side+"_color")
            result=json.loads((self.root/f"depth_recheck_{side}.json").read_text())
            self.assertEqual(result["summary"]["images"], 5)
            self.assertEqual(result["summary"]["measured_z"], 5)
            self.assertEqual(result["summary"]["measured_edges"], 5)
            self.assertEqual(result["summary"]["localized_sides"], 20)
            self.assertEqual(result["summary"]["visible_sides"], 20)
        argv = ["wrist_depth.py", "verify", "wrists", "--recheck", "--root", str(self.root), "--out", str(self.root)]
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
            wd.main()

    def test_recheck_live_feedback_matches_offline_when_hand_hides_one_edge(self):
        self.args.recheck = True
        guide = wd.depth_guides(self.args, BOARD)["left"]
        folder = self.root/"depth_recheck/left"
        folder.mkdir(parents=True)
        for ms in (1000,1200):
            pair = self.pair(ms)
            pair[1][:68] = 0
            guide.observe(pair)
        self.assertEqual(guide.reason, "")
        self.assertEqual(guide.fields["edge"]["status"], "partial")
        self.assertEqual(len(guide.fields["edge"]["used_edges"]), 3)
        wd.save(folder, BOARD, *guide.pair, guide=guide)
        intr = json.loads((self.root/"left.json").read_text())
        report = wd.verify(folder,"left",BOARD,intr,True,partial_edges=True)
        self.assertEqual(report["summary"]["partial_edges"], 1)
        self.assertEqual(report["summary"]["localized_sides"], 3)
        self.assertEqual(report["summary"]["visible_sides"], 3)
        self.assertNotIn("observed_camera_info", report["samples"][0])
        self.assertEqual(report["summary"]["measured_edges"], 0)
        self.assertEqual(report["samples"][0]["alignment"]["status"], "partial")

    def simulate(self, start=0, stop=20):
        # 每次预览只投递一帧。每个姿态第二次停稳后按键，同时让新一帧到达，
        # 写盘必须保存屏幕上已确认的帧。
        active, visited = {}, []
        current = start
        ms = 3000 + start*1000
        frames = []
        ready = False
        attempts = 0
        deadline = time.monotonic()+18

        def subscribe(cls, topic, callback, qos):
            self.assertNotIn(topic, active)
            active[topic] = callback
            if topic.endswith("/camera_info"):
                side = "left" if "_left/" in topic else "right"
                f = 434. if "aligned" in topic else 394.
                callback(NS(header=NS(frame_id=side+"_color",stamp=NS(sec=1,nanosec=0)),
                            width=640,height=480,distortion_model="plumb_bob",
                            k=[f,0,320,0,f,240,0,0,1],d=[0.]*5,p=[f,0,320,0,0,f,240,0,0,0,1,0]))
            else:
                visited.append(topic)
            return topic

        def spin_once(node, timeout_sec):
            nonlocal ms
            if not frames and current < stop:
                n = 5 if getattr(self.args, "recheck", False) else 10
                side = "left" if current < n else "right"
                i = current % n
                x, y = 54 + 56*(i % 5), 82 + 100*(i // 5)
                a, b = messages(side, ms, x, y)
                active[capture.IMAGES[side]](a)
                active[wd.TOPICS[side]](b)
                frames.append(ms)
                ms += 200
            time.sleep(.002)

        def render(side, counts, step, reason, **fields):
            nonlocal ready, attempts
            if fields.get("points") is not None and frames:
                frames.clear()
                ready = not reason
                attempts += 1
            return np.zeros((10, 10, 3), np.uint8)

        def key(delay):
            nonlocal current, ready
            if current == stop:
                return ord("q")
            if ready:
                ready = False
                current += 1
                return ord(" ")
            return -1

        def unsubscribe(topic):
            del active[topic]
            if not active:
                frames.clear()  # 最后一帧随上一只腕的队列一起丢弃

        node = NS(create_subscription=subscribe, destroy_subscription=unsubscribe)
        fake = {"rclpy": NS(ok=lambda: time.monotonic() < deadline, spin_once=spin_once),
                "rclpy.qos": NS(qos_profile_sensor_data=None),
                "sensor_msgs.msg": NS(CompressedImage=object, Image=object, CameraInfo=object)}
        with patch.dict(sys.modules, fake), patch.object(wd.select, "select", return_value=([], [], [])), \
                patch.multiple(cv, namedWindow=lambda *a: None, imshow=lambda *a: None, waitKey=key), \
                patch("depth_preview.render", render), redirect_stdout(StringIO()) as log:
            wd.capture(node, self.args, BOARD)
        self.assertLess(time.monotonic(), deadline, log.getvalue()[-500:])
        self.assertFalse(active)
        self.assertGreaterEqual(attempts, (stop-start)*2)
        self.assertEqual(current, stop)
        return visited

    def test_pause_resume_then_switch_sides_exit_and_verify_without_ros(self):
        left = [capture.IMAGES["left"], wd.TOPICS["left"]]
        right = [capture.IMAGES["right"], wd.TOPICS["right"]]
        self.assertEqual(self.simulate(stop=2), left)
        path = self.root/"depth/left/3200000000.png"
        a, b = messages("left", 3200, 54, 82)
        np.testing.assert_array_equal(cv.imread(str(path)), capture.decode(a))
        np.testing.assert_array_equal(np.load(path.with_suffix(".npy")), wd.decode_depth(b))
        self.assertEqual(self.simulate(start=2), left+right)
        self.assertEqual(self.simulate(start=20), [])
        for side in ("left", "right"):
            saved = sorted((self.root/"depth"/side).glob("*.json"))
            steps = [json.loads(p.read_text())["pose_guide"] for p in saved]
            self.assertEqual([s["number"] for s in steps], list(range(1, 11)))
            self.assertEqual([s["index"] for s in steps], [1, 2, 3, 1, 2, 3, 4, 1, 2, 3])
            self.assertEqual(len({s["instruction"] for s in steps}), 10)
        argv = ["wrist_depth.py", "verify", "wrists", "--centered-gp200",
                "--root", str(self.root), "--out", str(self.root)]
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
            wd.main()
        for side in ("left", "right"):
            report = json.loads((self.root/f"depth_{side}.json").read_text())
            self.assertEqual(report["camera"], side)
            self.assertEqual(report["summary"]["measured_z"], 10)
            self.assertEqual(report["summary"]["measured_edges"], 10)
            self.assertAlmostEqual(report["summary"]["median_image_bias_mm"], 4, delta=.3)
