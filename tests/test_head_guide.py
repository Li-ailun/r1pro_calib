"""从实测关节顺序、真实图像检测一路检查手眼引导及错误恢复。"""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

import capture
import target
from workflow import GP600, sample_dir

BOARD = target.load_board(GP600)
TOPIC = capture.IMAGES["head"]


def header(ms):
    return NS(stamp=NS(sec=ms//1000, nanosec=(ms%1000)*10**6), frame_id="")


def joints(ms, q):
    return [NS(header=header(t), position=q, name=["torso"]) for t in range(ms-300, ms+101, 10)]


class HeadGuideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = np.full((1080, 1920), 255, np.uint8)
        raw[200:650, 400:1000] = np.kron(np.indices((9, 12)).sum(0)%2, np.ones((50, 50)))*255
        cls.xyz, cls.uv = target.detect(raw, BOARD)
        cls.img = cv.cvtColor(raw, cv.COLOR_GRAY2BGR)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        import head_guide
        self.head = head_guide
        self.guide = self.head.Guide(self.root, TOPIC, BOARD, True)

    def show(self, ms, q=(0.,0.,0.,0.), shift=0, history=None):
        f = capture.Frame(NS(header=header(ms)), np.roll(self.img,shift,axis=1),
                          self.xyz, self.uv + np.float32([shift,0]))
        self.guide.observe(f, joints(ms,q) if history is None else history)
        return f

    def prime(self):
        self.show(3000)
        f = self.show(3200)
        self.assertEqual(self.guide.reason, "")
        return f

    def test_exposure_motion_missing_history_and_stale_click_never_record(self):
        g = self.guide
        bad = joints(3200,[0]*4)
        bad[14].position = [.01,0,0,0]
        for ms, history in [(3000, []), (3200, bad)]:
            frame = self.show(ms, history=history)
            with self.assertRaises(ValueError):
                g.metadata(frame, [450,250])
        old = self.prime()
        self.show(3380)
        with self.assertRaises(ValueError):
            g.metadata(old, [450,250])
        self.assertEqual(g.count,0)

    def test_first_pose_marks_physical_origin_and_reports_relative_joint_deltas(self):
        g = self.guide
        f = self.prime()
        for point in (None,[500,250],[1700,1000]):
            with self.assertRaises(ValueError):
                g.metadata(f, point)
        meta = g.metadata(f, [450,250])
        self.assertEqual(meta['torso']['joint_stamp_ns'],3200000000)
        self.assertEqual(meta['pose_guide']['number'],1)
        g.committed()
        q = np.deg2rad([10.,-7.,-2.,-8.])
        self.show(4000,q,60)
        f = self.show(4200,q,60)
        self.assertAlmostEqual(g.stats['pitch_deg'],5)
        self.assertAlmostEqual(g.stats['yaw_deg'],-8)
        self.assertAlmostEqual(g.stats['height_mm'],400*(np.cos(np.deg2rad(10))-1)+
                               300*(np.cos(np.deg2rad(3))-1)+99.62*(np.cos(np.deg2rad(5))-1))
        for wrong in ([1010,600],[510,600],[1010,250]):
            with self.assertRaises(ValueError):
                g.metadata(f, wrong)
        self.assertEqual(g.metadata(f, [510,250])['pose_guide']['number'],2)
        g.committed()
        self.assertEqual(g.count,2)

    def test_reject_repeated_joints_or_board_view_and_unsettled_corners(self):
        g = self.guide
        g.metadata(self.prime(), [450,250])
        g.committed()
        for q,offset in (([0]*4,100),([0,0,.2,0],0)):
            self.show(4000,q,offset)
            f=self.show(4200,q,offset)
            with self.assertRaises(ValueError):
                g.metadata(f, [450+offset,250])
        self.show(4600,[0,.2,0,0],120)
        f=self.show(4800,[0,.2,0,0],135)
        with self.assertRaises(ValueError):
            g.metadata(f,[585,250])
        self.assertEqual(g.count,1)

    def test_twenty_single_axis_views_stay_in_training_until_another_axis_is_covered(self):
        g = self.guide
        poses = [[0, 0, 0, np.deg2rad(i-10)] for i in range(20)]
        for i, q in enumerate(poses + [[0, .3, 0, 0], [0, -.3, 0, 0]]):
            x = i * 35
            self.show(3000+i*1000, q, x)
            frame = self.show(3200+i*1000, q, x)
            meta = g.metadata(frame, [450+x, 250])
            self.assertEqual(meta["split"], "train")
            g.committed()
            if i == 19:
                self.assertEqual(g.split, "train")
                self.assertIn("补拍", g.step()["title"])
        self.assertEqual(g.split, "valid")
        self.assertEqual(g.step()["number"], 1)
        self.assertEqual(g.stats["train"], 22)

    def test_unpaired_image_does_not_advance_resume(self):
        folder=sample_dir(self.root,'handeye','head')
        folder.mkdir(exist_ok=True,parents=True)
        cv.imwrite(str(folder/'3200000000.png'),self.img)
        with self.assertRaises(ValueError):
            self.head.Guide(self.root, TOPIC, BOARD, True)

    def test_step_boundaries_and_extra_training(self):
        current = self.head.current
        for n,group,index in [(0,1,1),(4,1,5),(5,2,1),(10,3,1),(15,3,6),(16,4,1),(19,4,4)]:
            s=current("train",n)
            self.assertEqual((s["group"],s["index"],s["number"],s["total"]),(group,index,n+1,20))
        self.assertEqual(current("valid",4)["total"],5)
        self.assertIn("补",current("train",20)['title'])


class HeadCommandTest(unittest.TestCase):
    def test_guided_cannot_be_used_on_the_wrong_stage(self):
        for cmd in ["intrinsics head --preview", "handeye head_right --preview",
                    "handeye head --split valid --preview","handeye head"]:
            with patch.object(sys,"argv",["capture.py",*cmd.split(),"--guided"]), redirect_stderr(StringIO()) as err:
                with self.assertRaises(SystemExit):
                    capture.main()
                self.assertIn("handeye head",err.getvalue())
