"""GP200 引导在保存、断点续采时应使用同一套手臂与躯干约束。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

import cv2 as cv
import numpy as np

import capture
import target
from workflow import GP200, sample_dir

BOARD = target.load_board(GP200)


def header(ms):
    return NS(stamp=NS(sec=ms // 1000, nanosec=ms % 1000 * capture.MS), frame_id="wrist_color")


def feedback(ms, group, q):
    return [NS(header=header(t), name=[group], position=q) for t in range(ms-300, ms+101, 10)]


class WristGuideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gray = np.full((480, 640), 255, np.uint8)
        gray[90:270, 100:340] = 255*np.kron(np.indices((9, 12)).sum(0)%2, np.ones((20,20)))
        cls.image = cv.cvtColor(gray,cv.COLOR_GRAY2BGR)
        cls.xyz, cls.uv = target.detect(gray, BOARD)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.start()

    def start(self, side="left"):
        from wrist_handeye import Guide
        self.side = side
        self.guide = Guide(self.root, side, capture.IMAGES[side], BOARD, True)

    def show(self, ms, i=0, q=None, torso=0., fail=None):
        dx,dy = (i%5)*24,(i//5)*25
        f = capture.Frame(NS(header=header(ms)), np.roll(self.image,(dy,dx),axis=(0,1)),
                          self.xyz, self.uv + np.float32([dx,dy]))
        if q is None:
            q = [0.]*6+[i*.02]
        histories = {self.side:feedback(ms,self.side+"_arm",q),
                     "torso":feedback(ms,"torso",[0.,0.,torso,0.])}
        if fail:
            fail(histories)
        self.guide.observe(f, histories)
        return f, [120+dx,110+dy]

    def pose(self, i=0, **kw):
        self.show(3000+i*1000,i,**kw)
        return self.show(3200+i*1000,i,**kw)

    def record(self, i, **kw):
        f, origin = self.pose(i,**kw)
        g = self.guide
        self.assertFalse(g.reason)
        m = g.metadata(f,origin)
        g.committed()
        return m

    def test_both_feedback_windows_required_with_correct_side_and_no_motion(self):
        for bad in (lambda h:h['left'].clear(),lambda h:h['torso'].clear(),
                    lambda h:setattr(h['left'][1],'name',['right_arm']),
                    lambda h:setattr(h['left'][12],'position',[.01]*7),
                    lambda h:setattr(h['torso'][12],'position',[.01]*4)):
            f, origin = self.pose(fail=bad)
            with self.assertRaises(ValueError):
                self.guide.metadata(f,origin)
        self.assertEqual(self.guide.count,0)
        self.start('right')
        m = self.record(0)
        self.assertEqual((len(m['q']),len(m['torso']['q'])),(7,4))
        self.assertEqual(m["joint_topic"],capture.ARMS['right'])
        self.assertEqual(m["torso"]["joint_topic"],capture.TORSO)
        self.assertEqual(m["joint_stamp_ns"],m["stamp_ns"])
        self.assertEqual(self.guide.stats["train"],1)

    def test_stale_click_origin_and_duplicate_checks(self):
        f,origin=self.show(3000)
        with self.assertRaises(ValueError):
            self.guide.metadata(f,origin)
        fresh,_ = self.show(3200)
        with self.assertRaises(ValueError):
            self.guide.metadata(f,origin)
        self.guide.metadata(fresh,origin)
        self.guide.committed()
        self.pose(0,q=[.1]*7)
        self.assertIn("重复",self.guide.reason)
        self.pose(1,q=[0.]*7)
        self.assertIn("重复",self.guide.reason)
        f,origin=self.pose(2)
        self.assertFalse(self.guide.reason)
        for bad in (None,[0,0],[368,110],[368,250],[168,250]):
            with self.assertRaises(ValueError):
                self.guide.metadata(f,bad)
        self.guide.metadata(f,origin)
        self.guide.committed()
        self.assertEqual(self.guide.count,2)

    def test_torso_gate_checks_entire_group_not_just_delta_from_first(self):
        self.record(0)
        self.record(1,torso=.002)
        f,origin=self.pose(2,torso=-.002)
        self.assertAlmostEqual(self.guide.stats["torso_drift_rad"],.004)
        self.assertIn("躯干", self.guide.reason)
        with self.assertRaises(ValueError):
            self.guide.metadata(f,origin)

    def test_single_axis_stays_in_train_prospective_score_and_holdout_isolation(self):
        g = self.guide
        for i in range(20):
            self.record(i,q=[0.]*6+[(i-10)*.04])
        self.assertEqual(g.split,'train')
        self.assertAlmostEqual(g.stats['spread_deg'],0,places=5)
        for i in (20,21):
            f,origin=self.pose(i,q=[0.]*5+[.27 if i==20 else -.27,0.])
            forecast=g.stats['projected_deg']
            self.assertGreater(forecast,g.stats['spread_deg'])
            self.assertEqual(g.metadata(f,origin)['split'],'train')
            g.committed()
            self.assertAlmostEqual(g.stats['spread_deg'],forecast)
        self.assertEqual(g.split,'valid')
        self.assertEqual(g.count,0)
        for i in range(22,27):
            m=self.record(i,q=[0.]*4+[i*.012,.06,0.])
            self.assertEqual(m["pose_guide"]["number"],i-21)
            self.assertEqual(m["split"],'valid')
            self.assertAlmostEqual(g.stats['spread_deg'],forecast)
        self.assertTrue(g.complete)

    def test_resume_rejects_mismatched_arm_and_bad_pairs(self):
        meta=self.record(0)
        meta.update(stage="handeye",camera="left",board=BOARD,topic=capture.IMAGES["left"],
                    width=640,height=480,corners=88)
        folder=sample_dir(self.root,'handeye','left')
        folder.mkdir(parents=True)
        path=folder/f"{meta['stamp_ns']}.png"
        cv.imwrite(str(path),self.image)
        with self.assertRaises(ValueError):
            self.start()
        path.with_suffix('.json').write_text(json.dumps(meta))
        self.start()
        self.assertEqual(self.guide.count,1)
        self.pose(1,torso=.004)
        self.assertIn("躯干", self.guide.reason)
        for bad in [dict(joint_topic=capture.ARMS['right']),dict(q=[0]*6),
                    dict(joint_stamp_ns=meta['stamp_ns']+21*capture.MS),dict(origin_uv=None)]:
            path.with_suffix('.json').write_text(json.dumps(dict(meta,**bad)))
            with self.assertRaises(ValueError):
                self.start()

    def test_centered_gp200_tilt_is_a_new_view_but_identical_pixels_stay_blocked(self):
        # 40 cm 处始终看向板心，改变观察角 10° 只会让角点移动约 1.6 px。
        import handeye
        import lens
        from scipy.spatial.transform import Rotation
        from capture_stereo import is_duplicate
        xyz=self.xyz - self.xyz.mean(axis=0)
        intr=dict(model='pinhole',K=[[395,0,320],[0,395,240],[0,0,1]], D=[0.]*5)
        def cam(angle):
            return handeye.transform(Rotation.from_euler('y',angle,degrees=True).as_matrix(),[0.,0.,.4])
        a,b=cam(0),cam(10)
        uv1,uv2=[lens.project(xyz,c,intr) for c in (a,b)]
        self.assertTrue(is_duplicate(uv1,uv2,BOARD))
        g1,g2=np.linalg.inv(a),np.linalg.inv(b)
        self.assertFalse(handeye.wrist_view_duplicate(uv1,uv2,BOARD,g1,g2))
        self.assertTrue(handeye.wrist_view_duplicate(uv1,uv2,BOARD,g1,g1))
        self.assertTrue(handeye.wrist_view_duplicate(uv1,uv1[::-1]+.1,BOARD,g1,g2))
