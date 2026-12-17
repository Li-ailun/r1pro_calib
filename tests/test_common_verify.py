"""共板验收只读测试。合成图像、模拟关节反馈，不连接机器人。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

import capture
import common_session as cs
import common_verify as verify
from tests.test_wrist_preview import message
from workflow import sample_dir


def feedback(t, q):
    return [NS(header=NS(stamp=NS(sec=i//1000, nanosec=i%1000*capture.MS)),
               name=[], position=q) for i in range(t-280, t+81, 20)]


def frame(camera, t, x=50):
    msg = message(t, x=x)
    msg.header.frame_id = cs.intrinsic(camera)['source']['frame_id']
    if camera.startswith('head'):
        img = np.full((1080, 1920, 3), 244, np.uint8)
        img[300:780, 600:1240] = capture.decode(msg)
        msg.data = cv.imencode('.png', img)[1]
    return capture.prepare_frame(msg, 'head' if camera.startswith('head') else camera, cs.BOARD)


def ready(guide, t, q=None, torso=None, x=50):
    f = frame(guide.camera, t, x)
    for stamp in (t-200, t):
        f.msg.header.stamp = NS(sec=stamp//1000, nanosec=stamp%1000*capture.MS)
        h = feedback(stamp, torso or [0.]*4)
        if q is not None:
            h = {'torso': h, guide.camera: feedback(stamp, q)}
        guide.observe(f, h)
    return f


def saved(guide, f):
    meta = guide.metadata(f, f.points[0].tolist())
    folder = sample_dir(guide.session.root / guide.site, 'verify', guide.camera)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (str(meta['stamp_ns'])+'.png')
    cv.imwrite(str(path), f.image)
    path.with_suffix('.json').write_text(json.dumps(meta))
    guide.committed()
    return path


class CommonTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.session = cs.Session(self.root)
        self.addCleanup(cv.setNumThreads, cv.getNumThreads())
        cv.setNumThreads(3)

    def test_confirmation_repeated_head_and_resume(self):
        g = cs.Guide(self.session, 'left', 'head', True, confirm=True)
        f = ready(g, 1000)
        x, y = np.rint((f.points[0]+.5)*.5-.5+[0,60]).astype(int)
        self.assertEqual(g.point(f, x+5, y), f.points[0].tolist())
        self.assertIsNone(g.point(f, x+10, y))
        self.assertTrue(g.reason)
        with self.assertRaises(ValueError):
            g.metadata(f, f.points[0].tolist())
        g.confirm_site()
        f = ready(g, 2000)
        self.assertFalse(g.reason)
        with self.assertRaises(ValueError):
            g.metadata(f, [0, 0])
        file = saved(g, f)
        ready(g, 2300)
        self.assertTrue(g.reason)
        ready(g, 3100, torso=[.01, 0., 0., 0.])
        self.assertIn("躯干", g.reason)
        ready(g, 4100, x=100)
        self.assertTrue(g.reason)
        for ts in (5200, 6200):
            f = ready(g, ts)
            self.assertFalse(g.reason)
            saved(g, f)
        self.assertTrue(g.complete)
        self.assertEqual(next(cs.Session(self.root).remaining()), ('left', 'head_right'))
        with self.assertRaisesRegex(ValueError, '未完成'):
            verify.verify(self.root)
        file.with_suffix('.json').unlink()
        with self.assertRaisesRegex(ValueError, '配对'):
            cs.Session(self.root)

    def test_wrist_sync_duplicate_and_board_origin(self):
        g = cs.Guide(self.session, 'right', 'left', True, confirm=False)
        q = [0.]*7
        f = ready(g, 1000, q)
        self.assertFalse(g.reason)
        saved(g, f)
        ready(g, 2000, q)
        self.assertIn("重复", g.reason)
        f = ready(g, 3100, [.2]+q[1:], x=100)
        self.assertFalse(g.reason)
        with self.assertRaisesRegex(ValueError, '原点'):
            g.metadata(f, f.points[-1].tolist())
        with self.assertRaisesRegex(ValueError, '原点'):
            g.metadata(f, f.points[10].tolist())
        m = g.metadata(f, f.points[0].tolist())
        self.assertEqual(m['joint_topic'], capture.ARMS['left'])
        self.assertEqual(m['torso']['joint_stamp_ns'], 3100*capture.MS)
        self.assertEqual(m['site'], 'right')
        self.assertEqual(m['index'], 2)

    def test_replay_rejects_changed_pack_or_damaged_record(self):
        g = cs.Guide(self.session, 'left', 'head', True, confirm=False)
        path = saved(g, ready(g, 2000)).with_suffix('.json')
        meta = json.loads(path.read_text())
        for key, value in [('pack_sha256','other'),('camera','right'), ('index',2),
                           ('torso',dict(meta['torso'], joint_stamp_ns=1)), ('width', 640)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                path.write_text(json.dumps(dict(meta, **{key:value})))
                cs.Session(self.root)
        path.write_text(json.dumps(meta))
        cv.imwrite(str(path.with_suffix('.png')), frame('head', 4000, x=130).image)
        with self.assertRaisesRegex(ValueError, "图像内容"):
            cs.Session(self.root)

    def test_new_site_still_showing_previous_board(self):
        g = cs.Guide(self.session, 'left', 'head', True, confirm=False)
        saved(g, ready(g, 1000))
        other = cs.Guide(self.session, 'center', 'head', True, confirm=False)
        ready(other, 5000)
        self.assertIn("板位", other.reason)
        ready(other, 6000, x=120)
        self.assertFalse(other.reason)

    def test_all_sites_both_models_same_observation_reference_and_no_culling(self):
        # 用冻结的 joint 合成理想观测。板位相差 200 mm，不能跨板位合并参考。
        models = {k: cs.rc.Cameras(k) for k in ('rigid','joint')}
        sites = {}
        for s, site in enumerate(cs.SITES):
            rows = sites[site] = []
            for c, (cam, n) in enumerate(cs.COUNTS.items()):
                for i in range(n):
                    t = [0.4,-1.2,-1.2,0.]
                    q = [0.,0.,0.,-1.5,.2,.15*i,-.1] if c >= 2 else None
                    X = models['joint'].pose(cs.NAMES[cam], t, q).torso_camera
                    T = np.eye(4)
                    T[:3,3] = [.41, .2*s, .07]
                    if site == 'center' and cam == 'left' and i == 4:
                        T[1,3] += .010
                    stamp = (s*100+c*10+i+1)*10**9
                    m = dict(camera=cam,index=i+1,stamp_ns=stamp,torso=dict(q=t,joint_stamp_ns=stamp),
                             q=q, joint_stamp_ns=stamp if q else None)
                    rows.append((m, np.linalg.inv(X)@T, .12))
        report = verify.compare(sites, self.session.digest, models)
        joint = report['overall']['joint']
        self.assertEqual(joint['left_vs_head']['passed_count'], 14)
        self.assertAlmostEqual(joint['left_vs_head']['max']['mm'], 10.)
        self.assertFalse(joint['left_vs_head']['passed'])
        self.assertEqual(joint['right_vs_head']['count'], 15)
        self.assertTrue(joint['right_vs_head']['passed'])
        self.assertEqual(joint['head_repeatability'], report['overall']['rigid']['head_repeatability'])
        self.assertGreater(report['overall']['rigid']['right_vs_head']['max']['mm'], .01)
        self.assertEqual(len(joint['right_vs_left']['by_image']), 15)
        self.assertTrue(all('/right/' in k for k in joint['right_vs_left']['by_image']))
        row = report['sites']['center']['poses']['joint'][10]
        np.testing.assert_allclose(row['delta_mm'], [0.,10.,0.], atol=1e-6)
        self.assertTrue(row['outside_training'])
        verify.write_report(self.root, report)
        self.assertEqual(json.loads((self.root/'comparison.json').read_text()), report)
        self.assertIn('joint', (self.root/'comparison.html').read_text())

    def test_full_48_click_capture_then_offline_replay(self):
        """用模拟时钟和 ROS 回调走真实采集循环及 PNG→PnP→HTML，不需要桌面。"""
        from concurrent.futures import Future
        from contextlib import redirect_stdout
        from io import StringIO
        import sys
        import os
        from copy import copy

        topics, image_cache, log = {}, {}, StringIO()
        ui = NS(time=10_000, step=0, state=None, mouse=None, confirmations=0, clicks=0)
        def subscribe(cls, topic, cb, qos):
            self.assertNotIn(topic, topics)
            topics[topic] = cb
            return topic

        def spin(node, timeout_sec):
            ui.time += 600
            ui.step += 1
            self.assertLess(ui.step, 350, log.getvalue()[-500:])
            s = ui.state
            cam, site = s['camera'], s['site']
            src = cs.intrinsic(cam)['source']
            wrist = cam in capture.ARMS
            i = s['counts'][cam]
            key = (cam, i if wrist else site)
            if key not in image_cache:
                x = 40 + 45 * (i if wrist else list(cs.SITES).index(site))
                image_cache[key] = frame(cam, ui.time, x)
            f = copy(image_cache[key])
            f.msg = NS(header=NS(stamp=NS(sec=ui.time//1000,nanosec=ui.time%1000*capture.MS),
                                 frame_id=src['frame_id']), prepared=f)
            topics[src['topic']](f.msg)
            for msg in feedback(ui.time, [.4,-1.2,-1.2,0.]):
                topics[capture.TORSO](msg)
            if wrist:
                for msg in feedback(ui.time,[0.,0.,0.,-1.5,.2,.15*i,-.1]):
                    topics[capture.ARMS[cam]](msg)

        def render(state):
            ui.state = state
            return np.zeros((8, 8, 3), np.uint8)

        def key(delay):
            s = ui.state
            if s['confirm']:
                ui.confirmations += 1
                return 13
            if not s['reason'] and s['frame'] is not None:
                f = s['frame']
                x0, y0, w, h, scale = cs.panel._viewport(f)
                x, y = np.rint((f.points[0]+.5)*scale-.5+[x0,y0]).astype(int)
                # 在黄圈内靠近边缘，自动吸附到同一个原图亚像素角点。
                ui.mouse(cv.EVENT_LBUTTONDOWN, x+5, y, 0, None)
                ui.clicks += 1
            return -1

        class Worker:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def submit(self, func, msg, sensor, board):
                job = Future()
                job.set_result(msg.prepared)
                return job

        node = NS(create_subscription=subscribe, destroy_subscription=topics.pop, destroy_node=lambda:None)
        ros = NS(init=lambda args:None, create_node=lambda *a,**k:node, spin_once=spin, ok=lambda:True,
                 shutdown=lambda:None)
        modules = {"rclpy": ros, "rclpy.qos": NS(qos_profile_sensor_data=None),
                   "sensor_msgs.msg": NS(CompressedImage=object, JointState=object)}
        clock = NS(monotonic=lambda:ui.time/1000, monotonic_ns=lambda:ui.time*capture.MS)
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {"DISPLAY":":mock"}), \
                patch.object(capture, "ThreadPoolExecutor", lambda **kw:Worker()), \
                patch.object(capture, 'time', clock), patch.object(cs.panel, 'render', render), \
                patch.object(capture.select, 'select', return_value=([],[],[])), \
                patch.multiple(cv, namedWindow=lambda *a:None, imshow=lambda *a:None, waitKey=key,
                               setMouseCallback=lambda title,cb:setattr(ui,'mouse',cb),
                               getWindowProperty=lambda *a:-1., destroyAllWindows=lambda:None), redirect_stdout(log):
            self.assertTrue(verify.run_capture(self.root, True))
        self.assertEqual((ui.confirmations, ui.clicks), (3, 48))
        self.assertFalse(topics)
        with redirect_stdout(log), patch.object(verify.lens,'pose',wraps=verify.lens.pose) as pnp:
            self.assertTrue(verify.run_capture(self.root, True))
            report = verify.verify(self.root)
            self.assertEqual(pnp.call_count, 48)
        self.assertEqual(len(list(self.root.rglob('*.png'))),48)
        for site in cs.SITES:
            block = report['sites'][site]
            self.assertEqual(len(block['poses']['joint']),16)
            self.assertEqual(block['poses']['joint'][0], block['poses']['rigid'][0])
            self.assertIsNone(block['poses']['joint'][0]['arm_ms'])
            self.assertEqual(block['poses']['joint'][-1]['arm_ms'],0.)
        self.assertTrue((self.root/'comparison.html').is_file())
