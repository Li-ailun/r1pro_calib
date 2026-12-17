"""已知相机安装、两处固定板、实机运动链。测试不连接机器人。"""
from pathlib import Path
import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import handeye as he


def rig():
    import wrist_model as wm
    return wm.Arm(he.DEFAULT_URDF, "left")


def synthetic(arm, elastic):
    """用整机 FK 直接生成两个板位的理想观测，独立于待测的分链实现。"""
    import wrist_model as wm
    bot = arm.robot
    pin, model = bot.pin, bot.model
    X = he.transform(Rotation.from_euler("xyz", [.25, -.7, .3]).as_matrix(), [.063, .01, .018])
    rng = np.random.default_rng(4)
    sets, targets = [], []
    for i in range(2):
        Y = he.transform(Rotation.from_rotvec([0, 0, .7*i]).as_matrix(), [.6, -.25*i, .55])
        targets.append(Y)
        C, qs, torso = [], [], []
        for j in range(25):
            q = rng.uniform(-.45, .45, 7) + np.array([-.2, 0., -.1, -1.6, .1, -.15, .1])
            t = np.array([.8, -1.5, -1.23, .19 + i*.13 + .001*np.sin(j)])
            p = pin.neutral(model)
            p[bot.indices["torso"]] = t
            p[bot.indices["left_arm"]] = q
            if elastic:
                idx = model.joints[model.getJointId("left_arm_joint1")].idx_v
                gravity = pin.rnea(model, bot.data, p, np.zeros(model.nv), np.zeros(model.nv))[idx]
                p[bot.indices["left_arm"][0]] -= .0012 * gravity
                p[bot.indices["left_arm"][2]] += .008
            pin.framesForwardKinematics(model, bot.data, p)
            G = bot.data.oMf[model.getFrameId("left_gripper_link")].homogeneous.copy()
            C.append(np.linalg.inv(G @ X) @ Y)
            qs.append(q)
            torso.append(t)
        sets.append(wm.frames(arm, [f"{i}/{j}" for j in range(25)], qs, torso, C))
    return sets, X, targets


class TestModel(unittest.TestCase):
    def test_two_board_poses_share_one_mount_and_recover_camera_to_gripper(self):
        import wrist_model as wm
        arm = rig()
        sets, X, targets = synthetic(arm, False)
        model, refs = wm.fit(arm, [s.take(np.arange(20)) for s in sets], "joint")
        np.testing.assert_allclose(model.X, X, atol=1e-7)
        np.testing.assert_allclose(refs, targets, atol=1e-7)
        np.testing.assert_allclose(model.slope, 0, atol=1e-8)
        np.testing.assert_allclose(model.center, np.mean([s.tau[:20] for s in sets], axis=(0, 1)))

    def test_elastic_model_beats_rigid_on_unseen_frames_and_survives_json(self):
        import wrist_model as wm
        arm = rig()
        sets, _, _ = synthetic(arm, True)
        train = [s.take(np.arange(20)) for s in sets]
        test = [s.take(np.arange(20, 25)) for s in sets]
        rigid, yr = wm.fit(arm, train, "rigid")
        joint, yj = wm.fit(arm, train, "joint")
        saved = json.loads(json.dumps(joint.export(), allow_nan=False))
        frozen = wm.Model.restore(arm, saved)
        self.assertLess(frozen.slope[0], -.0008)
        err = wm.score(arm, frozen, yj, test)
        self.assertLess(err["median"]["deg"], .3*wm.score(arm, rigid, yr, test)["median"]["deg"])
        self.assertEqual(err["count"], 10)
        s = test[0]
        for i in range(len(s.names)):
            prediction = arm.camera_pose(frozen, s.q[i], s.torso[i])
            board = prediction.base_camera @ s.C[i]
            self.assertAlmostEqual(he.error(yj[0], board)["mm"], err["by_image"][s.names[i]]["mm"])
            np.testing.assert_allclose(arm.robot.fk("torso", s.torso[i]) @ prediction.torso_camera,
                                       prediction.base_camera, atol=1e-11)
        self.assertTrue(arm.camera_pose(frozen, np.ones(7)*2, s.torso[0]).outside_training)
        with self.assertRaises(ValueError):
            arm.camera_pose(frozen, np.full(7, np.nan), s.torso[0])
        for key, bad in [("arm", "right"), ("urdf_sha256", "bad"), ("slope_rad_per_nm", [0]*5),
                         ("T_gripper_optical", np.ones((4, 4)).tolist())]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                wm.Model.restore(arm, dict(saved, **{key: bad}))

    def test_single_frame_outlier_cannot_change_frozen_reference_or_pass(self):
        import wrist_model as wm
        arm = rig()
        sets, _, _ = synthetic(arm, False)
        model, refs = wm.fit(arm, [sets[0].take(np.arange(20))], "rigid")
        test = sets[0].take(np.arange(20, 25))
        test.C[-1, 0, 3] += .012
        report = wm.score(arm, model, refs, [test])
        self.assertFalse(report["passed"])
        self.assertEqual(report["passed_count"], 4)
        self.assertAlmostEqual(report["max"]["mm"], 12., places=5)
        self.assertLess(report["median"]["mm"], 1e-6)

    def test_wrong_arm_cannot_fit_left_observations_or_score_against_them(self):
        import wrist_model as wm
        left = rig()
        right = wm.Arm(he.DEFAULT_URDF, "right")
        batches, _, _ = synthetic(left, False)
        with self.assertRaisesRegex(ValueError, "侧别|URDF"):
            wm.fit(right, batches)
