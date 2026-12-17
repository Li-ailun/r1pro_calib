"""独立计算投影真值，覆盖两种 STL、安装方向、单位和采集元数据。"""
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from capture import ARMS, HEAD_TOPICS
import handeye as he
import project_gripper as cad


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf8")
    return path


class GripperTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = p = Path(folder.name)
        self.image = p / "raw.png"
        cv.imwrite(str(self.image), np.zeros((240, 320, 3), np.uint8))
        source = dict(size=[320, 240], topic=HEAD_TOPICS["left"], frame_id="raw_left")
        self.meta = dict(source, joint_topic=ARMS["left"], stamp_ns=10**9, joint_stamp_ns=10**9,
                         q=[.01, .02, .03, .04, .05, .06, .07])
        save(self.image.with_suffix(".json"), self.meta)
        intr = dict(camera="head", model="pinhole", source=source,
                    K=[[200., 0., 160.], [0., 200., 120.], [0., 0., 1.]], D=[0.]*5)
        R = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        torso_head = he.transform(R, [.05, -.1, .2])
        head_gripper = he.transform(np.eye(3), [.01, .02, .98])
        gripper_cad = he.transform(R, [-.01, -.02, .02])
        self.mount = save(p / "mount.json", gripper_cad.tolist())
        urdf = p / "fake.urdf"
        urdf.write_bytes(b"test model")
        self.saved = dict(urdf=str(urdf), urdf_sha256=hashlib.sha256(urdf.read_bytes()).hexdigest(),
                          intrinsics=dict(head=intr), transforms={he.KEYS["head"]: torso_head.tolist()})
        save(p / "extrinsics.json", self.saved)
        robot = patch.object(he, "Robot")
        self.fk = robot.start().return_value.fk
        self.fk.return_value = torso_head @ head_gripper
        self.addCleanup(robot.stop)
        self.mesh = p / "tool.stl"
        self.mesh.write_text("solid tool\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\n"
                             "vertex 100 0 0\nvertex 0 100 0\nendloop\nendfacet\nendsolid tool\n")

    def test_transform_direction_pixels_and_overlay(self):
        points = save(self.root / "points.json", dict(xyz=[[0, 0, 0], [100, 0, 0], [0, 100, 0]],
                                                     uv=[[163, 124], [163, 144], [143, 124]]))
        report = cad.run(self.image, "left", self.mesh, "mm", self.root,
                         mount=self.mount, landmarks=points)
        self.assertEqual(self.fk.call_args.args[0], "left_arm")
        np.testing.assert_allclose(self.fk.call_args.args[1], self.meta["q"])
        np.testing.assert_allclose(report["landmarks"]["projected_uv"],
                                   [[160, 120], [160, 140], [140, 120]])
        self.assertAlmostEqual(report["landmarks"]["rms_px"], 5.)
        out = self.root / "cad/left/raw.png"
        self.assertTrue(out.with_suffix(".json").is_file())
        np.testing.assert_array_equal(cv.imread(str(out))[120, 150], [0, 255, 255])
        self.assertFalse(cv.imread(str(self.image)).any())

    def test_binary_solid_header_and_explicit_aligned_right(self):
        data = b"solid".ljust(80) + struct.pack("<I12fH", 1, 0, 0, 1, 0, 0, 0, .1, 0, 0, 0, .1, 0, 0)
        self.mesh.write_bytes(data)
        save(self.image.with_suffix(".json"), dict(self.meta, joint_topic=ARMS["right"]))
        result = cad.run(self.image, "right", self.mesh, "m", self.root, aligned=True)
        self.assertEqual(self.fk.call_args.args[0], "right_arm")
        np.testing.assert_allclose(result["T_gripper_link_cad"], np.eye(4))
        self.assertEqual(result["triangles"], 1)
        self.mesh.write_bytes(data[:-1])
        with self.assertRaisesRegex(ValueError, "STL"):
            cad.load_stl(self.mesh)

    def test_source_feedback_and_model_checks_before_fk(self):
        for change in (dict(topic=HEAD_TOPICS["right"]), dict(frame_id="other"),
                       dict(joint_topic=ARMS["right"]), dict(q=[.1]*6),
                       dict(joint_stamp_ns=1_021_000_000), dict(stamp_ns=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                cad.camera_pose(self.saved, dict(self.meta, **change), "left", [320, 240])
        self.saved["urdf_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "URDF"):
            cad.camera_pose(self.saved, self.meta, "left", [320, 240])
        self.fk.assert_not_called()

    def test_reject_implicit_alignment_reflection_and_behind_camera(self):
        with self.assertRaisesRegex(ValueError, "mount"):
            cad.run(self.image, "left", self.mesh, "mm", self.root)
        with self.assertRaisesRegex(ValueError, "刚体"):
            cad.rigid(np.diag([1., 1., -1., 1.]))
        with self.assertRaisesRegex(ValueError, "深度"):
            cad.project(np.array([[0., 0., -1.]]), np.eye(4), self.saved["intrinsics"]["head"])
