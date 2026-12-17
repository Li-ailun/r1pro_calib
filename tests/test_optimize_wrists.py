import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from tests.test_wrist_model import rig, synthetic


class TestAudit(unittest.TestCase):
    def setUp(self):
        self.arm = rig()
        groups, self.X, _ = synthetic(self.arm, False)
        self.train = [g.take(np.arange(20)) for g in groups]
        self.valid = [g.take(np.arange(20, 25)) for g in groups]

    def test_cross_round_and_pooled_folds_keep_each_image_once(self):
        import optimize_wrists as ow
        self.train[1] = self.train[1].take(np.arange(17))
        result = ow.experiment(self.arm, self.train, self.valid, "joint")
        for k in ("folds", "transfer_folds"):
            self.assertEqual(result[k]["passed_count"], 37)
            self.assertEqual(set(result[k]["by_image"]), set(self.train[0].names + self.train[1].names))
        self.assertEqual(result["transfer_valid"]["passed_count"], 10)
        np.testing.assert_allclose(result["model"]["T_gripper_optical"], self.X, atol=1e-6)

    def test_held_mismatch_does_not_change_model_or_reestimate_board(self):
        import optimize_wrists as ow
        first = ow.experiment(self.arm, self.train, self.valid, "rigid")
        self.valid[1].C[0, 0, 3] += .05
        other = ow.experiment(self.arm, self.train, self.valid, "rigid")
        for k in ("model", "T_base_boards", "folds", "transfer_folds"):
            self.assertEqual(first[k], other[k])
        for k in ("validation", "transfer_valid"):
            self.assertEqual(other[k]["passed_count"], 9)
            self.assertAlmostEqual(other[k]["max"]["mm"], 50., places=4)
        restored = json.loads(json.dumps(other, allow_nan=False))
        replay = ow.replay(self.arm, restored, self.valid)
        self.assertEqual(replay["passed_count"], 9)
        restored["T_base_boards"][0][0][3] += .01
        with self.assertRaises(ValueError):
            ow.replay(self.arm, restored, self.valid)

    def test_missing_round_and_reused_data_are_rejected(self):
        import optimize_wrists as ow
        with self.assertRaises(ValueError):
            ow.experiment(self.arm, self.train[:1], self.valid[:1], "rigid")
        with self.assertRaises(ValueError):
            ow.experiment(self.arm, self.train, self.train, "rigid")

    def test_reversed_origin_in_train_fails_loudly(self):
        import wrist_model as wm
        self.train[1].C[0, :, :2] *= -1.
        with self.assertRaisesRegex(ValueError, "原点|翻转|方向"):
            wm.fit(self.arm, self.train)

    def test_integrity_binds_png_and_record(self):
        import optimize_wrists as ow
        with TemporaryDirectory() as d:
            root = Path(d)
            path = root / "handeye/train/left"
            path.mkdir(parents=True)
            valid = root / "handeye/valid/left"
            valid.mkdir(parents=True)
            (path / "1.json").write_text("{}")
            (path / "1.png").write_bytes(b"abc")
            before = ow.digest_inputs(root, "left")
            (path / "1.png").write_bytes(b"abcd")
            self.assertNotEqual(before, ow.digest_inputs(root, "left"))
            (path / "1.png").write_bytes(b"abc")
            (path / "1.json").write_text("[]")
            self.assertNotEqual(before, ow.digest_inputs(root, "left"))
            (path / "1.json").write_text("{}")
            (valid / "2.png").write_bytes(b"test")
            self.assertNotEqual(before, ow.digest_inputs(root, "left"))

    def test_frozen_check_estimates_new_board_only_from_reference_frames(self):
        import optimize_wrists as ow
        import wrist_model as wm
        model, _ = wm.fit(self.arm, [self.train[0]], "joint")
        before = model.export()
        ref, test = self.train[1], self.valid[1]
        # 同一轮的板原点平移 30 mm，验证最后一张另有 8 mm 偏移。
        for f in (ref, test):
            f.C[:, :3, 3] += f.C[:, :3, 0] * .03
        test.C[-1, 0, 3] += .008
        result = ow.frozen_check(self.arm, before, ref, test)
        self.assertEqual(result["passed_count"], 4)
        self.assertAlmostEqual(result["max"]["mm"], 8., places=5)
        self.assertLess(result["median"]["mm"], 1e-5)
        self.assertEqual(model.export(), before)
        with self.assertRaises(ValueError):
            ow.frozen_check(self.arm, before, ref, ref)
