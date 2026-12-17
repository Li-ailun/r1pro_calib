"""Recompute held-out pose consistency on the published Team-Robo R1 data.

No ROS, no robot control, no original images. See README.md for provenance.
"""
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation


HERE = Path(__file__).resolve().parent
METHODS = {
    "Tsai": cv2.CALIB_HAND_EYE_TSAI,
    "Park1994": cv2.CALIB_HAND_EYE_PARK,
    "Horaud1995": cv2.CALIB_HAND_EYE_HORAUD,
    "Andreff": cv2.CALIB_HAND_EYE_ANDREFF,
    "Daniilidis1998": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def read_camera(name):
    root = HERE / "team_robo_r1" / name
    report = json.loads((root / "validation.json").read_text())
    raw = (root / "samples.yaml").read_bytes()
    if hashlib.sha256(raw).hexdigest() != report["samples_sha256"]:
        raise ValueError(f"{name}: samples SHA-256 differs from published report")
    samples = yaml.safe_load(raw)
    if len(samples) != report["sample_count"]:
        raise ValueError(f"{name}: mismatched sample count")

    def pairs(rows, robot_key, board_key):
        robot = np.stack([np.reshape(s[robot_key], (4, 4)) for s in rows])
        board = np.stack([np.reshape(s[board_key], (4, 4)) for s in rows])
        # Stationary head sees a board carried by the tool. Express the
        # stationary robot base in tool coordinates for this geometry.
        if name == "head_d455":
            robot = np.linalg.inv(robot)
        return robot, board

    train = pairs(samples, "effector_wrt_world", "object_wrt_sensor")
    unseen = pairs(report["validation_poses"], "base_T_eef", "camera_body_T_board")
    return train, unseen, report["held_out_summary"]


def fit(robot, board, method):
    def inputs(poses):
        return list(poses[:, :3, :3].copy()), list(poses[:, :3, 3].copy())

    R, t = cv2.calibrateHandEye(*inputs(robot), *inputs(board), method=method)
    X = np.eye(4)
    X[:3, :3], X[:3, 3] = R, t.ravel()
    if not np.isfinite(X).all() or abs(np.linalg.det(R) - 1) > 1e-5:
        raise ValueError("Invalid hand-eye solution")
    return X


def stats(poses, t_ref, R_ref):
    mm = np.linalg.norm(poses[:, :3, 3] - t_ref, axis=1) * 1000
    deg = np.rad2deg((R_ref.inv() * Rotation.from_matrix(poses[:, :3, :3])).magnitude())
    return dict(translation_rms_mm=np.sqrt(np.mean(mm**2)), translation_max_mm=mm.max(),
                rotation_rms_deg=np.sqrt(np.mean(deg**2)), rotation_max_deg=deg.max())


def compare(name):
    (A, B), (test_A, test_B), published = read_camera(name)
    for method, flag in METHODS.items():
        X = fit(A, B, flag)
        # Wrist: board in arm base. Head: board in tool. Use the training
        # reference even for the unseen poses, never recenter on the test set.
        poses = A @ X @ B
        ref = poses[:, :3, 3].mean(axis=0), Rotation.from_matrix(poses[:, :3, :3]).mean()
        train = stats(poses, *ref)
        test = stats(test_A @ X @ test_B, *ref)
        diffs = [abs(test[k] - published[method][k]) for k in test] if method in published else []
        yield dict(camera=name, method=method, train_count=len(A), heldout_count=len(test_A),
                   **{"train_" + k: v for k, v in train.items()},
                   **{"heldout_" + k: v for k, v in test.items()},
                   published_match_1e_3=max(diffs) < 1e-3 if diffs else "not_reported")


if __name__ == "__main__":
    print("OpenCV", cv2.__version__)
    rows = [row for name in ("head_d455", "left_d405", "right_d405") for row in compare(name)]
    with (HERE / "comparison.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("camera     method           train RMS mm   test RMS mm   test max mm   test max deg   vs published")
    for row in rows:
        print("{camera:11}{method:18}{train_translation_rms_mm:9.3f}{heldout_translation_rms_mm:14.3f}"
              "{heldout_translation_max_mm:14.3f}{heldout_rotation_max_deg:15.3f}   {published_match_1e_3}".format(**row))
    if any(r["published_match_1e_3"] is False for r in rows):
        raise SystemExit("Differences from published metrics > tolerance, check versions and data.")
