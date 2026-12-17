"""两次腕部手眼采集的离线复核。只输出比较统计，不发布命令，不导出修正参数。"""
from pathlib import Path
import hashlib
import json
import sys

import cv2 as cv
import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
import handeye as he
import lens
import mounts
import vision

TRAIN = np.arange(20)
VALID = np.arange(20, 25)
MODELS = ("pose", "bias", "grav", "bias_grav")
LIMIT = np.array([mounts.MAX_MM, mounts.MAX_DEG])


def read(path):
    return json.loads(path.read_text())


def stats(errors):
    return dict(n=len(errors), passed_count=int(np.all(errors <= LIMIT, axis=1).sum()),
                median=np.median(errors, axis=0).tolist(), max=errors.max(axis=0).tolist(),
                per_frame=errors.tolist())


def update(T, dx):
    return T @ he.transform(Rotation.from_rotvec(dx[:3]).as_matrix(), dx[3:6])


def delta(Y, boards):
    diff = np.linalg.inv(Y) @ boards
    return (diff[:, :3, 3] * 1000,
            np.rad2deg(Rotation.from_matrix(diff[:, :3, :3]).as_rotvec()))


def evaluate(Y, boards):
    return np.column_stack([np.linalg.norm(a, axis=1) for a in delta(Y, boards)])


class Session:
    def __init__(self, robot, arm, subdir):
        self.robot = robot
        self.arm = arm
        self.d = d = read(ROOT / "results" / subdir / f"handeye_{arm}.json")
        assert hashlib.sha256(he.DEFAULT_URDF.read_bytes()).hexdigest() == d["urdf_sha256"]
        path = ROOT / "data" / subdir / "handeye"
        batches = [vision.load_views(path / split / arm, d["board"], d["intrinsics"])[0]
                   for split in ("train", "valid")]
        assert [len(b) for b in batches] == [20, 5]
        self.views = views = batches[0] + batches[1]
        stamps = [v.meta["stamp_ns"] for v in views]
        assert stamps == d["sample_stamps_ns"] + d["validation_stamps_ns"]
        assert len(set(stamps)) == 25
        obs = [mounts.group(robot, arm, b, d["intrinsics"]) for b in batches]
        self.G = np.concatenate([o.G for o in obs])
        self.C = np.concatenate([o.C for o in obs])
        self.Xp, self.Yp = he.initialize(obs[0])
        self.X = np.array(d["transforms"][he.KEYS[arm]])
        self.Y = np.array(d["transforms"][obs[0].board_id])
        self.q = np.stack([v.meta["q"] for v in views])
        self.group = k = arm + "_arm"
        model = robot.model
        q = pin.neutral(model)
        q[robot.indices["torso"]] = mounts.torso_pose(views[0])
        iv = [model.joints[model.getJointId(f"{k}_joint{i}")].idx_v for i in range(1, 8)]
        tau = []
        for angles in self.q:
            q[robot.indices[k]] = angles
            tau.append(pin.computeGeneralizedGravity(model, robot.data, q)[iv].copy())
        self.tau = np.stack(tau)

    def summary(self):
        v = self.views
        torso = np.stack([mounts.torso_pose(a) for a in v])
        mounts.check_orientation(v, self.d["board"])
        pnp = [lens.rms(lens.project(a.xyz, t, self.d["intrinsics"]) - a.uv)
               for a, t in zip(v, self.C)]
        summary = dict(pnp_rms_median_px=float(np.median(pnp)), pnp_rms_max_px=max(pnp),
                       min_corners=min(len(a.uv) for a in v),
                       arm_dt_max_ms=max(abs(a.meta["stamp_ns"] - a.meta["joint_stamp_ns"])
                                         for a in v) / 1e6,
                       torso_joint_range_rad=np.ptp(torso, axis=0).tolist(),
                       spread_deg=self.d["training"]["rotation_spread_deg"],
                       validation_images=[v[i].name for i in VALID])
        for name, X, Y, d in [("formal", self.X, self.Y, self.d),
                               ("park", self.Xp, self.Yp, self.d["park_only"])]:
            err = evaluate(Y, self.G[VALID] @ X @ self.C[VALID])
            rows = d["validation"]["board_deviation_by_image"]
            expected = [[rows[v[i].name][key] for key in ("mm", "deg")] for i in VALID]
            np.testing.assert_allclose(err, expected, atol=0.0001)
            summary[name] = dict(stats(err), train_px=d["training"]["fit_rms_px"],
                                 valid_px=d["validation"]["fit_rms_px"])
        return summary

    def boards(self, model, X, coeff, scale, ids):
        G = self.G[ids]
        if coeff.size:
            dq = np.zeros_like(self.q[ids])
            if "bias" in model:
                dq[:, 1:6] += np.deg2rad(coeff[:5])
            if "grav" in model:
                dq += np.deg2rad(.5 * coeff[-7:] * (self.tau[ids] / scale))
            G = np.stack([self.robot.fk(self.group, q) for q in self.q[ids] + dq])
        return G @ X @ self.C[ids]

    def transfer(self, params):
        # 只重估本轮棋盘参考位姿。外参、关节修正及其标准差均来自上一轮。
        Y = he.average(self.boards(*params, TRAIN))
        return stats(evaluate(Y, self.boards(*params, VALID)))


def fit(sessions, model, train=TRAIN, test=VALID):
    """同一侧共用 X 和诊断系数，每轮独立拟合 Y，只使用训练集。"""
    offset = 6 * (1 + len(sessions))
    scale = np.maximum(np.vstack([s.tau[train] for s in sessions]).std(axis=0), 1e-6)
    # 分折时连 Park 初值也由该折训练数据重新估计。
    initial = [he.initialize(he.Observations(s.arm, "board", [s.views[i] for i in train],
                                            s.G[train], s.C[train])) for s in sessions]
    X0 = initial[0][0] if len(sessions) == 1 else he.average([X for X, _ in initial])

    def unpack(x):
        params = (model, update(X0, x[:6]), x[offset:], scale)
        return params, [update(Y, x[6*i:6*i+6]) for i, (_, Y) in enumerate(initial, 1)]

    def residual(x):
        params, refs = unpack(x)
        terms = []
        for s, Y in zip(sessions, refs):
            mm, deg = delta(Y, s.boards(*params, train))
            terms.append(np.c_[mm / LIMIT[0], deg / LIMIT[1]].ravel())
        return np.concatenate([*terms, x[offset:]])

    n = offset + 5 * ("bias" in model) + 7 * ("grav" in model)
    opt = least_squares(residual, np.zeros(n), loss="soft_l1", max_nfev=120)
    if not opt.success:
        raise ValueError(opt.message)
    params, refs = unpack(opt.x)
    errors = [evaluate(Y, s.boards(*params, test)) for s, Y in zip(sessions, refs)]
    return params, stats(np.vstack(errors))


def cross_validate(sessions, model):
    # 两轮一起留出同一段引导序号，避免相似姿态留在另一轮训练集。
    errors = np.empty((len(sessions), len(TRAIN), 2))
    for test in np.split(TRAIN, 5):
        train = np.setdiff1d(TRAIN, test)
        _, held = fit(sessions, model, train, test)
        errors[:, test, :] = np.reshape(held["per_frame"], (len(sessions), len(test), 2))
    return stats(errors.reshape(-1, 2))


def main():
    cv.setNumThreads(3)
    bot = he.Robot(he.DEFAULT_URDF)
    prior = read(OUT.parent / "joint_check_20261215.json")["prior_wrist_diagnostic"]["nominal_gravity"]
    report = dict(pooled_cv="5 folds, exclude same 4 consecutive training indices in both rounds, "
                            "report 20+20 out-of-fold errors in round and capture order",
                  pooled_fit="shared X and coefficients, independent Y for each round, "
                             "20+20 training, 5+5 validation in order, diagnostic only",
                  units=["mm", "deg"], limits=LIMIT.tolist(),
                  transfer="freeze round 1 X, coefficients and scaling, average 20 round 2 "
                           "training board poses, evaluate only 5 round 2 validation frames")
    for arm in he.WRISTS:
        old, new = [Session(bot, arm, subdir) for subdir in ("", OUT.name)]
        assert old.d["intrinsics"] == new.d["intrinsics"] and old.d["board"] == new.d["board"]
        assert not {v.name for v in old.views} & {v.name for v in new.views}
        r = report[arm] = dict(first=old.summary(), second=new.summary(),
                               formal_change=he.error(old.X, new.X), park_change=he.error(old.Xp, new.Xp),
                               first_fit={}, second_fit={}, transfer={}, pooled_fit={}, pooled_cv={})
        for name, X in [("formal", old.X), ("park", old.Xp)]:
            r["transfer"][name] = new.transfer((name, X, np.empty(0), None))
        for model in MODELS:
            params, held = fit([old], model)
            prev = prior[arm][model]["old_held"]
            for key in ("median", "max"):
                np.testing.assert_allclose(held[key], prev[key], atol=.0001)
            assert held["passed_count"] == prev["pass"]
            r["first_fit"][model] = held
            r["transfer"][model] = new.transfer(params)
            r["second_fit"][model] = fit([new], model)[1]
            r["pooled_fit"][model] = fit([old, new], model)[1]
            r["pooled_cv"][model] = cross_validate([old, new], model)
        for method in ("pooled_fit", "pooled_cv"):
            for name, val in r[method].items():
                print(arm, method, name, val["passed_count"], np.round(val["median"], 3),
                      np.round(val["max"], 3), flush=True)
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

