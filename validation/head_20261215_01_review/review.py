"""复核本目录内的头部候选配置。读取原样本，所有结果只写入本目录。"""
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import common_session as cs
import common_verify as cg
import handeye as he
import mounts
import target
import vision
import workflow
from readme.calib_result import r1pro_camera as rc

inv = np.linalg.inv
read = lambda path: json.loads(path.read_text())
cfg = read(HERE / "input.json")["cameras"]
h = cfg["head"]
cal = h["stereo"]["calibration"]
R, P = np.asarray(cal["R1"]), np.asarray(cal["P1"])
left = rc.intrinsics("head_left")
old = read(rc.ROOT / "extrinsic_param/head.json")
st = read(rc.ROOT / "extrinsic_param/stereo.json")
X0 = np.array(old["T_torso_link4_head_left_optical"])
common = ROOT / "validation/common_01"


def same(a, b, tol=1.e-11):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


def unpack(camera):
    p = camera["link_to_camera"]
    same(np.linalg.norm(p[3:]), 1.)
    return he.transform(Rotation.from_quat(np.roll(p[3:], -1)).as_matrix(), p[:3])


def check():
    assert h["link"] == "torso_link4" and cal["raw_distortion_model"] == "opencv_fisheye"
    same(cal["baseline_m"], st["baseline_m"])
    for key in ("R1", "R2", "P1", "P2"):
        same(cal[key], st["rectification"]["half"][key])
    same(cal["rect_size"], st["rectification"]["half"]["size"])
    same(-P[0, 3] + float(cal["P2"][0][3]), -P[0, 0]*cal["baseline_m"])
    for side in ("left", "right"):
        head = rc.intrinsics("head_"+side)
        topic = h["rgb_topic"] if side == "left" else h["stereo"]["right_rgb_topic"]
        assert topic == head["source"]["topic"]
        same(cal["raw_size"], head["source"]["size"])
        for key in ("K", "D"):
            same(cal[f"raw_{key}_{side}"], head[key])
        wrist = cfg[side + "_wrist"]
        assert wrist["link"] == side + "_gripper_link"
        original = read(rc.ROOT/f"extrinsic_param/rigid/wrist_{side}.json")
        same(unpack(wrist), original["T_gripper_optical"])
        intr = rc.intrinsics("wrist_"+side)
        k = wrist["intrinsics"]
        same([[k["fx"],0,k["cx"]],[0,k["fy"],k["cy"]],[0,0,1]], intr["K"])
        same(wrist["raw_D"],intr["D"])
        same([k["width"],k["height"]],intr["source"]["size"])
        assert wrist["rgb_topic"] == intr["source"]["topic"]
        assert wrist["optical_frame_id"] == intr["source"]["frame_id"]
    # 右乘 R1 将原始左目点变为校正左目点，再应用用户输入的安装变换。
    return unpack(h) @ he.transform(R, np.zeros(3))


def summary(a):
    a = np.asarray(a)
    return {key: value.tolist() for key, value in zip(
        ("median", "p95", "max"), np.percentile(a, [50, 95, 100], axis=0))}


def historical_head(xs):
    model = he.Robot(rc.ROOT/"support/r1pro.urdf")
    initial = read(ROOT/"results/handeye_head.json")
    out = {}
    for split, key in (("valid","validation_stamps_ns"),("train","sample_stamps_ns")):
        folder = ROOT/"data/handeye"/split/"head"
        views, _ = vision.load_views(folder, workflow.recorded_board(folder), left)
        assert [v.meta["stamp_ns"] for v in views] == initial[key]
        obs = mounts.group(model,"head",views,left)
        pairs = list(combinations(range(len(views)),2))
        out[split] = {"frames":len(views),"pairs":len(pairs)}
        for name,X in xs.items():
            errors = []
            for i,j in pairs:
                A = inv(obs.G[j]) @ obs.G[i]
                B = obs.C[j] @ inv(obs.C[i])
                err = he.error(B, inv(X) @ A @ X)
                errors.append([err["mm"],err["deg"]])
            out[split][name] = summary(errors)
        print("GP600",split, out[split], flush=True)
    return out


def pix_summary(report, X):
    xyz = np.ones((4,88))
    xyz[:2] = np.mgrid[:11,:8].T.reshape(-1,2).T*.015
    xyz[2] = 0
    out = {}
    for model in cs.VERSIONS:
        agg = {side:[] for side in ["left","right"]}
        for site, block in report["sites"].items():
            rows = block["poses"][model]
            ref = []
            for row in rows:
                if row["camera"] != "head":
                    continue
                m = read((common/site/"extrinsics/head"/row["image"]).with_suffix(".json"))
                pts = target.orient_corners(np.array(m["uv"]),m["board"],m["origin_uv"])
                ref.append(cv.fisheye.undistortPoints(pts.reshape(-1,1,2),np.array(left["K"]),
                           np.array(left["D"]),R=R,P=P).reshape(-1,2))
            assert len(ref) == 3
            origin = np.mean(ref, axis=0)
            for row in rows:
                side = row["camera"]
                if side not in agg:
                    continue
                pts = P[:3,:3] @ R @ (inv(X) @ row["T_torso_board"] @ xyz)[:3]
                assert np.all(pts[2] > 0)
                uv = (pts[:2]/pts[2]).T
                delta = (uv-origin).mean(axis=0)
                agg[side].append(delta)
                row["mean_delta_uv_px"] = delta.tolist()
        out[model] = {k:np.median(v,axis=0).tolist() for k,v in agg.items()}
    return out


def run():
    cv.setNumThreads(3)
    X = check()
    session = cs.Session(common)
    assert not any(session.remaining())
    samples = cg.observations(session)
    assert sum(map(len,samples.values())) == 48
    matrices = {"old": X0, "new": X}
    result = dict(input_sha256=hashlib.sha256((HERE/"input.json").read_bytes()).hexdigest(),
                  pack_sha256=session.digest, convention="xyz m + qw qx qy qz, camera to link",
                  left_raw_to_torso={k:t.tolist() for k,t in matrices.items()},
                  left_rect_to_torso=unpack(h).tolist(), change=he.error(X0,X),
                  delta_translation_mm=((X-X0)[:3,3]*1000).tolist(),
                  delta_rotvec_torso_deg=Rotation.from_matrix(X[:3,:3] @ X0[:3,:3].T).as_rotvec(degrees=True).tolist(),
                  common={}, pix_medians={})
    for name,x in matrices.items():
        models = {mode:rc.Cameras(mode) for mode in cs.VERSIONS}
        for mode,m in models.items():
            m.head["T_torso_link4_head_left_optical"] = x.tolist()
            m.head["T_torso_link4_head_right_optical"] = (x @ inv(st["T_right_left"])).tolist()
            if mode == "rigid":
                for side in ("left","right"):
                    m.arms["wrist_"+side][0]["T_gripper_optical"] = unpack(cfg[side+"_wrist"]).tolist()
        report = cg.compare(samples,session.digest,models)
        report["head_variant"] = name
        result["common"][name] = report
        result["pix_medians"][name] = pix_summary(report,x)
        for k,g in report["overall"].items():
            for side in ("left","right"):
                metric = g[side+"_vs_head"]
                if name=="old":
                    ref=read(common/"comparison.json")["overall"][k][side+"_vs_head"]
                    same(metric["median"]["mm"],ref["median"]["mm"],0.01)
                print(name,k,side,metric["median"],metric["max"],metric["passed_count"],
                      result["pix_medians"][name][k][side],flush=True)
    result["head_ax_xb_mm_deg"] = historical_head(matrices)
    (HERE/"review.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    run()
