#!/usr/bin/env python3
"""在头部左目原图叠加夹爪 STL 外轮廓，用同步关节反馈离线检查 CAD 安装和标定。"""
import argparse
import hashlib
from pathlib import Path

import cv2 as cv
import numpy as np

from capture import ARMS, HEAD_TOPICS
import handeye as he
import lens
from solve import read, write


def load_stl(path):
    """二进制 STL 的 80 字节标题也可能以 solid 开头，先按记录长度识别。"""
    data = path.read_bytes()
    count = int.from_bytes(data[80:84], "little")
    if len(data) == 84 + 50*count:
        record = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
        triangles = np.frombuffer(data, record, count, offset=84)["vertices"]
    else:
        vertices = []
        for line in data.splitlines():
            fields = line.split()
            if fields and fields[0].lower() == b"vertex":
                if len(fields) != 4:
                    raise ValueError(f"{path} STL 顶点须有三个坐标")
                vertices.append(fields[1:])
        if not vertices or len(vertices) % 3:
            raise ValueError(f"{path} 未找到完整的 STL 三角面，请检查文件格式和长度")
        triangles = np.asarray(vertices, float).reshape(-1, 3, 3)
    if not len(triangles) or not np.isfinite(triangles).all():
        raise ValueError(f"{path} STL 为空或包含无效坐标")
    return triangles


def rigid(values):
    T = np.asarray(values, float)
    if (T.shape != (4, 4) or not np.isfinite(T).all()
            or not np.allclose(T[3], [0, 0, 0, 1])
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1.)):
        raise ValueError("需要 4×4 刚体变换矩阵，旋转须正交且无镜像，平移单位为米")
    return T


def camera_pose(saved, meta, side, size):
    intr = saved["intrinsics"]["head"]
    source = dict(size=size, topic=meta["topic"], frame_id=meta["frame_id"])
    if (intr["camera"] != "head" or source != intr["source"] or meta["topic"] == HEAD_TOPICS["right"]
            or [meta.get("width", size[0]), meta.get("height", size[1])] != size):
        raise ValueError("请使用与标定时话题、frame_id 和尺寸一致的头部左目原图")
    lens.validate_model(intr, size)
    if meta.get("joint_topic") != ARMS[side]:
        raise ValueError(f"关节反馈侧别不符，需要 {ARMS[side]}")
    t, tj = meta["stamp_ns"], meta["joint_stamp_ns"]
    if (any(type(n) is not int or n <= 0 for n in (t, tj)) or abs(t-tj) > 20_000_000):
        raise ValueError("图像和关节时间戳必须有效，且相差不超过 20 ms")
    q = np.asarray(meta["q"], float)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError("需要 7 个实测手臂关节角，单位 rad")
    urdf = Path(saved["urdf"])
    if hashlib.sha256(urdf.read_bytes()).hexdigest() != saved["urdf_sha256"]:
        raise ValueError("URDF 与手眼标定时的文件不一致")
    torso_gripper = he.Robot(urdf).fk(side + "_arm", q)
    torso_head = rigid(saved["transforms"][he.KEYS["head"]])
    return intr, np.linalg.inv(torso_head) @ torso_gripper


def project(points, T, intr):
    if not np.isfinite(points).all() or np.min(points @ T[2, :3] + T[2, 3]) <= 0:
        raise ValueError("CAD 点无效或深度非正，请核对安装方向、单位、关节角和手眼外参")
    uv = lens.project(points, T, intr)
    if not np.isfinite(uv).all() or np.max(np.abs(uv)) > 1e7:
        raise ValueError("投影坐标异常，请检查 CAD 单位和安装矩阵")
    return uv


def outline(image, triangles, scale, T, intr):
    # 分批投影以限制 OpenCV 雅可比矩阵占用。先取三角面并集，再描边以保留镂空。
    mask = np.zeros(image.shape[:2], np.uint8)
    for start in range(0, len(triangles), 8192):
        xyz = triangles[start:start+8192].reshape(-1, 3).astype(float) * scale
        uv = project(xyz, T, intr)
        for face in np.rint(uv * 16).astype(np.int32).reshape(-1, 3, 2):
            cv.fillConvexPoly(mask, face, 255, shift=4)
    contour = cv.morphologyEx(mask, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    if not contour.any():
        raise ValueError("原图内没有可见的 CAD 轮廓，请检查夹爪位置、安装矩阵和单位")
    image[contour != 0] = (0, 255, 255)


def compare(image, points, scale, T, intr):
    xyz, uv = (np.asarray(points[k], float) for k in ("xyz", "uv"))
    if (xyz.ndim != 2 or not len(xyz) or xyz.shape[1] != 3 or uv.shape != (len(xyz), 2)
            or not np.isfinite(uv).all() or (uv < 0).any() or (uv >= image.shape[1::-1]).any()):
        raise ValueError("请按相同顺序提供 N×3 的 CAD 坐标 xyz 和 N×2 的原图内实测像素 uv")
    pred = project(xyz * scale, T, intr)
    for a, b in zip(np.rint(pred).astype(int), np.rint(uv).astype(int)):
        cv.line(image, tuple(a), tuple(b), (255, 255, 255), 1, cv.LINE_AA)
        cv.circle(image, tuple(a), 5, (0, 255, 255), 2, cv.LINE_AA)
        cv.drawMarker(image, tuple(b), (0, 0, 255), cv.MARKER_CROSS, 13, 2)
    delta = pred - uv
    return dict(projected_uv=pred.tolist(), measured_uv=uv.tolist(), rms_px=lens.rms(delta),
                error_px=np.linalg.norm(delta, axis=1).tolist())


def run(image, side, mesh, units, out, mount=None, aligned=False, landmarks=None):
    if (mount is None) != aligned:
        raise ValueError("请提供 --mount，只有 CAD 与夹爪坐标系完全重合时才用 --aligned")
    gripper_cad = np.eye(4) if aligned else rigid(read(mount))
    scale = {"mm": .001, "m": 1.}[units]
    raw = cv.imread(str(image), cv.IMREAD_COLOR)
    if raw is None:
        raise ValueError(f"无法读取图像 {image}")
    meta = read(image.with_suffix(".json"))
    saved = read(out / "extrinsics.json")
    intr, head_gripper = camera_pose(saved, meta, side, list(raw.shape[1::-1]))
    T = head_gripper @ gripper_cad
    triangles = load_stl(mesh)
    outline(raw, triangles, scale, T, intr)
    report = dict(image=str(image), side=side, mesh=str(mesh), units=units, triangles=len(triangles),
                  stamp_ns=meta["stamp_ns"], joint_stamp_ns=meta["joint_stamp_ns"],
                  T_gripper_link_cad=gripper_cad.tolist(), T_head_optical_cad=T.tolist())
    if landmarks:
        report["landmarks"] = compare(raw, read(landmarks), scale, T, intr)
        print(f"标志点像素 RMS {report['landmarks']['rms_px']:.3f} px，黄圈为预测，红十字为实测")
    path = out / "cad" / side / (image.stem + ".png")
    if path.resolve() == image.resolve():
        raise ValueError("输出会覆盖原图，请更换输入路径")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv.imwrite(str(path), raw):
        raise OSError(f"无法写入 {path}")
    write(path.with_suffix(".json"), report)
    print(f"黄色为预测轮廓，见 {path}。单幅投影仅检查图像对齐，不能证明三维定位精度。")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, required=True, help="头部左目原图，旁边须有同名 JSON 关节记录")
    p.add_argument("--side", choices=he.WRISTS, required=True)
    p.add_argument("--mesh", type=Path, required=True, help="与拍摄时开合状态一致的 STL")
    p.add_argument("--units", choices=["mm", "m"], required=True, help="STL 和标志点 xyz 单位")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--mount", type=Path, help="CAD 到所选 gripper_link 的 4×4 JSON 数组，平移为米")
    group.add_argument("--aligned", action="store_true", help="确认 CAD 与 gripper_link 坐标系完全重合")
    p.add_argument("--landmarks", type=Path, help="可选 JSON，字段 xyz 为 CAD 坐标，uv 为原图实测像素")
    p.add_argument("--out", type=Path, default=Path("results"), help="含 extrinsics.json 的标定结果目录")
    try:
        run(**vars(p.parse_args()))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, cv.error, np.linalg.LinAlgError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
