"""按话题顺序离线标定头部双目，用未参与拟合的棋盘格图像对验收。"""
import cv2 as cv
import numpy as np

import lens


SIDES = ("left", "right")
GOAL_PX = .5


def _intrinsics(train, sources, board, model):
    """只用训练集的三折误差择模。两路都用同一个 OpenCV 模型，参数分别拟合。"""
    def fit(side, name):
        return lens.calibrate(train[side], sources[side], name, board["square_mm"])

    intr = {side: fit(side, model) for side in SIDES}
    if intr["left"]["model"] != intr["right"]["model"]:
        tables = {s: intr[s]["model_comparison"] for s in SIDES}
        scores = {m: np.mean([tables[s][m]["score_px"] for s in SIDES])
                  for m in lens.MODELS if all("score_px" in tables[s][m] for s in SIDES)}
        if not scores:
            raise ValueError("左右目没有共同通过交叉验证和全幅可逆性检查的模型，请复核原图及角点覆盖")
        best = min(scores.values())
        common = next(m for m, score in scores.items() if score <= best + max(.005, .03*best))
        for s in SIDES:
            if intr[s]["model"] != common:
                intr[s] = fit(s, common)
                intr[s]["model_comparison"] = tables[s]
    for s, camera in zip(SIDES, ("head", "head_right")):
        intr[s].update(camera=camera, board=board,
                       sample_stamps_ns=[v.meta["stamp_ns"] for v in train[s]])
    return intr


def _fit_transform(train, params, size, model):
    fish = model == "fisheye"
    dtype = np.float64 if fish else np.float32
    xyz = [np.ascontiguousarray(v.xyz[:, None], dtype) for v in train["left"]]
    uv = [[np.ascontiguousarray(v.uv[:, None], dtype) for v in train[s]] for s in SIDES]
    if fish:
        calibrate, flags = cv.fisheye.stereoCalibrate, cv.fisheye.CALIB_FIX_INTRINSIC
    else:
        calibrate, flags = cv.stereoCalibrate, cv.CALIB_FIX_INTRINSIC
        if model == "rational":
            flags |= cv.CALIB_RATIONAL_MODEL
    try:
        fit = calibrate(xyz, *uv, *params, size, flags=flags, criteria=lens.CRITERIA)
    except cv.error as exc:
        raise ValueError(f"固定内参的双目标定失败，请复核图像配对、角点顺序及单目误差。{exc}") from exc
    error, R, t = fit[0], fit[5], fit[6].ravel()
    if (not np.isfinite(error) or not np.isfinite(t).all()
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(R), 1.) or R[2, 2] <= 0):
        raise ValueError("双目旋转或平移异常，请检查左右配对、棋盘方向和镜头参数")
    if np.linalg.norm(t) < 1e-6:
        raise ValueError("双目基线接近零，请检查是否重复使用了同一路图像")
    if abs(t[0]) <= max(abs(t[1]), abs(t[2])):
        raise ValueError("基线不以水平方向为主，无法按头部水平双目验收，请检查配对及角点顺序")
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T, float(error)


def _rectification(params, size, T, fish):
    """两个尺寸都从全尺寸原图采样。半尺寸对齐 cv.resize 的像素中心。"""
    args = (*params, size, T[:3, :3], T[:3, 3])
    if fish:
        rect = cv.fisheye.stereoRectify(*args, flags=cv.fisheye.CALIB_ZERO_DISPARITY, balance=0.)
        make_maps = cv.fisheye.initUndistortRectifyMap
    else:
        rect = cv.stereoRectify(*args, flags=cv.CALIB_ZERO_DISPARITY, alpha=0.)
        make_maps = cv.initUndistortRectifyMap
    R1, R2, P1, P2, Q = rect[:5]
    if (not all(np.isfinite(a).all() for a in rect[:5]) or P1[0, 0] <= 0
            or P2[0, 3] == 0 or P2[1, 3] != 0):
        raise ValueError("未能生成有效的水平双目校正矩阵，请检查镜头模型和基线方向")
    # (u, v) -> ((u+.5)/2-.5, (v+.5)/2-.5)。Q 的输入是 (u, v, 视差, 1)。
    down = np.array([[.5, 0, -.25], [0, .5, -.25], [0, 0, 1.]])
    up = np.array([[2., 0, 0, .5], [0, 2., 0, .5], [0, 0, 2., 0], [0, 0, 0, 1.]])
    info, maps = {}, {}
    for name, dims, L, R, q in (
            ("full", size, P1, P2, Q),
            ("half", tuple(x//2 for x in size), down @ P1, down @ P2, .5 * Q @ up)):
        info[name] = dict(size=list(dims), R1=R1.tolist(), R2=R2.tolist(),
                          P1=L.tolist(), P2=R.tolist(), Q=q.tolist())
        for side, K, D, rotation, P in zip(SIDES, params[::2], params[1::2], (R1, R2), (L, R)):
            x, y = make_maps(K, D, rotation, P, dims, cv.CV_32FC1)
            if not (np.isfinite(x).all() and np.isfinite(y).all()):
                raise ValueError(f"{name} {side} 校正映射出现无效值")
            maps[f"{name}_{side}_x"], maps[f"{name}_{side}_y"] = x, y
    return info, maps


def _rectified_points(views, intr, rotation, projection):
    uv = np.vstack([v.uv for v in views]).astype(float)
    # 与单目 PnP 使用同一可逆径向分支，避免强畸变边缘固定次数反投影的误差。
    xy = lens._normalized(uv, np.array(intr["K"]), np.array(intr["D"]), intr["model"])
    rays = np.column_stack([xy, np.ones(len(xy))])
    if np.max(np.abs(lens.project(rays, np.eye(4), intr) - uv)) > .01:
        raise ValueError("验收角点反投影精度不足，请检查镜头边缘畸变")
    pixels = rays @ rotation.T @ projection[:, :3].T
    if not np.isfinite(pixels).all() or np.min(pixels[:, 2]) <= 0:
        raise ValueError("验收角点落在校正相机后方，请复核左右目位姿和图像覆盖范围")
    return pixels[:, :2] / pixels[:, 2:]


def _abs_stats(values):
    a = np.abs(values)
    return dict(mean=float(a.mean()), p95=float(np.percentile(a, 95)), max=float(a.max()))


def _geometry(left, right, Q, pnp_z, board, R1):
    """用有符号视差和输出 Q 三角化。格距和左目 PnP 仅作几何自洽检查。"""
    disparity = left[:, 0] - right[:, 0]
    points = np.column_stack([left, disparity, np.ones(len(left))]) @ Q.T
    valid = (points[:, 3] > 0) & np.isfinite(points).all(axis=1)
    xyz = np.full((len(left), 3), np.nan)
    xyz[valid] = points[valid, :3] / points[valid, 3:]
    grid = xyz.reshape(-1, board["inner_rows"], board["inner_cols"], 3)
    lengths = np.concatenate([np.linalg.norm(np.diff(grid, axis=k), axis=-1).ravel()
                              for k in (1, 2)]) * 1000
    lengths = lengths[np.isfinite(lengths)]
    expected = board["square_mm"]
    spacing = dict(expected=expected, count=len(lengths),
                   median=float(np.median(lengths)) if len(lengths) else None,
                   abs_error_p95=float(np.percentile(abs(lengths-expected), 95)) if len(lengths) else None)
    dz = (xyz[valid, 2] - pnp_z[valid]) * 1000
    # Q 输出的是校正后左目坐标。转回原始光学系再计算内角点阵列的空间中心。
    centers = grid.mean(axis=(1, 2)) @ R1
    return (dict(invalid_depth_points=int((~valid).sum()), grid_spacing_mm=spacing,
                 depth_vs_left_pnp_mm=_abs_stats(dz) if len(dz) else None), centers)


def compare_known_z(check, reference):
    """用独立量测的棋盘图案中心原始左目光轴 Z 检查尺度，不参与拟合。"""
    if not isinstance(reference, dict) or not reference:
        raise ValueError("独立距离文件应为非空 JSON 对象，键为验证对目录名，值为正的光轴 Z 米数")
    rows = {}
    for key, z in reference.items():
        if key not in check["by_pair"]:
            raise ValueError(f"{key} 不属于本次双目验证集")
        if type(z) not in (float, int) or not np.isfinite(z) or z <= 0:
            raise ValueError(f"{key} 的实测光轴距离应为正数，单位米")
        measured = check["by_pair"][key]["center_z_m"]
        if measured is None:
            raise ValueError(f"{key} 未得到有效的三角化板中心")
        rows[key] = dict(reference_m=z, triangulated_m=measured, error_mm=1000*(measured-z))
    errors = np.array([row["error_mm"] for row in rows.values()])
    return dict(by_pair=rows, abs_error_mm=_abs_stats(errors), mean_bias_mm=float(errors.mean()))


def _verify(valid, intr, board, T, rectification, stereo_rms):
    poses = {s: [lens.pose(v, intr[s]) for v in valid[s]] for s in SIDES}
    errors = {}
    for src, dst, transform in (("left", "left", np.eye(4)), ("right", "right", np.eye(4)),
                                ("left", "right", T), ("right", "left", np.linalg.inv(T))):
        key = src if src == dst else f"{src}_to_{dst}"
        errors[key] = lens.rms(np.vstack([
            lens.project(v.xyz, transform @ pose, intr[dst]) - v.uv
            for v, pose in zip(valid[dst], poses[src])]))
    full = rectification["full"]
    R1 = np.array(full["R1"])
    left, right = [_rectified_points(valid[s], intr[s], np.array(full[f"R{i}"]),
                                     np.array(full[f"P{i}"])) for i, s in enumerate(SIDES, 1)]
    dy = left[:, 1] - right[:, 1]
    epi = dict(full=_abs_stats(dy), half=_abs_stats(dy/2))
    pnp_z = np.concatenate([(v.xyz @ pose[:3, :3].T + pose[:3, 3]) @ R1[2]
                            for v, pose in zip(valid["left"], poses["left"])])
    geometry, centers = _geometry(left, right, np.array(full["Q"]), pnp_z, board, R1)
    by_pair = {view.name: dict(epipolar_abs_y_px=_abs_stats(err),
                               center_z_m=float(z) if np.isfinite(z) and z > 0 else None)
               for view, err, z in zip(valid["left"], dy.reshape(len(centers), -1), centers[:, 2])}
    passed = (max(epi["full"]["mean"], errors["left"], errors["right"]) <= GOAL_PX
              and geometry["invalid_depth_points"] == 0)
    strict = passed and max(epi["full"]["p95"], stereo_rms, *errors.values()) <= GOAL_PX
    return dict(pairs=len(valid["left"]), points=len(left), goal_px=GOAL_PX,
                epipolar_abs_y_px=epi, reprojection_rms_px=errors, passed=passed,
                strict_passed=strict, by_pair=by_pair, **geometry)


def solve(train, valid, sources, board, model="auto"):
    """输入左右角点顺序已对齐且互不重叠的训练集与验收集，返回 JSON 参数和浮点重映射表。"""
    size = tuple(sources["left"]["size"])
    if size != tuple(sources["right"]["size"]) or any(d % 2 for d in size):
        raise ValueError("左右原图尺寸应相同，且宽高均为偶数以输出半尺寸校正图")
    for name, batch in (("训练", train), ("验收", valid)):
        if not batch["left"] or len(batch["left"]) != len(batch["right"]):
            raise ValueError(f"{name}集需要成对的左右图像")
    intr = _intrinsics(train, sources, board, model)
    model = intr["left"]["model"]
    params = tuple(np.array(intr[s][k], float) for s in SIDES for k in ("K", "D"))
    T, error = _fit_transform(train, params, size, model)
    rect, maps = _rectification(params, size, T, model == "fisheye")
    checks = _verify(valid, intr, board, T, rect, error)
    sign = -int(np.sign(rect["full"]["P2"][0][3]))
    warnings = []
    if T[0, 3] > 0:
        warnings.append("Tx 为正，请核对物理左右目。保留话题顺序，匹配时须允许负视差。")
    if not checks["passed"]:
        warnings.append("留出集未通过，请检查纵向误差、原图重投影和三角化深度。")
    result = dict(**intr, T_right_left=T.tolist(), baseline_m=float(np.linalg.norm(T[:3, 3])),
                  stereo_rms_px=error, rectification=rect, verification=checks,
                  convention="T_right_left 将左目光学坐标变到右目，单位米。光学轴 x 向右、y 向下、z 向前。",
                  disparity="校正后 x_left - x_right，正深度时符号由 disparity_sign 给出。",
                  disparity_sign=sign, warnings=warnings)
    return result, maps
