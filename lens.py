"""镜头拟合、全幅可逆性检查及原始像素坐标下的板位姿估计。"""
import cv2 as cv
import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import least_squares


MODELS = {"pinhole": 5, "fisheye": 4, "rational": 8}
CRITERIA = (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 80, 1e-10)


def rms(delta):
    return float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))


def _first_zero(poly):
    return min((z.real for z in poly.roots()
                if z.real > 0 and abs(z.imag) < 1e-7 * max(1., z.real)), default=np.inf)


def _profile(model, coeffs, corner):
    """求覆盖最远像素所需的中心单调分支，返回 PnP 初值用的径向反查表。"""
    r = Polynomial([0., 1.])  # 鱼眼时自变量为入射角，针孔时为理想归一化半径。
    if model == "fisheye":
        radial = r * Polynomial([1., *coeffs])(r*r)
        limit = min(np.pi / 2, _first_zero(radial.deriv()))
        if radial(limit) <= corner:
            raise ValueError("鱼眼前半球单调投影范围未覆盖图像四角")
        angle = np.linspace(0., limit, 2049)
        return radial(angle), np.tan(angle)

    k1, k2, p1, p2, k3, *den = coeffs
    n = Polynomial([1., k1, k2, k3])(r*r)
    d = Polynomial([1., *den])(r*r)
    # 切向项位移至多 3 |p| r²，雅可比谱范数至多 6 |p| r。
    # 保守地要求整个圆盘的径向、切向特征值扣除扰动后仍为正。
    p = np.hypot(p1, p2)
    edge = _first_zero(r*n - (corner + 3*p*r*r)*d)
    derivative = (r*n).deriv()*d - r*n*d.deriv()
    if (not np.isfinite(edge) or _first_zero(d) <= max(edge, corner)
            or _first_zero(derivative - 6*p*r*d*d) <= edge
            or _first_zero(n - 6*p*r*d) <= edge):
        raise ValueError("镜头模型无法保证全幅可逆，请检查边缘折返、分母极点或补拍四角")
    radius = np.linspace(0., edge, 2049)
    return radius*n(radius)/d(radius), radius


def validate_model(intr, size):
    """检查 OpenCV 参数约定以及从主点到最远角的可逆范围。"""
    K = np.asarray(intr["K"], float)
    D = np.asarray(intr["D"], float).ravel()
    model = intr["model"]
    if (K.shape != (3, 3) or MODELS.get(model) != D.size or not np.isfinite(K).all()
            or not np.isfinite(D).all() or min(K[0, 0], K[1, 1]) <= 0
            or K[1, 0] != 0 or K[0, 1] != 0 or not np.array_equal(K[2], [0, 0, 1])
            or not (0 < K[0, 2] < size[0] and 0 < K[1, 2] < size[1])):
        raise ValueError("相机模型、内参矩阵或畸变系数异常")
    center = K[:2, 2]
    corner = np.linalg.norm(np.maximum(center, size - center) / K.diagonal()[:2])
    _profile(model, D, corner)


def _normalized(uv, K, D, model):
    # 先反查径向项，再迭代补偿切向项。避免在强畸变边缘用固定五次迭代反投影。
    xy = (uv - K[:2, 2]) / K.diagonal()[:2]
    rd, radius = _profile(model, D, np.linalg.norm(xy, axis=1).max())
    p = np.zeros(2) if model == "fisheye" else D[[3, 2]]
    corrected = xy
    for _ in range(4 if p.any() else 1):
        length = np.linalg.norm(corrected, axis=1, keepdims=True)
        rays = corrected * np.interp(length, rd, radius) / np.maximum(length, 1e-15)
        corrected = xy - (rays**2).sum(axis=1, keepdims=True)*p - 2*(rays @ p)[:, None]*rays
    return rays


def _pixels(xyz, r, t, K, D, model):
    fn = cv.fisheye.projectPoints if model == "fisheye" else cv.projectPoints
    return fn(xyz.reshape(-1, 1, 3), r, t, K, D)[0].reshape(-1, 2)


def project(xyz, T, intr):
    return _pixels(np.ascontiguousarray(xyz, float), cv.Rodrigues(T[:3, :3])[0],
                   np.ascontiguousarray(T[:3, 3], float), np.asarray(intr["K"], float),
                   np.asarray(intr["D"], float), intr["model"])


def pose(view, intr):
    """归一化射线上求初值，再最小化原始图像中的像素残差。返回 T_camera_board。"""
    K, D = np.asarray(intr["K"], float), np.asarray(intr["D"], float).ravel()
    xyz, uv = np.ascontiguousarray(view.xyz, float), np.ascontiguousarray(view.uv, float)
    model = intr["model"]
    rays = _normalized(uv, K, D, model)
    ok, r, t = cv.solvePnP(xyz, rays, np.eye(3), None)
    if not ok:
        raise ValueError(f"{view.name} PnP 求解失败")
    if model == "fisheye":
        def residual(rt):
            return (_pixels(xyz, rt[:3], rt[3:], K, D, model) - uv).ravel()

        opt = least_squares(residual, np.r_[r.ravel(), t.ravel()], method="lm")
        if not opt.success:
            raise ValueError(f"{view.name} 鱼眼位姿优化未收敛")
        r, t = opt.x[:3], opt.x[3:]
    else:
        r, t = cv.solvePnPRefineLM(xyz, uv, K, D, r, t, criteria=CRITERIA)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv.Rodrigues(r)[0], t.ravel()
    if not np.isfinite(T).all() or np.min(xyz @ T[2, :3] + T[2, 3]) <= 0:
        raise ValueError(f"{view.name} 板位姿无效，请检查图像或相机模型")
    return T


def fit(views, size, model, *, fix_k6=False):
    if model not in MODELS:
        raise ValueError(f"未知镜头模型 {model}")
    if model == "fisheye":
        flags = (cv.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv.fisheye.CALIB_FIX_SKEW
                 | cv.fisheye.CALIB_CHECK_COND | cv.fisheye.CALIB_USE_INTRINSIC_GUESS)
        f = np.hypot(*size)/2
        K = np.array([[f, 0, size[0]/2], [0, f, size[1]/2], [0, 0, 1]])
        err, K, D, _, _ = cv.fisheye.calibrate(
            [v.xyz[:, None, :].astype(float) for v in views],
            [v.uv[:, None, :].astype(float) for v in views], tuple(size), K, np.zeros((4, 1)),
            flags=flags, criteria=CRITERIA)
    else:
        flags = cv.CALIB_USE_QR | (cv.CALIB_RATIONAL_MODEL if model == "rational" else 0)
        if fix_k6:
            flags |= cv.CALIB_FIX_K6
        err, K, D, _, _ = cv.calibrateCamera(
            [v.xyz.astype(np.float32) for v in views], [v.uv.astype(np.float32) for v in views],
            tuple(size), None, None, flags=flags, criteria=CRITERIA)
    if not np.isfinite(err):
        raise ValueError("内参未收敛，请检查标定板角度和覆盖范围")
    result = dict(model=model, K=K.tolist(), D=D.ravel()[:MODELS[model]].tolist(), rms_px=float(err))
    validate_model(result, size)
    return result


def _holdout(views, size, model, fix_k6):
    errors, masks = [], []
    for fold in range(3):
        train = [v for i, v in enumerate(views) if i % 3 != fold]
        trial = fit(train, size, model, fix_k6=fix_k6)
        for v in views[fold::3]:
            errors.append(project(v.xyz, pose(v, trial), trial) - v.uv)
            masks.append((abs(v.uv / size - .5) >= .35).any(axis=1))
    delta = np.vstack(errors)
    edge = delta[np.concatenate(masks)]
    overall, outer = rms(delta), rms(edge) if len(edge) else None
    if not np.isfinite(overall):
        raise ValueError("留出图像重投影异常")
    return dict(holdout_rms_px=overall, holdout_edge_rms_px=outer, holdout_edge_points=len(edge),
                holdout_p95_px=float(np.percentile(np.linalg.norm(delta, axis=1), 95)),
                score_px=(overall + outer)/2 if len(edge) >= 12 else overall)


def calibrate(views, source, model, square_mm):
    if len(views) < 15:
        raise ValueError(f"仅有 {len(views)} 个有效内参样本，工具要求至少 15 个，建议 25–35 个")
    size = source["size"]
    comparison, valid = {}, {}
    for name in (MODELS if model == "auto" else [model]):
        # 分子分母高次项互相抵消时可能出现极点。降低分母阶数时全部折都重新拟合。
        for fix_k6 in ([False, True] if name == "rational" else [False]):
            try:
                stats = _holdout(views, size, name, fix_k6)
                valid[name] = fit(views, size, name, fix_k6=fix_k6)
                if fix_k6:
                    stats["fixed_coefficients"] = ["k6"]
                comparison[name] = stats
                break
            except (cv.error, ValueError, np.linalg.LinAlgError) as exc:
                comparison[name] = dict(error=str(exc).strip())
    if not valid:
        raise ValueError("无可用镜头模型。" + " ".join(f"{k} {d['error']}" for k, d in comparison.items()))
    best = min(comparison[k]["score_px"] for k in valid)
    chosen = next(k for k in valid if comparison[k]["score_px"] <= best + max(.005, .03*best))
    result = valid[chosen]
    poses = [pose(v, result) for v in views]
    normals = np.array([T[:3, 2] for T in poses])
    if np.min(normals @ normals.T) > np.cos(np.deg2rad(15)):
        raise ValueError("标定板法向变化不足 15°，请补拍俯仰和左右倾斜的视图")
    points = np.vstack([v.uv for v in views]) / size
    coverage = np.ptp(points, axis=0)
    grid = np.histogram2d(points[:, 1], points[:, 0], bins=5, range=((0, 1), (0, 1)))[0].astype(int)
    errors = {v.name: rms(project(v.xyz, T, result) - v.uv) for v, T in zip(views, poses)}
    values = np.array(list(errors.values()))
    med = np.median(values)
    cutoff = med + max(.1, 4.5*np.median(abs(values-med)))
    outliers = [key for key, err in errors.items() if err > cutoff]
    warnings = []
    if comparison[chosen].get("fixed_coefficients"):
        warnings.append("八参数有理模型未通过检查，已固定 k6=0 重做拟合和交叉验证")
    if min(coverage) < .7:
        warnings.append("角点在某个方向覆盖不足 70%，请补拍画面边缘")
    if not grid[::4, ::4].all():
        warnings.append("5×5 分区中的四角未全部观测到角点，请补拍遗漏区域")
    if comparison[chosen]["holdout_edge_points"] < 12:
        warnings.append("留出图像的边缘角点不足 12 个，边缘精度未充分验证")
    if outliers:
        warnings.append("请复核高误差图像，未自动删除 " + "、".join(outliers))
    result.update(source=source, square_mm=square_mm, views=len(views), model_comparison=comparison,
                  span_fraction_xy=coverage.tolist(), coverage_grid_5x5=grid.tolist(),
                  rms_px_by_image=errors, outlier_images=outliers, warnings=warnings, **comparison[chosen])
    for warning in warnings:
        print("提示：" + warning)
    return result
