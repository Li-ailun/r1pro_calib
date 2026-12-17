"""估计参考左目五参数模型的中心可逆区域。只做模型分析，不读取真机图像。"""
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def estimate(camera, samples=8192):
    w, h = camera["source"]["size"]
    K = np.array(camera["K"], dtype=float)
    cx, cy = K[:2, 2]
    k1, k2, p1, p2, k3 = camera["D"]
    a = np.arange(samples) * (2 * np.pi / samples)
    x, y = np.cos(a), np.sin(a)
    t, q = p2*x + p1*y, p1*x - p2*y

    def determinant(r):
        # 畸变映射雅可比在径向、切向正交基下的行列式。
        s = r*r
        radial = 1 + s*(3*k1 + s*(5*k2 + s*7*k3))
        transverse = 1 + s*(k1 + s*(k2 + s*k3))
        return (radial + 6*r*t)*(transverse + 2*r*t) - (2*r*q)**2

    # 从中心沿每条理想视线搜索第一次折返，再二分定位。
    hi = np.zeros(samples)
    for radius in np.arange(0.01, 4.01, 0.01):
        hi[(hi == 0) & (determinant(radius) <= 0)] = radius
        if hi.all():
            break
    if not hi.all():
        raise ValueError("未在搜索区间内找到封闭的回折边界")
    lo = hi - 0.01
    for _ in range(40):
        r = (lo + hi) / 2
        before = determinant(r) > 0
        lo, hi = np.where(before, r, lo), np.where(before, hi, r)
    rays = np.column_stack([r*x, r*y, np.ones_like(x)])
    uv = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K, np.array(camera["D"]))[0][:, 0]
    phi = np.unwrap(np.arctan2(uv[:, 1] - cy, uv[:, 0] - cx))
    if not (np.diff(phi) > 0).all() or phi[-1] - phi[0] >= 2*np.pi:
        raise ValueError("边界不是相对于主点的单值半径，不能用该方法计算覆盖范围")
    rho = np.linalg.norm(uv - [cx, cy], axis=1)
    u, v = np.arange(w) - cx, np.arange(h)[:, None] - cy
    edge = np.interp(np.arctan2(v, u), phi, rho, period=2*np.pi)
    return np.hypot(u, v) > edge


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    ref = json.loads((HERE.parent / "reference/rgb_intrinsics.json").read_text())
    camera = ref["cameras"]["head"]
    outside = estimate(camera)
    cx, cy = np.array(camera["K"])[:2, 2]
    print(f"Outside central branch: {outside.sum()} / {outside.size} ({outside.mean():.4%})")
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(10, 6.75), dpi=130)
    fig.subplots_adjust(left=0.07, right=0.96, bottom=0.126, top=0.866)
    ax.imshow(outside, cmap=ListedColormap(["#e1f2f3", "#e48458"]), interpolation="nearest")
    ax.plot(cx, cy, "+", ms=14, mew=2, color="#0a4759")
    ax.text(cx, cy+80, "主点", ha="center", color="#0a4759", fontsize=11)
    ax.set_xticks([0, 320, 640, 960, 1280, 1600, 1919])
    ax.set_yticks([0, 270, 540, 810, 1079])
    ax.tick_params(length=3, colors="#425469")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(0.07, 0.932, "R1 Pro 头部左目    /    1920 × 1080    /    五参数模型检查", fontsize=17, color="#162c42")
    fig.text(0.07, 0.888, f"橙色区域超出中心连续可逆范围，约占全图 {outside.mean():.2%}。蓝色区域仍需实拍验证。",
             fontsize=11, color="#354b60")
    fig.text(0.07, 0.048, "基于 stereo_calib_results.yaml 的 left_mtx 和 left_dist 推算。图中颜色表示模型可逆性，与实拍误差大小无关。",
             fontsize=9.7, color="#465c70")
    fig.savefig(HERE / "head_model_domain.png")
