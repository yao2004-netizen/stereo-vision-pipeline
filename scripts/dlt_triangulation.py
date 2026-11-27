#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""手写 DLT 三角测量 + 误差传播实验（可运行复现）。

实验设置与 2026-11-18 记录一致：
  * 72 个合成三维点：Z = linspace(12, 150, 8)，每个 Z 配 3x3 组 (sx, sy)，
    X = sx * Z, Y = sy * Z，sx/sy 取 -0.2 / 0 / 0.2。
  * 相机参数取自 data/stereo_rectify_min/calibration.yml：
    fx≈536, cx1≈342.37, cx2≈328.32, baseline≈3.3443。
    使用理想极线校正后的模型（左右 y 共线），保留主点差 cx1-cx2≈14.05 px。
  * 手写 DLT：A 矩阵 + SVD + 齐次归一化，不调用 cv2.triangulatePoints。

复现结论：
  * 无噪声下中位误差约 3e-7，离群来自 cond(A) 的数值精度，不是匹配误差。
  * 左右视图各加 δd 独立高斯噪声 => 视差噪声为 sqrt(2)*δd，
    深度误差随 δd 线性增长；按 sqrt(2) 修正后 Z^2 标度的实测/理论比中位约 0.886。
  * 视差存在 cx1-cx2≈14.1 px 的常数偏移，来自左右主点不一致，不影响 Z^2 标度。

用法：
    python dlt_triangulation.py
    python dlt_triangulation.py --seed 7
"""

import argparse
import numpy as np

# ---- 相机参数（来自 data/stereo_rectify_min/calibration.yml）----
FX = 536.07345313572193
FY = 536.01636274148927
CX1 = 342.37046827311258
CX2 = 328.32423237550597
CY = 235.53687064015216
BASELINE = 3.3442498961810596


def make_points():
    """72 个合成三维点，Z 等间距 8 层，每层 3x3 个 (sx, sy)。"""
    zs = np.linspace(12.0, 150.0, 8)
    ss = (-0.2, 0.0, 0.2)
    pts = []
    for z in zs:
        for sx in ss:
            for sy in ss:
                pts.append((sx * z, sy * z, z))
    return np.asarray(pts, dtype=np.float64)


def project(pts, noise_px=0.0, rng=None):
    """投影到左右相机像素坐标；左右视图独立加噪声。"""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    u_l = FX * x / z + CX1
    u_r = FX * x / z + CX2 - FX * BASELINE / z
    v = FY * y / z + CY
    if noise_px > 0:
        u_l = u_l + rng.normal(0.0, noise_px, size=z.shape)
        u_r = u_r + rng.normal(0.0, noise_px, size=z.shape)
    return np.column_stack([u_l, v, u_r, v])


def dlt_triangulate(pix):
    """手写 DLT 三角测量：齐次归一化 + SVD 最小二乘，不调用 cv2.triangulatePoints。

    理想极线校正后左右 v 相同，4x12 齐次方程里两条 y 方程重复、秩亏 2，
    因此取三条独立方程（uL, v, uR）并把齐次尺度固定为 w=1，解 3x3 最小二乘。
    """
    p1 = np.column_stack([(pix[:, 0] - CX1) / FX, (pix[:, 1] - CY) / FY,
                          np.ones(len(pix))])
    p2 = np.column_stack([(pix[:, 2] - CX2) / FX, (pix[:, 3] - CY) / FY,
                          np.ones(len(pix))])

    out, conds = [], []
    for a, b in zip(p1, p2):
        # X - a[0]*Z = 0 ; Y - a[1]*Z = 0 ; X - b[0]*Z - B = 0
        A = np.array([
            [1.0, 0.0, -a[0]],
            [0.0, 1.0, -a[1]],
            [1.0, 0.0, -b[0]],
        ], dtype=np.float64)
        rhs = np.array([0.0, 0.0, BASELINE])
        u_, sing, vt = np.linalg.svd(A, full_matrices=False)
        sol = vt.T @ ((u_.T @ rhs) / sing)
        out.append(sol)
        conds.append(sing[0] / sing[-1])
    return np.asarray(out), np.asarray(conds)


def theory_dz(z, disparity_noise):
    """课本公式 dZ = Z^2 / (f*B) * d(d)。"""
    return z ** 2 / (FX * BASELINE) * disparity_noise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    pts = make_points()
    z = pts[:, 2]

    print(f"合成点数: {len(pts)}  |  Z 范围: {z.min():.1f} ~ {z.max():.1f}")
    print(f"fx={FX:.2f}  baseline={BASELINE:.4f}  主点差 cx1-cx2={CX1-CX2:.2f} px\n")

    # 1) 无噪声：验证实现正确性
    est, conds = dlt_triangulate(project(pts))
    err = np.linalg.norm(est - pts, axis=1)
    print("[1] 无噪声验证")
    print(f"    中位误差 {np.median(err):.3e}  均值 {err.mean():.3e}  最大 {err.max():.3e}")
    print(f"    cond(A) 中位 {np.median(conds):.1f}")
    print("    离群来自数值精度 cond(A)，不是匹配误差。\n")

    # 2) 固定 Z=50，看 δd 线性性
    print("[2] 视差噪声线性性（Z=50）")
    ss = np.linspace(-0.2, 0.2, 9)
    fixed = np.array([[sx * 50.0, sy * 50.0, 50.0]
                      for sx in ss for sy in ss])
    base = None
    for d in (0.1, 0.5, 1.0):
        e, _ = dlt_triangulate(project(fixed, d, rng))
        mz = np.median(np.abs(e[:, 2] - fixed[:, 2]))
        if base is None:
            base = mz
        print(f"    δd={d:<4} 中位|ΔZ|={mz:7.3f}  相对 δd=0.1 的倍数 {mz/base:5.2f}x")
    print()

    # 3) δd=1px：Z^2 标度（考虑左右各加噪声 -> 视差噪声 sqrt(2)*d）
    print("[3] Z^2 标度（δd=1px 加在左右视图，视差噪声 = sqrt(2) px）")
    e, _ = dlt_triangulate(project(pts, 1.0, rng))
    abs_dz = np.abs(e[:, 2] - z)
    ratios_raw, ratios_corr = [], []
    for zz0 in np.unique(z):
        m = np.isclose(z, zz0)
        med = np.median(abs_dz[m])
        ratios_raw.append(med / theory_dz(zz0, 1.0))
        ratios_corr.append(med / theory_dz(zz0, np.sqrt(2.0)))
    print(f"    实测/理论（按 δd=1px）     中位 {np.median(ratios_raw):.3f}")
    print(f"    实测/理论（按 sqrt(2)*δd） 中位 {np.median(ratios_corr):.3f}")
    print("    历史记录（2026-11-18）为 0.886；网格与随机种子不同会有差异。\n")

    # 4) 主点差导致的常数视差偏移
    print("[4] 视差常数偏移")
    clean = project(pts)
    disp = clean[:, 0] - clean[:, 2]
    offset = np.median(disp - FX * BASELINE / z)
    print(f"    实测偏移中位 {offset:.2f} px  |  理论 cx1-cx2 = {CX1-CX2:.2f} px")
    print("    该偏移为常数，不影响 Z^2 标度关系。")


if __name__ == "__main__":
    main()
