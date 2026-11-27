#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
双目极线校正 + 三角测量「最简完整实现」：一条流水线，无分步展示。

    读取/生成标定参数 -> stereoRectify -> 生成两张映射表 -> remap -> |Δy| 定量验证
    -> 棋盘角点三角测量(triangulatePoints) -> 稠密视差 reprojectImageTo3D

运行（依赖：opencv-python、numpy）：
    python 双目极线校正_最简实现.py
    python 双目极线校正_最简实现.py --left L.png --right R.png --calib my_calib.yml
    python 双目极线校正_最简实现.py --recalibrate --alpha 0.5
    python 双目极线校正_最简实现.py --num-disparities 128   # 视差搜索范围（16 的倍数）

默认行为：
    1. 标定参数从 data/stereo_rectify_min/calibration.yml 读取；文件不存在时，自动下载
       OpenCV 官方 13 对棋盘图（图片缓存在 data/stereo_calib/，与学习代码共用），做
       「单目标定 + 双目标定」并把参数写入 yml 缓存。
    2. 待校正图默认用缓存中的官方 left01/right01（含标定板，便于定量验证）。
    3. 输出到 data/stereo_rectify_min/：rectified_left.png、rectified_right.png、
       rectified_pair.png（左右拼接 + 水平参考线，肉眼验收极线对齐）、
       disparity.png（伪彩视差）、depth.png（伪彩深度）、points3d.npy（稠密三维点）。

自定义标定文件（cv2.FileStorage 可读的 yml/xml）必须包含节点：
    K1 K2 (3x3)、D1 D2 (1x5 或 5x1)、R (3x3)、T (3x1)、image_size (w,h)
注意：K 与分辨率绑定，输入图分辨率必须等于 image_size；定量验证需要输入图含标定板。

与《双目极线校正学习.py》必会编号的对应关系：
    ★1 工程入口（参数文件读取与解析）      ★2 = K3 stereoRectify
    ★3 = K4 initUndistortRectifyMap        ★4 = K4 remap
    ★5 = K5 undistortPoints + |Δy| 验收
    ★6 = K6 三角测量：triangulatePoints / reprojectImageTo3D
"""
import argparse
import os
import urllib.request

import cv2
import numpy as np

# ------------------------------- 配置区 -------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, 'data', 'stereo_rectify_min')   # 标定参数 + 结果图
IMAGE_DIR = os.path.join(HERE, 'data', 'stereo_calib')          # 官方图缓存（与学习代码共用，避免重复下载）
DEFAULT_CALIB = os.path.join(CACHE_DIR, 'calibration.yml')
OFFICIAL_BASES = (
    'https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/',
    'https://cdn.jsdelivr.net/gh/opencv/opencv@4.x/samples/data/',
)
PAIR_IDS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14)   # 官方清单无第 10 对
PATTERN = (9, 6)      # 棋盘内角点 (列, 行)
SQUARE = 1.0          # 棋盘格边长；只缩放 |T|，不影响 R 与极线
DET_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
CALIB_CRITERIA = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-5)


# -------------------- 辅助：官方图获取与棋盘角点检测 --------------------
def download_official(name):
    """下载单张官方图（已有缓存直接返回），做 JPEG 魔数 + imread 双重校验。"""
    dst = os.path.join(IMAGE_DIR, name)
    if os.path.isfile(dst) and cv2.imread(dst) is not None:
        return dst
    os.makedirs(IMAGE_DIR, exist_ok=True)
    last_error = None
    for base in OFFICIAL_BASES:
        try:
            with urllib.request.urlopen(base + name, timeout=20) as resp:
                data = resp.read()
            if not data.startswith(b'\xff\xd8'):
                raise ValueError('下载内容不是 JPEG')
            with open(dst, 'wb') as f:
                f.write(data)
            if cv2.imread(dst) is not None:
                return dst
            os.remove(dst)
        except Exception as e:
            last_error = e
    raise RuntimeError(f'下载 {name} 失败：{last_error}；也可手动把图片放进 {IMAGE_DIR}')


def find_corners(gray):
    """检测棋盘内角点并做亚像素精修；返回 (N,2) float32，失败返回 None。"""
    found, corners = cv2.findChessboardCorners(gray, PATTERN, flags=DET_FLAGS)
    if not found:
        return None
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), SUBPIX_CRITERIA)
    return corners.reshape(-1, 2).astype(np.float32)


def align_corners(pts_left, pts_right):
    """左右图检测起点可能差 180°；用正序/逆序位移选出一一对应的顺序。"""
    forward = np.abs(pts_left - pts_right).mean()
    reverse = np.abs(pts_left - pts_right[::-1]).mean()
    if reverse < forward:
        return pts_left, pts_right[::-1].copy()
    return pts_left, pts_right


def run_stereo_calibration():
    """无标定文件时自动标定，返回参数 dict（学习代码 calibrate() 的精简版）。"""
    col, row = np.meshgrid(np.arange(PATTERN[0]), np.arange(PATTERN[1]))
    object_points = (np.stack([col.ravel(), row.ravel(),
                               np.zeros(PATTERN[0] * PATTERN[1])], axis=1)
                     * SQUARE).astype(np.float32)
    objects, pts_left, pts_right, image_size = [], [], [], None
    for i in PAIR_IDS:
        gl = cv2.imread(download_official(f'left{i:02d}.jpg'), cv2.IMREAD_GRAYSCALE)
        gr = cv2.imread(download_official(f'right{i:02d}.jpg'), cv2.IMREAD_GRAYSCALE)
        if gl is None or gr is None:
            continue
        if image_size is None:
            image_size = (gl.shape[1], gl.shape[0])
        elif (gl.shape[1], gl.shape[0]) != image_size or gr.shape != gl.shape:
            raise ValueError('图对尺寸不一致；K 只能对应一个分辨率')
        pl, pr = find_corners(gl), find_corners(gr)
        if pl is None or pr is None:
            continue
        pl, pr = align_corners(pl, pr)          # 角点错序会让后面的 R/T 全错
        objects.append(object_points)
        pts_left.append(pl)
        pts_right.append(pr)
    if len(objects) < 3:
        raise RuntimeError(f'只成功检测 {len(objects)} 对棋盘，双目标定至少需要 3 对')

    _, K1, D1, _, _ = cv2.calibrateCamera(objects, pts_left, image_size, None, None)
    _, K2, D2, _, _ = cv2.calibrateCamera(objects, pts_right, image_size, None, None)
    # 固定单目内参，只优化两相机之间的 R/T（CALIB_FIX_INTRINSIC）
    rms, K1, D1, K2, D2, R, T, _, _ = cv2.stereoCalibrate(
        objects, pts_left, pts_right, K1, D1, K2, D2, image_size,
        flags=cv2.CALIB_FIX_INTRINSIC, criteria=CALIB_CRITERIA)
    print(f'[自动标定] {len(objects)} 对图，分辨率 {image_size[0]}x{image_size[1]}，'
          f'RMS={rms:.3f}px，|T|={np.linalg.norm(T):.3f}（单位=棋盘边长 {SQUARE}）')
    return dict(K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, size=image_size)


def save_calibration(params, path):
    """把标定结果写成 cv2.FileStorage(yml)，供下次直接读取。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_WRITE)
    fs.write('K1', np.asarray(params['K1'], np.float64).reshape(3, 3))
    fs.write('D1', np.asarray(params['D1'], np.float64).reshape(1, -1))
    fs.write('K2', np.asarray(params['K2'], np.float64).reshape(3, 3))
    fs.write('D2', np.asarray(params['D2'], np.float64).reshape(1, -1))
    fs.write('R', np.asarray(params['R'], np.float64).reshape(3, 3))
    fs.write('T', np.asarray(params['T'], np.float64).reshape(3, 1))
    fs.write('image_size', np.array(params['size'], dtype=np.int32))
    fs.release()


def read_calibration(path):
    """读取 yml/xml 中的原始矩阵节点；返回 {节点名: ndarray}。"""
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise FileNotFoundError(f'打不开标定文件：{path}')
    try:
        names = ('K1', 'D1', 'K2', 'D2', 'R', 'T', 'image_size')
        raw = {name: fs.getNode(name).mat() for name in names}
    except cv2.error as e:
        raise ValueError(f'标定文件节点读取失败：{e}') from e
    finally:
        fs.release()
    missing = [name for name, value in raw.items() if value is None]
    if missing:
        raise ValueError(f'标定文件缺少节点：{missing}；需含 K1/D1/K2/D2/R/T/image_size')
    return raw


# ======================================================================
# ★必会 1/5：双目标定参数读取 + 内参 / 畸变系数解析
#   作用：取得两台相机的内参、畸变与相对位姿；缺文件时自动标定并缓存。
#   输入：path —— 标定参数 yml/xml 路径；recalibrate —— 是否忽略缓存强制重标定。
#   输出：dict(K1,K2=(3,3), D1,D2=(5,), R=(3,3), T=(3,1), size=(w,h))。
#   关键点：D 必须 ravel 成一维；T 必须是 (3,1) 列向量（OpenCV 5.x 传 (3,) 会断言失败）；
#           K 与 size 绑定，后续输入图分辨率必须与 size 一致。
# ======================================================================
def load_or_calibrate(path, recalibrate=False):
    if recalibrate or not os.path.isfile(path):
        print(f'[标定] {"强制重新" if recalibrate else "未找到"}标定参数，开始自动标定 ...')
        save_calibration(run_stereo_calibration(), path)
        print(f'[标定] 参数已缓存到 {path}')
    else:
        print(f'[标定] 读取参数文件 {path}')
    raw = read_calibration(path)
    return dict(
        K1=np.asarray(raw['K1'], np.float64).reshape(3, 3),
        D1=np.asarray(raw['D1'], np.float64).ravel(),
        K2=np.asarray(raw['K2'], np.float64).reshape(3, 3),
        D2=np.asarray(raw['D2'], np.float64).ravel(),
        R=np.asarray(raw['R'], np.float64).reshape(3, 3),
        T=np.asarray(raw['T'], np.float64).reshape(3, 1),
        size=tuple(int(v) for v in np.asarray(raw['image_size']).ravel()),
    )


# ======================================================================
# ★必会 2/5：立体校正参数计算（由 R、T 求 R1/R2/P1/P2/Q）
#   作用：把两个相机「虚拟旋转」到光轴平行、成像平面共面，并统一新内参。
#   输入：params（K1,D1,K2,D2,R,T,size）、alpha（0=裁黑边，1=保留全视场）。
#   输出：dict(R1,R2,P1,P2,Q,roi_left,roi_right)。
#   关键点：R/T 是相机间位姿；R1/R2 是相机旋转，不是图像 warp 矩阵；
#           P1/P2 的 3x3 内参块相同 + CALIB_ZERO_DISPARITY 主点对齐 = 极线水平的前提；
#           Q[3,2]=-1/Tx、f=P1[0,0]，二者供后续视差转深度使用（本脚本不做匹配）。
# ======================================================================
def compute_rectify_params(params, alpha=0.0):
    R1, R2, P1, P2, Q, roi_left, roi_right = cv2.stereoRectify(
        params['K1'], params['D1'], params['K2'], params['D2'],
        params['size'], params['R'], params['T'],
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha)
    return dict(R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
                roi_left=roi_left, roi_right=roi_right)


# ======================================================================
# ★必会 3/5：畸变校正 + 极线校正映射生成
#   作用：把「去畸变 + 虚拟旋转 + 换成新内参 P」一次性合成为两张查表。
#   输入：params（K/D、size）、rect（R1/R2/P1/P2）。
#   输出：map_left / map_right，各为 (map_x, map_y)，类型 CV_16SC2 定点表。
#   关键点：左图只能用 R1/P1、右图只能用 R2/P2，交叉配对会破坏 y 对齐；
#           表描述的是「输出像素去原图哪里取值」，而不是「原像素搬到哪里」。
# ======================================================================
def build_rectify_maps(params, rect):
    map_left = cv2.initUndistortRectifyMap(
        params['K1'], params['D1'], rect['R1'], rect['P1'],
        params['size'], cv2.CV_16SC2)
    map_right = cv2.initUndistortRectifyMap(
        params['K2'], params['D2'], rect['R2'], rect['P2'],
        params['size'], cv2.CV_16SC2)
    return map_left, map_right


# ======================================================================
# ★必会 4/5：映射查表实现图像重映射（真正出图的一步）
#   作用：按查表把原始图重采样到「虚拟相机」上。
#   输入：img_left / img_right（同尺寸灰度图）、map_left / map_right。
#   输出：rect_left / rect_right（校正图，同一空间点在两图位于同一行）。
#   关键点：前面所有矩阵都只为这一行服务；插值用 INTER_LINEAR；
#           黑边是无效区，用 roi_left/roi_right 或 alpha=0 裁掉后再做立体匹配。
# ======================================================================
def remap_pair(img_left, img_right, map_left, map_right):
    rect_left = cv2.remap(img_left, *map_left, cv2.INTER_LINEAR)
    rect_right = cv2.remap(img_right, *map_right, cv2.INTER_LINEAR)
    return rect_left, rect_right


# -------------------------- 辅助：配对点与点变换 --------------------------
def find_correspondences(img_left, img_right):
    """在原始左右图检测同一棋盘角点并排序对齐；返回 (N,2) 点对或 None。"""
    pts_left, pts_right = find_corners(img_left), find_corners(img_right)
    if pts_left is None or pts_right is None:
        return None
    return align_corners(pts_left, pts_right)


def rectify_points(pts, k, d, r, p):
    """把原始图像点按「去畸变 + R + 新内参 P」投到校正图（像素坐标）。"""
    return cv2.undistortPoints(
        pts.reshape(-1, 1, 2), k, d, None, r, p).reshape(-1, 2)


# ======================================================================
# ★必会 5/5：校正后图像的极线对齐验证
#   作用：用一个数字证明校正生效，而不是「看着挺齐」。
#   输入：原始左右图（需含标定板）、params、rect。
#   输出：校正前后配对角点 |Δy| 的均值/最大值；返回校正后的点对供 ★6 使用。
#   关键点：点必须走与图像同一套变换 undistortPoints(..., R1, P1) / (..., R2, P2)；
#           不要在校正图上重新检测角点（会引入重采样与二次检测噪声）；
#           校正图的内参是 P1/P2，此处不能传老的 K1/K2。
# ======================================================================
def verify_alignment(img_left, img_right, params, rect):
    matched = find_correspondences(img_left, img_right)
    if matched is None:
        print('[验证] 输入图未检出标定板，跳过定量验证与稀疏三角测量（校正图仍已生成）；'
              '需要 |Δy|/三维点 请换用含棋盘图的同步图对。')
        return None
    pts_left, pts_right = matched
    left_rect_pts = rectify_points(pts_left, params['K1'], params['D1'],
                                   rect['R1'], rect['P1'])
    right_rect_pts = rectify_points(pts_right, params['K2'], params['D2'],
                                    rect['R2'], rect['P2'])

    dy_before = np.abs(pts_left[:, 1] - pts_right[:, 1])
    dy_after = np.abs(left_rect_pts[:, 1] - right_rect_pts[:, 1])
    disparity = left_rect_pts[:, 0] - right_rect_pts[:, 0]
    print(f'[验证] 配对点 |Δy|：校正前 均值 {dy_before.mean():.3f}px / 最大 {dy_before.max():.3f}px'
          f'  ->  校正后 均值 {dy_after.mean():.3f}px / 最大 {dy_after.max():.3f}px')
    print(f'[验证] 视差 d = xL - xR：均值 {disparity.mean():.2f}px，'
          f'范围 [{disparity.min():.1f}, {disparity.max():.1f}]px')
    print('[验证] 结论：' + (
        '极线已水平对齐（亚像素级），匹配可在同一行做一维搜索。'
        if dy_after.mean() < 1.0 else
        '残差偏大，请检查角点顺序、R1/P1 与 R2/P2 是否配套、K 与分辨率是否匹配。'))
    return left_rect_pts, right_rect_pts


# ======================================================================
# ★必会 6/6：三角测量（稀疏棋盘角点 + 稠密视差反投影）
#   作用：由极线对齐后的对应点恢复左相机坐标系下的三维点 (X,Y,Z)。
#   输入：matched=verify_alignment() 返回的校正点对、rect(P1,P2,Q)、
#         校正左右图与 SGBM 视差搜索范围。
#   输出：稀疏点打印统计；稠密视差/深度/三维点云保存到 CACHE_DIR。
#   关键点：triangulatePoints 收 P1/P2（3x4 投影矩阵）与校正图像素坐标，输出齐次点需除以 w；
#           Z = f·|Tx|/d（|Tx|=|1/Q[3,2]|）可与 reprojectImageTo3D 互相校验；
#           深度单位 = 标定时的棋盘边长 SQUARE，只有相对尺度，需已知尺度才能换算成米。
# ======================================================================
def triangulate_sparse(matched, rect):
    """用已知对应的棋盘角点做 cv2.triangulatePoints，并检验 Z=f*Tx/d。"""
    if matched is None:
        print('[三角测量] 无可用对应点，跳过稀疏三角测量（稠密部分仍会执行）。')
        return None
    pts_left, pts_right = matched
    homogeneous = cv2.triangulatePoints(
        rect['P1'], rect['P2'],
        pts_left.astype(np.float64).T, pts_right.astype(np.float64).T)  # (4, N)
    points_3d = (homogeneous[:3] / homogeneous[3]).T          # (N, 3)

    fx = rect['P1'][0, 0]
    baseline = abs(1.0 / rect['Q'][3, 2])
    disparity = pts_left[:, 0] - pts_right[:, 0]
    z_from_q = fx * baseline / disparity
    z_diff = np.abs(points_3d[:, 2] - z_from_q)

    def reproject(proj_mat, points):
        tvec = np.array([proj_mat[0, 3] / proj_mat[0, 0], 0.0, 0.0])
        proj, _ = cv2.projectPoints(points.reshape(-1, 1, 3),
                                    np.zeros(3), tvec, proj_mat[:, :3], None)
        return proj.reshape(-1, 2)

    err_left = np.abs(reproject(rect['P1'], points_3d) - pts_left).mean()
    err_right = np.abs(reproject(rect['P2'], points_3d) - pts_right).mean()
    print(f'[三角测量-稀疏] {len(points_3d)} 个棋盘角点，'
          f'X∈[{points_3d[:, 0].min():.2f},{points_3d[:, 0].max():.2f}] '
          f'Y∈[{points_3d[:, 1].min():.2f},{points_3d[:, 1].max():.2f}] '
          f'Z∈[{points_3d[:, 2].min():.2f},{points_3d[:, 2].max():.2f}]')
    print(f'[三角测量-稀疏] Z 均值 {points_3d[:, 2].mean():.2f}（单位=棋盘边长 {SQUARE}）；'
          f'与 f·Tx/d 平均差 {z_diff.mean():.4f}，重投影误差 '
          f'左 {err_left:.3f}px / 右 {err_right:.3f}px')
    return points_3d


def compute_dense_triangulation(rect_left, rect_right, rect, num_disparities=96):
    """SGBM 求稠密视差，再用 Q 反投影成 3D，并保存伪彩图与点云。"""
    block_size = 5
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=num_disparities, blockSize=block_size,
        P1=8 * 3 * block_size ** 2, P2=32 * 3 * block_size ** 2,
        disp12MaxDiff=1, uniquenessRatio=10,
        speckleWindowSize=100, speckleRange=32,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disparity = sgbm.compute(rect_left, rect_right).astype(np.float32) / 16.0
    points_3d = cv2.reprojectImageTo3D(disparity, rect['Q'])

    x, y, w, h = rect['roi_left']
    z = points_3d[..., 2]
    yy, xx = np.indices(z.shape)
    valid = ((disparity > 0) & np.isfinite(z) & (z > 0)
             & (xx >= x) & (xx < x + w) & (yy >= y) & (yy < y + h))
    count = int(valid.sum())
    print(f'[三角测量-稠密] SGBM 视差 [0,{num_disparities})，有效点 {count}/{valid.size}')

    os.makedirs(CACHE_DIR, exist_ok=True)
    disp_vis = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)
    if count:
        p5, p95 = np.percentile(z[valid], [5, 95])
        print(f'[三角测量-稠密] Z 5%~95% 分位 [{p5:.2f}, {p95:.2f}]（单位=棋盘边长 {SQUARE}）')
        depth_vis = np.clip((z - p5) / (p95 - p5 + 1e-6) * 255, 0, 255).astype(np.uint8)
    else:
        depth_vis = np.zeros_like(disp_vis)
    depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
    disp_color[~valid] = 0
    depth_color[~valid] = 0

    cv2.imwrite(os.path.join(CACHE_DIR, 'disparity.png'), disp_color)
    cv2.imwrite(os.path.join(CACHE_DIR, 'depth.png'), depth_color)
    np.save(os.path.join(CACHE_DIR, 'points3d.npy'), points_3d.astype(np.float32))
    print(f'[输出] disparity.png / depth.png / points3d.npy 已保存到 {CACHE_DIR}')
    return disparity, points_3d


# ------------------------------ 输入 / 输出 ------------------------------
def load_input_pair(left_path, right_path):
    """命令行给了路径就读本地，否则用官方 left01/right01（含标定板，便于验证）。"""
    if left_path and right_path:
        img_left = cv2.imread(left_path, cv2.IMREAD_GRAYSCALE)
        img_right = cv2.imread(right_path, cv2.IMREAD_GRAYSCALE)
        if img_left is None or img_right is None:
            raise FileNotFoundError(f'读不出图片：{left_path} / {right_path}')
        return img_left, img_right
    return (cv2.imread(download_official('left01.jpg'), cv2.IMREAD_GRAYSCALE),
            cv2.imread(download_official('right01.jpg'), cv2.IMREAD_GRAYSCALE))


def save_results(rect_left, rect_right):
    """输出左右校正图，以及叠加水平参考线的拼接对比图（肉眼验收）。"""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(CACHE_DIR, 'rectified_left.png'), rect_left)
    cv2.imwrite(os.path.join(CACHE_DIR, 'rectified_right.png'), rect_right)
    pair = cv2.cvtColor(np.hstack([rect_left, rect_right]), cv2.COLOR_GRAY2BGR)
    height, width = rect_left.shape
    for y in range(40, height, 40):
        cv2.line(pair, (0, y), (2 * width - 1, y), (0, 255, 0), 1)
    cv2.line(pair, (width, 0), (width, height), (0, 0, 255), 1)
    cv2.imwrite(os.path.join(CACHE_DIR, 'rectified_pair.png'), pair)
    print(f'[输出] 三张结果图已保存到 {CACHE_DIR}')


def main():
    parser = argparse.ArgumentParser(description='双目极线校正 + 三角测量最简完整实现')
    parser.add_argument('--left', help='左图路径（与 --right 成对给出）')
    parser.add_argument('--right', help='右图路径')
    parser.add_argument('--calib', default=DEFAULT_CALIB, help='标定参数 yml/xml，默认读缓存')
    parser.add_argument('--alpha', type=float, default=1.0, help='0=裁黑边，1=保留全视场')
    parser.add_argument('--recalibrate', action='store_true', help='忽略缓存，重新标定')
    parser.add_argument('--num-disparities', type=int, default=96,
                        help='SGBM 最大视差搜索范围，须为 16 的倍数（默认 96）')
    args = parser.parse_args()
    if bool(args.left) != bool(args.right):
        parser.error('--left 与 --right 必须同时给出')
    if args.num_disparities <= 0 or args.num_disparities % 16 != 0:
        parser.error('--num-disparities 必须是大于 0 的 16 的倍数')

    # ---------------- 主流程：6 个必会步骤按序一次跑完 ----------------
    params = load_or_calibrate(args.calib, args.recalibrate)             # ★必会 1
    rect = compute_rectify_params(params, alpha=args.alpha)             # ★必会 2
    map_left, map_right = build_rectify_maps(params, rect)              # ★必会 3

    img_left, img_right = load_input_pair(args.left, args.right)
    if ((img_left.shape[1], img_left.shape[0]) != params['size']
            or img_right.shape != img_left.shape):
        raise ValueError(f'输入图 {img_left.shape[1]}x{img_left.shape[0]} 与标定分辨率 '
                         f'{params["size"]} 不一致；K 与分辨率绑定，缩放图需同步缩放 fx/fy/cx/cy')

    rect_left, rect_right = remap_pair(img_left, img_right,
                                       map_left, map_right)             # ★必会 4
    matched = verify_alignment(img_left, img_right, params, rect)       # ★必会 5
    triangulate_sparse(matched, rect)                                   # ★必会 6
    compute_dense_triangulation(rect_left, rect_right, rect,
                                args.num_disparities)                   # ★必会 6

    print(f'[参数] f={rect["P1"][0, 0]:.2f}, |Tx|={abs(1.0 / rect["Q"][3, 2]):.3f}, '
          f'roi_left={rect["roi_left"]}, roi_right={rect["roi_right"]}')
    save_results(rect_left, rect_right)


if __name__ == '__main__':
    main()
