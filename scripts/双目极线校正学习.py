"""
双目极线校正（循序渐进启发式学习版）

目标：
    把"两张相机拍的图"变成"同一个点在左右图里位于同一行"，
    并搞清楚这件事为什么能让立体匹配从二维搜索退化成一维搜索。

核心（只多了一步"两个相机"）：
    1. 相机标定.py 里已经求过单个相机的 K、dist；这里再求左右相机之间的 R、T
    2. cv2.stereoRectify 把两个相机各自"虚拟旋转"到光轴平行，输出 R1/R2/P1/P2/Q
    3. initUndistortRectifyMap + remap 把图像重采样到这个虚拟相机上
    4. 校正后：极线水平、同一极线在左右图共用一个 y，视差 d = xL - xR，
       深度 Z = -f*Tx/d（负号来自 Q 的定义，写成 +f*Tx/d 会得到负深度）

数据（OpenCV 官方图片，不是自己造的）：
    opencv/samples/data/stereo_calib.xml 列出的 left01~left14 / right01~right14 棋盘图对，
    官方样例 opencv/samples/cpp/stereo_calib.cpp 做 stereoCalibrate + stereoRectify 用的
    就是这一批（注意官方清单里没有第 10 对）。首次运行自动下载并缓存到 data/stereo_calib/。
    棋盘内角点 (9, 6)、格边长默认为 1.0，与官方 cpp 的 -w=9 -h=6 -s=1.0 完全一致。

步骤（每一步都先抛问题 -> 动手验证 -> 下结论 -> 留一个可以自己改的实验）：
    dm01  观察：同一个棋盘角点，在右图里还在同一行吗？
    dm02  标定：从各自的 K/D 到两相机之间的 R/T/E/F
    dm03  极线：验证 x2^T F x1 ≈ 0，并亲眼看到"极线是斜的"
    dm04  拆解：stereoRectify 的 7 个返回值分别在说什么
    dm05  校正：remap 出图 + 水平线 + |Δy| 的定量对比
    dm06  收益：视差图与 Z = -f*Tx/d
    dm07  自检：alpha / flags / 常见坑
    dm08  进阶：没有内参时，用 F + stereoRectifyUncalibrated 也能校正（默认不跑）
    dm09  三角测量：合成 3D 真值 -> 投影成左右像点 -> triangulatePoints 还原并验误差
          （本步参数从 data/stereo_rectify_min/calibration.yml 读取，不重新标定）

必会关键代码（正文中用 # ★必会 K0~K8 标出，建议按顺序默写一遍）：
    K0  prepare_data / align_order       左右角点必须一一对应，错序则后面全错
    K1  calibrate                       cv2.stereoCalibrate(...) -> R, T, E, F
    K2  dm03                            cv2.undistortPoints + cv2.computeCorrespondEpilines
    K3  rectify                         cv2.stereoRectify(...) -> R1, R2, P1, P2, Q
    K4  rectify / rectified_first_pair  cv2.initUndistortRectifyMap + cv2.remap
    K5  rectified_corners（dm05 用）    cv2.undistortPoints(pts, K, D, None, R1, P1) 量化 |Δy|
    K6  dm06                            Q 里的 Tx、f 与 Z = -f*Tx/d（或 reprojectImageTo3D）
    K7  dm06                            cv2.StereoSGBM_create(...).compute(...) / 16
    K8  dm09                            cv2.triangulatePoints(PL, PR, uv_l, uv_r) 还原 3D
    其余（下载、画图、alpha 对比、dm08 无内参校正）是辅助 / 选学，先跑通主干即可。

运行说明：
    1. 装依赖：pip install opencv-python numpy matplotlib
       （已在 Python 3.14 / OpenCV 5.0 / NumPy 2.5 / Matplotlib 3.11 上实跑通过）
    2. 在 PyCharm 里直接 Run（逐步弹窗看图），或命令行：
           python 双目极线校正学习.py --no-show    # 只存图不弹窗，适合批量跑
    3. 首次运行会联网下载 26 张官方图到 data/stereo_calib/，之后走本地缓存；
       离线时手动把 leftXX.jpg / rightXX.jpg 放进该目录即可（编号见 PAIR_IDS）。
    4. 想单看某一步，把 main() 里其他 dmXX() 注释掉即可；数据层用了 lru_cache，
       单独跑 dm05 也会自动补齐标定结果，不会重复下载/标定。
       dm08 是选学实验，去掉 main() 里的注释才会运行并生成第 7 张图。
    5. 结果图在 data/stereo_rectify_learn/（01~06，打开 dm08 才有 07），不污染源图目录。
    6. 换自己的双目数据：至少 3 对同步棋盘图，改 PATTERN / SQUARE / PAIR_IDS；
       K 与分辨率绑定，图缩放过要同步缩放 fx/fy/cx/cy（dist 不变）。
"""
import os
import sys
import urllib.request
from functools import lru_cache

import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ------------------------------------------------------------------
# CONFIG：换数据 / 换参数只改这里
# ------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, 'data', 'stereo_calib')            # 官方图对缓存目录
OUT_DIR = os.path.join(HERE, 'data', 'stereo_rectify_learn')     # 每步的结果图目录
CALIB_FILE = os.path.join(HERE, 'data', 'stereo_rectify_min', 'calibration.yml')  # 已有双目标定参数

# GitHub 主源 + jsDelivr 镜像；下载失败会自动换源。也可手动把官方图放进 DATA_DIR
OFFICIAL_BASES = (
    'https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/',
    'https://cdn.jsdelivr.net/gh/opencv/opencv@4.x/samples/data/',
)
PAIR_IDS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14)  # 官方 stereo_calib.xml 的编号，没有 10
PATTERN = (9, 6)          # 内角点 (列, 行)，不是方格数；官方 -w=9 -h=6
SQUARE = 1.0              # 棋盘格边长，官方 -s=1.0；单位只缩放 |T| 和 Z，不影响 R 与极线
ALPHA = 0.0               # stereoRectify 的裁剪系数：0=裁掉黑边，1=保留全部视场（有黑角）
SHOW = True               # 是否 plt.show()；命令行加 --no-show 可关闭

# 与官方 stereo_calib.cpp 一致的角点 flags（不加 FAST_CHECK，避免个别图被误判为没有棋盘）
DET_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
CALIB_CRITERIA = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-5)


# ------------------------------------------------------------------
# 通用小工具
# ------------------------------------------------------------------
def step(n, title, question):
    """每一步的固定三段式开头：提出问题，再动手。"""
    print('\n' + '=' * 72)
    print(f'第 {n} 步：{title}')
    print(f'想一想：{question}')
    print('=' * 72)


def show_or_save(fig, name):
    """统一存图 + 可选的弹窗。批量跑必须 close，否则 figure 累积吃内存并告警。"""
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, name), dpi=140, bbox_inches='tight')
    print(f'  -> 图已保存: data/stereo_rectify_learn/{name}')
    if SHOW:
        plt.show()
    plt.close(fig)


def read_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f'读不出图片：{path}')
    return img


def hlines(ax, height, gap=40, color='lime'):
    """等间距水平参考线：极线校正有没有生效，看一眼这些线就够了。"""
    for y in range(gap, height, gap):
        ax.axhline(y, color=color, lw=0.7, alpha=0.65)


# ------------------------------------------------------------------
# 数据层：下载官方图对 -> 检测角点 -> 标定 -> 求校正参数
#   lru_cache 只做一件事：让每个 dmXX 都能独立运行，又不重复下载/标定
# ------------------------------------------------------------------
def download_official(name):
    """下载单张官方图；已有缓存就跳过。用 JPEG 魔数 + imread 双重校验，防止把 404 页面当图片。"""
    dst = os.path.join(DATA_DIR, name)
    if os.path.isfile(dst) and cv2.imread(dst) is not None:
        return dst
    os.makedirs(DATA_DIR, exist_ok=True)
    last = None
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
        except Exception as e:            # 网络问题换下一个源，不静默吞掉
            last = e
    raise RuntimeError(f'下载官方图片 {name} 失败：{last}\n'
                       f'也可以手动从 OpenCV 仓库 samples/data/ 下载后放到 {DATA_DIR}')


@lru_cache(maxsize=1)
def official_pairs():
    """返回 ((left_path, right_path), ...)，只保留左右都下载成功的对。"""
    pairs, failed = [], []
    for i in PAIR_IDS:
        try:
            lp = download_official(f'left{i:02d}.jpg')
            rp = download_official(f'right{i:02d}.jpg')
            pairs.append((lp, rp))
        except RuntimeError as e:
            failed.append(f'{i:02d}')
            print(f'[下载失败] {e}')
    if failed:
        print(f'[跳过 {len(failed)} 对] {", ".join(failed)}')
    if len(pairs) < 3:
        raise RuntimeError(f'可用图对只有 {len(pairs)} 对，双目标定至少需要 3 对（且姿态要杂）')
    print(f'OpenCV 官方图对：{len(pairs)} 组，目录 {DATA_DIR}')
    return tuple(pairs)


def make_object_points():
    """棋盘平面上 54 个内角点的 3D 坐标 (N, 3)，Z 恒为 0。"""
    col, row = np.meshgrid(np.arange(PATTERN[0]), np.arange(PATTERN[1]))
    pts = np.stack([col.ravel(), row.ravel(), np.zeros(PATTERN[0] * PATTERN[1])], axis=1)
    return (pts * SQUARE).astype(np.float32)


def find_corners(gray):
    """找内角点 + 亚像素精修，统一成 (N, 2) float32；没找到返回 None。"""
    found, corners = cv2.findChessboardCorners(gray, PATTERN, flags=DET_FLAGS)
    if not found:
        return None
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), SUBPIX_CRITERIA)
    return corners.reshape(-1, 2).astype(np.float32)


def align_order(pts_l, pts_r):
    """经典坑：findChessboardCorners 在左右图可能从不同角开始（相当于 180° 旋转）。

    两次检测的起点不一致时，第 j 个点就不是同一个角点，后面算出来的 R/T/F 全是错的。
    比较"正序"和"逆序"的位移，取更小的那个作为对应关系。
    """
    # ★必会 K0：左右角点必须一一对应，否则 R/T/F 全错（双目最简单也最致命的坑）
    fwd = float(np.abs(pts_l - pts_r).mean())
    rev = float(np.abs(pts_l - pts_r[::-1]).mean())
    if rev < fwd:
        print(f'  [角点顺序] 检测到左右起点不一致（正序差 {fwd:.1f}px，逆序差 {rev:.1f}px），已翻转右图角点')
        return pts_l, pts_r[::-1].copy()
    return pts_l, pts_r


@lru_cache(maxsize=1)
def prepare_data():
    """下载 + 检测。返回 (objpts, pts_l, pts_r, size, 第一对灰度图, 第一对角点)。"""
    pairs = official_pairs()
    objp = make_object_points()
    objs, pts_l, pts_r, skipped = [], [], [], []
    first = None
    size = None
    for lp, rp in pairs:
        gl, gr = read_gray(lp), read_gray(rp)
        if size is None:
            size = (gl.shape[1], gl.shape[0])
        elif (gl.shape[1], gl.shape[0]) != size or gr.shape != gl.shape:
            raise ValueError(f'{os.path.basename(lp)} 尺寸不一致；K 只能对应一个分辨率')
        pl, pr = find_corners(gl), find_corners(gr)
        if pl is None or pr is None:
            skipped.append(os.path.basename(lp))
            continue
        pl, pr = align_order(pl, pr)
        objs.append(objp)              # 板是刚性的：每对图共用同一份 3D 点
        pts_l.append(pl)
        pts_r.append(pr)
        if first is None:
            first = (gl, gr, pl, pr)
    if skipped:
        print(f'[跳过 {len(skipped)} 对未检出棋盘] {", ".join(skipped)}')
    if len(objs) < 3:
        raise RuntimeError(f'成功检出的图对只有 {len(objs)} 对，至少需要 3 对')
    print(f'角点检测：成功 {len(objs)}/{len(pairs)} 对，分辨率 {size[0]}x{size[1]}，'
          f'每对 {objs[0].shape[0]} 个点')
    return tuple(objs), tuple(pts_l), tuple(pts_r), size, first


@lru_cache(maxsize=1)
def calibrate():
    """先各自单目标定，再固定内参求两相机之间的 R/T/E/F（只读 dict）。"""
    objs, pts_l, pts_r, size, first = prepare_data()
    # 1. 单目标定：和 相机标定.py 完全一样，只是要做两次
    rms_l, K1, D1, _, _ = cv2.calibrateCamera(list(objs), list(pts_l), size, None, None)
    rms_r, K2, D2, _, _ = cv2.calibrateCamera(list(objs), list(pts_r), size, None, None)
    # 2. 联合标定：CALIB_FIX_INTRINSIC = 固定上面求出的 K/D，只优化 R/T。
    #    这也是 stereoCalibrate 的默认行为；工程上先用单目标定锁住内参，通常更稳。
    # ★必会 K1：双目标定的唯一入口，拿到两相机之间的 R/T/E/F（flags 决定是否同时优化内参）
    rms, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        list(objs), list(pts_l), list(pts_r), K1, D1, K2, D2, size,
        flags=cv2.CALIB_FIX_INTRINSIC, criteria=CALIB_CRITERIA)
    # ★必会 K1（本机 OpenCV 5.x 实测的坑）：stereoRectify 要求 T 是 (3,1) 列向量，
    # ravel 成 (3,) 会在内部 gemm 断言 a_size.width == len，4.x 上倒是能跑
    return {'K1': K1, 'D1': np.asarray(D1).ravel(), 'K2': K2,
            'D2': np.asarray(D2).ravel(), 'R': R, 'T': np.asarray(T).reshape(3, 1),
            'E': E, 'F': F, 'rms_l': rms_l, 'rms_r': rms_r, 'rms': rms,
            'size': size, 'objs': objs, 'pts_l': pts_l, 'pts_r': pts_r,
            'first': first}


@lru_cache(maxsize=1)
def load_calibration_from_file(path=CALIB_FILE):
    """从已有 yml 读取 K1/D1/K2/D2/R/T/image_size，字段与 calibrate() 常用键一致。"""
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise FileNotFoundError(f'打不开标定文件：{path}')
    try:
        names = ('K1', 'D1', 'K2', 'D2', 'R', 'T', 'image_size')
        raw = {name: fs.getNode(name).mat() for name in names}
    finally:
        fs.release()
    missing = [name for name, value in raw.items() if value is None]
    if missing:
        raise ValueError(f'标定文件缺少节点：{missing}；需含 K1/D1/K2/D2/R/T/image_size')
    return {
        'K1': np.asarray(raw['K1'], np.float64).reshape(3, 3),
        'D1': np.asarray(raw['D1'], np.float64).ravel(),
        'K2': np.asarray(raw['K2'], np.float64).reshape(3, 3),
        'D2': np.asarray(raw['D2'], np.float64).ravel(),
        'R': np.asarray(raw['R'], np.float64).reshape(3, 3),
        'T': np.asarray(raw['T'], np.float64).reshape(3, 1),
        'size': tuple(int(v) for v in np.asarray(raw['image_size']).ravel()),
    }


@lru_cache(maxsize=1)
def rectify():
    """stereoRectify + 两张 remap 表（只读 dict）。"""
    c = calibrate()
    # ★必会 K3：极线校正最核心的 API —— 把两个相机虚拟旋转到光轴平行，
    #           输出 R1/R2（怎么转）、P1/P2（共用内参 + 基线）、Q（视差 -> 深度）
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        c['K1'], c['D1'], c['K2'], c['D2'], c['size'], c['R'], c['T'],
         alpha=ALPHA)
    # R1/R2 是"相机怎么转"，不是"图像怎么 warp"；真正的像素映射由这两张表生成
    # ★必会 K4：R 是"相机怎么转"，这两张表才是"像素怎么搬"（去畸变+旋转+换内参一次做完）
    map_l1, map_l2 = cv2.initUndistortRectifyMap(
        c['K1'], c['D1'], R1, P1, c['size'], cv2.CV_16SC2)
    map_r1, map_r2 = cv2.initUndistortRectifyMap(
        c['K2'], c['D2'], R2, P2, c['size'], cv2.CV_16SC2)
    return {'R1': R1, 'R2': R2, 'P1': P1, 'P2': P2, 'Q': Q,
            'roi1': roi1, 'roi2': roi2,
            'map_l': (map_l1, map_l2), 'map_r': (map_r1, map_r2)}


@lru_cache(maxsize=1)
def rectified_first_pair():
    """第一对图做 remap，后面的可视化都用它。"""
    gl, gr, _, _ = calibrate()['first']
    r = rectify()
    # ★必会 K4（续）：真正出图的重采样；前面所有矩阵都只为这一行服务
    rect_l = cv2.remap(gl, *r['map_l'], cv2.INTER_LINEAR)
    rect_r = cv2.remap(gr, *r['map_r'], cv2.INTER_LINEAR)
    return rect_l, rect_r


@lru_cache(maxsize=1)
def rectified_corners():
    """第一对角点映射到校正图坐标：dm05 量化 |Δy|、dm06 估计视差范围共用。"""
    c, r = calibrate(), rectify()
    pl, pr = c['first'][2], c['first'][3]
    # ★必会 K5：点也走同一套 R1+P1 变换 -> 得到校正图坐标，才能用 |Δy| 定量验收
    #           注意传 R/P 而不是老的 K：校正图的几何属于 P1/P2，不属于 K1/K2
    #           比"在校正图上重新检测角点"更准：少了重采样与二次检测的噪声
    pl_r = cv2.undistortPoints(pl.reshape(-1, 1, 2), c['K1'], c['D1'], None,
                               r['R1'], r['P1']).reshape(-1, 2)
    pr_r = cv2.undistortPoints(pr.reshape(-1, 1, 2), c['K2'], c['D2'], None,
                               r['R2'], r['P2']).reshape(-1, 2)
    return pl_r, pr_r


# ------------------------------------------------------------------
# 第 1 步：先看清"问题"长什么样
# ------------------------------------------------------------------
def dm01():
    """同一个角点在左右图的 y 不一样，而且不同点偏得还不一样。"""
    step(1, '观察原始立体对：同一行搜索为什么不行',
         '如果逐行扫描右图去找左图某个点的匹配点，能找对吗？')
    gl, gr, pl, pr = prepare_data()[4]
    dy = np.abs(pl[:, 1] - pr[:, 1])
    print(f'第一对图 {gl.shape[1]}x{gl.shape[0]}，54 个配对角点的 |Δy|：'
          f'均值 {dy.mean():.2f}px，中位 {np.median(dy):.2f}px，最大 {dy.max():.2f}px')
    print('注意：偏差不是常数 -> 不能用"右图整体上下平移几像素"糊弄过去。')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, img, pts, title in zip(axes, (gl, gr), (pl, pr), ('左图（左相机）', '右图（右相机）')):
        ax.imshow(img, cmap='gray', vmin=0, vmax=255)
        ax.scatter(pts[:, 0], pts[:, 1], s=10, facecolors='none', edgecolors='red', lw=0.8)
        hlines(ax, img.shape[0])
        ax.set_title(title)
        ax.axis('off')
    # 挑 3 个角点，在左右图用同色标出来，肉眼比对它们相对水平线的位置
    for idx, color in zip((0, 26, 53), ('cyan', 'magenta', 'orange')):
        axes[0].scatter(*pl[idx], s=55, c=color, edgecolors='white')
        axes[1].scatter(*pr[idx], s=55, c=color, edgecolors='white')
    show_or_save(fig, '01_原始立体对.png')
    print('结论：同一个点在右图里既不在同一行，偏移量还随位置变化；'
          '二维匹配不仅慢，还容易匹配错。')
    print('试一试：把 PAIR_IDS 只留一对，看看 dm02 的 RMS 会不会明显变差（姿态数量不够）。')


# ------------------------------------------------------------------
# 第 2 步：标定，从 K/D 到 R/T/E/F
# ------------------------------------------------------------------
def dm02():
    """把 相机标定.py 的单目结果扩展成双目，并用公式自检 R/T/E/F。"""
    step(2, '双目标定：左右相机的相对位姿',
         '除了各自的 K、dist，还缺什么才能算出"右图的对应点应该在哪条线上"？')
    c = calibrate()
    # 打印和构造 [T]× 时用一维；传给 OpenCV 的仍是 calibrate() 里的 (3,1) 列向量
    R, T, E, F = c['R'], np.asarray(c['T']).ravel(), c['E'], c['F']
    print(f'单目标定 RMS：左 {c["rms_l"]:.3f}px，右 {c["rms_r"]:.3f}px'
          f'（和 相机标定.py 是同一个量）')
    print(f'双目联合标定 RMS：{c["rms"]:.3f}px')
    print(f'R 是否正交：|R R^T - I| = {np.linalg.norm(R @ R.T - np.eye(3)):.2e}，det(R) = {np.linalg.det(R):.6f}')
    print(f'T = {np.round(T, 3)}，|T| = {np.linalg.norm(T):.3f}（单位 = 棋盘格边长 {SQUARE}）')
    print(f'  Tx = {T[0]:.3f}，|Ty| = {abs(T[1]):.3f}，|Tz| = {abs(T[2]):.3f}'
          '  -> 基线基本沿 x 轴，所以右图对应点主要往左偏')
    print(f'  Tx 符号 = {T[0]:+.3f}：官方这批图的 right 相机在 left 相机的 -x 侧'
          '（文件名与实际方位相反）')
    print('      因此校正后 d = xL - xR > 0；按 Q 的定义必须用 Z = -f*Tx/d，深度才是正的')

    # 用公式把三个矩阵串起来，而不是只把它们打印出来
    tx = np.array([[0, -T[2], T[1]], [T[2], 0, -T[0]], [-T[1], T[0], 0]])
    # E/F 都是齐次矩阵：允许差任意非零倍数（包括负号），只能比"方向"，不能比矩阵差
    abs_cos = lambda A, B: abs(np.sum(A * B) / (np.linalg.norm(A) * np.linalg.norm(B)))
    f_ideal = np.linalg.inv(c['K2']).T @ E @ np.linalg.inv(c['K1'])
    print(f'[自检] |cos(E, [T]×R)| = {abs_cos(E, tx @ R):.6f}（接近 1 才对）')
    print(f'[自检] |cos(F, K2^-T E K1^-1)| = {abs_cos(F, f_ideal):.6f}（接近 1 才对）')
    print('       F 定义在"已去畸变、但仍是像素单位"的坐标上；'
          '这正是官方 stereo_calib.cpp 先 undistortPoints 再算极线误差的原因。')
    print('结论：K/D 描述每个相机自己，R/T 描述两个相机之间；E 与 F 把后者写成极线约束。')
    print('试一试：把 flags 改成 cv2.CALIB_USE_INTRINSIC_GUESS（内参跟着一起优化），'
          '比较 RMS 与 Tx 的变化。')


# ------------------------------------------------------------------
# 第 3 步：极线约束已经存在，但极线是斜的
# ------------------------------------------------------------------
def dm03():
    """验证 x2^T F x1 ≈ 0，并把几条极线画出来看它到底有多斜。"""
    step(3, '对极约束：约束早就有，为什么还要校正',
         'F 已经能把匹配点限制在一条线上了，那极线校正到底在改什么？')
    c = calibrate()
    gl, gr, pl, pr = c['first']
    K1, D1, K2, D2, F = c['K1'], c['D1'], c['K2'], c['D2'], c['F']
    w, h = c['size']

    # F 与 undistortPoints 属于同一套"无畸变"坐标系，所以先把点去畸变
    # ★必会 K2：F 认的是"无畸变坐标"，先用 undistortPoints 把原始像素点搬过去
    pl_u = cv2.undistortPoints(pl.reshape(-1, 1, 2), K1, D1, P=K1).reshape(-1, 2)
    pr_u = cv2.undistortPoints(pr.reshape(-1, 1, 2), K2, D2, P=K2).reshape(-1, 2)
    # ★必会 K2：极线方程 ax+by+c=0；whichImage=1 表示"点在左图，求右图极线"
    lines_r = cv2.computeCorrespondEpilines(pl_u.reshape(-1, 1, 2), 1, F).reshape(-1, 3)
    lines_l = cv2.computeCorrespondEpilines(pr_u.reshape(-1, 1, 2), 2, F).reshape(-1, 3)

    # 点到极线的几何距离（a²+b² 已归一化，直接点乘即可），单位 px
    dist_r = np.abs(np.sum(lines_r * np.c_[pr_u, np.ones(len(pr_u))], axis=1))
    dist_l = np.abs(np.sum(lines_l * np.c_[pl_u, np.ones(len(pl_u))], axis=1))
    dist_raw = np.abs(np.sum(lines_r * np.c_[pr, np.ones(len(pr))], axis=1))
    print(f'对极约束 |点线距离|：去畸变点左->右 均值 {dist_r.mean():.3f}px，'
          f'右->左 均值 {dist_l.mean():.3f}px（都该 < 1px）')
    print(f'对照：拿未去畸变的原始角点去算 = {dist_raw.mean():.3f}px'
          '  -> 坐标系用错，误差立刻变大')
    slopes = np.array([-a / b for a, b, _ in lines_r if abs(b) > 1e-6])
    print(f'右图 {len(slopes)} 条极线的斜率：均值 {slopes.mean():+.4f}，'
          f'范围 [{slopes.min():+.4f}, {slopes.max():+.4f}]，最大倾角 '
          f'{np.degrees(np.arctan(np.abs(slopes).max())):.2f}°')
    dy0 = np.abs(pl[:, 1] - pr[:, 1]).mean()
    print(f'把斜率换算成画面尺度：横跨 {w}px，极线上下漂移约 '
          f'{abs(slopes.mean()) * w:.1f}px，正好对上第 1 步的 |Δy| 均值 {dy0:.1f}px')
    print('关键：极线既不是水平线（斜率不为 0），也不是所有点共用一条斜线；'
          '匹配得逐点算极线、沿斜线搜索，没法用"同一行"统一扫描。')

    # 画在 cv2.undistort 出来的无畸变图上，坐标与 undistortPoints 一致
    right_und = cv2.undistort(gr, K2, D2)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].imshow(cv2.undistort(gl, K1, D1), cmap='gray', vmin=0, vmax=255)
    axes[0].set_title('左图（去畸变）：选 4 个点')
    axes[1].imshow(right_und, cmap='gray', vmin=0, vmax=255)
    axes[1].set_title('右图：这 4 个点对应的极线')
    for idx, color in zip((2, 17, 31, 48), ('cyan', 'magenta', 'orange', 'yellow')):
        axes[0].scatter(*pl_u[idx], s=60, c=color, edgecolors='black')
        axes[1].scatter(*pr_u[idx], s=60, c=color, edgecolors='black')
        a, b, cc = lines_r[idx]
        if abs(b) > 1e-6:
            axes[1].plot([0, w - 1], [-(cc + a * 0) / b, -(cc + a * (w - 1)) / b],
                         color=color, lw=1.4)
        else:
            axes[1].axvline(-cc / a, color=color, lw=1.4)
    for ax in axes:
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        hlines(ax, h, gap=80, color='lime')
        ax.axis('off')
    show_or_save(fig, '02_未校正极线.png')
    print('结论：F 把"面搜索"变成"线搜索"，但线是斜的；'
          '校正要做的是让所有极线变成同一条条水平线。')
    print('试一试：把 flags 里的 CALIB_ZERO_DISPARITY 去掉（dm04），'
          '看主点还对齐不对齐。')


# ------------------------------------------------------------------
# 第 4 步：拆开 stereoRectify 的输出
# ------------------------------------------------------------------
def dm04():
    """R1/R2/P1/P2/Q 逐个解释，并用数值验证它们之间的关系。"""
    step(4, '拆解 stereoRectify 的 7 个返回值',
         '如果只是想得到两张校正图，为什么 OpenCV 还要返回 P1/P2/Q 这些矩阵？')
    c, r = calibrate(), rectify()
    R1, R2, P1, P2, Q = r['R1'], r['R2'], r['P1'], r['P2'], r['Q']
    print(f'R1 / R2：两个 3x3 旋转（|R1 R1^T - I| = '
          f'{np.linalg.norm(R1 @ R1.T - np.eye(3)):.2e}）'
          '  -> 虚拟旋转相机，不是图像 warp 矩阵')
    print(f'P1 =\n{np.round(P1, 2)}')
    print(f'P2 =\n{np.round(P2, 2)}')
    print(f'  P1/P2 的 3x3 内参块相同？{np.allclose(P1[:, :3], P2[:, :3])}'
          '  -> 校正后两个相机"共用一个 K"，这是极线水平的前提')
    print(f'  P1[0,2] = {P1[0, 2]:.2f}, P2[0,2] = {P2[0, 2]:.2f}'
          '  -> CALIB_ZERO_DISPARITY 让主点对齐，视差只需在 x 上找')
    f, tx = P1[0, 0], -1.0 / Q[3, 2]
    print(f'  f = P1[0,0] = {f:.2f}, Tx = -1/Q[3,2] = {tx:.3f}')
    print(f'  f*Tx = {f * tx:.2f}，P2[0,3] = {P2[0, 3]:.2f}'
          '  -> 绝对值相等，符号由 T 的方向决定')
    print(f'Q =\n{np.round(Q, 4)}')
    print(f'  Q[3,2] = -1/Tx，Q[2,3] = f；主点对齐时 Z = -f*Tx/d = {-f * tx:.2f}/d'
          f'（负号来自 Q 的定义；单位同棋盘格边长 {SQUARE}）')
    print(f'有效区域 roi1 = {r["roi1"]}, roi2 = {r["roi2"]}'
          '  -> 黑边外的像素不要拿去做匹配')
    print('结论：R 决定"转到哪"，P 决定"用哪个内参重新投影"，Q 把视差翻译成深度。')
    print('试一试：把 ALPHA 改成 1.0 重跑，观察 P1 的主点与 f 怎么变（第 7 步会对比）。')


# ------------------------------------------------------------------
# 第 5 步：真出图，并用数字证明 y 对齐了
# ------------------------------------------------------------------
def dm05():
    """remap + 水平线，再用 undistortPoints 量化 |Δy| 的改善。"""
    step(5, '生成校正图：让对应点落在同一行',
         '怎么用一个数字（而不是"看着挺齐"）证明校正成功了？')
    c, r = calibrate(), rectify()
    gl, gr, pl, pr = c['first']
    rect_l, rect_r = rectified_first_pair()
    w, h = c['size']

    # 校正前 / 校正后各画一张左右拼接图，绿线是同一批 y
    canvas_before = np.hstack([gl, gr])
    canvas_after = np.hstack([rect_l, rect_r])
    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    for ax, canvas, title in zip(axes, (canvas_before, canvas_after),
                                 ('校正前：对应点上下错开', '校正后：对应点落在同一条水平线上')):
        ax.imshow(canvas, cmap='gray', vmin=0, vmax=255)
        ax.axvline(w, color='red', lw=1)
        for y in range(40, h, 40):
            ax.plot([0, 2 * w - 1], [y, y], color='lime', lw=0.7, alpha=0.65)
        ax.set_title(title)
        ax.axis('off')
    show_or_save(fig, '03_校正前后对比.png')

    # 从缓存取校正图坐标，具体实现见 rectified_corners() 里的 ★必会 K5
    # 用 undistortPoints 而不是"在校正图上重新检测角点"：少了重采样与二次检测噪声
    pl_r, pr_r = rectified_corners()
    dy_before = np.abs(pl[:, 1] - pr[:, 1])
    dy_after = np.abs(pl_r[:, 1] - pr_r[:, 1])
    print(f'|Δy| 校正前：均值 {dy_before.mean():.3f}px，最大 {dy_before.max():.3f}px')
    print(f'|Δy| 校正后：均值 {dy_after.mean():.3f}px，最大 {dy_after.max():.3f}px')
    print(f'视差 d = xL - xR：均值 {(pl_r[:, 0] - pr_r[:, 0]).mean():.2f}px，'
          f'且全部 {"为正" if np.all(pl_r[:, 0] > pr_r[:, 0]) else "存在非正值（注意匹配顺序）"}')

    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, max(dy_before.max(), dy_after.max(), 1), 30)
    ax.hist(dy_before, bins=bins, alpha=0.7, label='校正前 |Δy|')
    ax.hist(dy_after, bins=bins, alpha=0.7, label='校正后 |Δy|')
    ax.set_xlabel('左右对应点的纵坐标差 (px)')
    ax.set_ylabel('角点个数')
    ax.set_title('极线校正的定量证据')
    ax.legend()
    ax.grid(alpha=0.4)
    show_or_save(fig, '04_y残差分布.png')
    print('结论：|Δy| 压到亚像素级，匹配从"沿斜线找"变成"同一行找"，搜索维度降一维。')
    print('试一试：把 r["R1"] 错填成 r["R2"] 再算一遍 |Δy|，体会 R1/P1 必须配套。')


# ------------------------------------------------------------------
# 第 6 步：校正带来的直接收益 —— 视差与深度
# ------------------------------------------------------------------
def dm06():
    """同一个 SGBM，喂校正图 vs 喂原图；再用 Q 把视差换成深度。"""
    step(6, '收益：视差图与 Z = -f * Tx / d',
         '为什么所有立体匹配算法都要求输入先做极线校正？')
    c, r = calibrate(), rectify()
    gl, gr, _, _ = c['first']
    rect_l, rect_r = rectified_first_pair()

    # numDisparities 必须覆盖真实视差范围，且是 16 的倍数：
    # 写死 96 时角点视差约 114px 会被截断，视差图和深度统计都不可信
    pl_r, pr_r = rectified_corners()
    d_corners = pl_r[:, 0] - pr_r[:, 0]
    num_disp = int(np.clip(np.ceil(d_corners.max() / 16.0) * 16, 16, 256))
    print(f'角点视差 {d_corners.min():.1f}~{d_corners.max():.1f}px '
          f'-> numDisparities = {num_disp}（16 的倍数且覆盖真实视差）')
    # ★必会 K7：立体匹配器只沿"同一行"搜对应点，这正是必须先做极线校正的原因
    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=num_disp, blockSize=5,
                                 P1=8 * 5 ** 2, P2=32 * 5 ** 2, disp12MaxDiff=1,
                                 uniquenessRatio=10, speckleWindowSize=100, speckleRange=2)
    # SGBM 输出是 1/16 像素定点的 int16，除以 16 才是真实视差
    disp_raw = sgbm.compute(gl, gr).astype(np.float32) / 16.0
    disp_rect = sgbm.compute(rect_l, rect_r).astype(np.float32) / 16.0
    print(f'有效视差像素占比：原图 {np.mean(disp_raw > 0) * 100:.1f}%，'
          f'校正图 {np.mean(disp_rect > 0) * 100:.1f}%')
    print('（SGBM 内部只沿同一行搜索：喂未校正的图，几何假设就被破坏了。）')

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].imshow(gl, cmap='gray', vmin=0, vmax=255)
    axes[0].set_title('输入：校正后左图')
    for ax, disp, title in zip(axes[1:], (disp_raw, disp_rect),
                               ('直接对原图算视差', '对校正图算视差')):
        ax.imshow(disp, cmap='viridis', vmin=0, vmax=num_disp)
        ax.set_title(title)
    for ax in axes:
        ax.axis('off')
    show_or_save(fig, '05_视差对比.png')

    # ★必会 K6：Q[3,2] = -1/Tx、P1[0,0] = f；主点对齐时 Z = -f*Tx/d = f/(Q[3,2]*d)
    #           负号来自 Q 的定义（W = -d/Tx + ...），写成 +f*Tx/d 会得到负深度
    #           通用情况（cx1 != cx2）别手写公式，直接用 cv2.reprojectImageTo3D(disp, Q)
    f, tx = r['P1'][0, 0], -1.0 / r['Q'][3, 2]
    valid = disp_rect > 0
    z_simple = -f * tx / np.maximum(disp_rect, 1e-3)
    print(f'深度 Z = {-f * tx:.2f} / d，有效像素的 Z 中位数 = '
          f'{np.median(z_simple[valid]):.2f}（单位 = 棋盘格边长 {SQUARE}；'
          f'官方 -s=1.0 是相对单位，量出实际边长后同比缩放）')
    if hasattr(cv2, 'reprojectImageTo3D'):
        xyz = cv2.reprojectImageTo3D(disp_rect, r['Q'])
        diff = np.abs(xyz[..., 2][valid] - z_simple[valid])
        print(f'[自检] reprojectImageTo3D 的 Z 与 -f*Tx/d 的中位差 = {np.median(diff):.2e}'
              '（主点对齐时应接近 0；通用情况一律用 reprojectImageTo3D）')
    print('结论：有了校正 + Q，d 才既是一维搜索结果，又是可以直接换算成深度的物理量。')
    print('试一试：把 num_disp 手动改回 96，看有效视差像素占比和深度中位数怎么变。')


# ------------------------------------------------------------------
# 第 7 步：自检与调参
# ------------------------------------------------------------------
def dm07():
    """alpha 对比 + 把常见坑列成可以逐条核对的清单。"""
    step(7, '自检：alpha、flags 与常见坑',
         '为什么有人校正完画面边上多出一大块黑边，有人却几乎没有？')
    c = calibrate()
    size = c['size']
    print('alpha 只影响"要视场还是要黑边"，不改变 R/T，也不改变 y 是否对齐：')
    for a in (0.0, 0.5, 1.0):
        R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
            c['K1'], c['D1'], c['K2'], c['D2'], size, c['R'], c['T'],
            flags=cv2.CALIB_ZERO_DISPARITY, alpha=a)
        print(f'  alpha={a:.1f}：f={P1[0, 0]:7.2f}  cx={P1[0, 2]:7.2f}  '
              f'cy={P1[1, 2]:7.2f}  roi1={roi1}')

    # alpha=1 保留全部视场，但四周会出现黑色无效区；把官方的有效 ROI 画出来
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        c['K1'], c['D1'], c['K2'], c['D2'], size, c['R'], c['T'],
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=1.0)
    m1, m2 = cv2.initUndistortRectifyMap(c['K1'], c['D1'], R1, P1, size, cv2.CV_16SC2)
    gl, _, _, _ = c['first']
    view = cv2.remap(gl, m1, m2, cv2.INTER_LINEAR)
    x, y, rw, rh = [int(v) for v in roi1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.imshow(view, cmap='gray', vmin=0, vmax=255)
    ax.add_patch(patches.Rectangle((x, y), rw, rh, fill=False, edgecolor='red', lw=2))
    ax.set_title('alpha=1：红框内才是有效像素')
    ax.axis('off')
    show_or_save(fig, '06_alpha有效区域.png')

    print('\n[踩坑清单] 结果不对时按这个顺序查：')
    print('  1. K 与分辨率绑定：图缩放过，fx/fy/cx/cy 要同乘倍率，dist 不变')
    print('  2. 角点顺序：左右图棋盘起点可能差 180°（prepare_data 里已自动处理）')
    print('  3. R1 配 P1、R2 配 P2；坐标换算、undistortPoints 一律用 P，不是老的 K')
    print('  4. R1/R2 是相机旋转，不是 warp 矩阵；图像必须走 initUndistortRectifyMap + remap')
    print('  5. 黑边/无效区：用 roi1/roi2 或 alpha=0 裁掉，别拿黑边去做匹配')
    print('  6. CALIB_ZERO_DISPARITY 让主点对齐，关掉后 cx1≠cx2，视差公式要多一项修正')
    print('  7. 棋盘图对是同一时刻拍的同一块板；换成普通场景图要先做特征匹配求对应点')
    print('  8. OpenCV 5.x 实测：T 必须是 (3,1) 列向量，传 ravel 后的 (3,) 会在 gemm 断言失败')
    print('试一试：把 dm04 的 flags 改成 0，打印 P1[0,2] 与 P2[0,2] 的差。')


# ------------------------------------------------------------------
# 第 8 步（进阶，默认不跑）：没有内参也能校正
# ------------------------------------------------------------------
def dm08():
    """（选学，不在必会清单）Hartley 方法：只用匹配点 + F，走 stereoRectifyUncalibrated。"""
    step(8, '进阶：没有 K/D 时的无标定校正',
         '只靠两图上的对应点，能不能也让极线水平？代价是什么？')
    c = calibrate()
    gl, gr, pl, pr = c['first']
    size = c['size']
    F, mask = cv2.findFundamentalMat(pl, pr, cv2.FM_RANSAC, 1.0, 0.99)
    if F is None or mask is None or mask.sum() < 8:
        print('F 估计失败（棋盘是平面，共面点估 F 容易退化）——这正是无标定方法的局限之一')
        return
    inl = mask.ravel().astype(bool)
    ok, H1, H2 = cv2.stereoRectifyUncalibrated(pl[inl], pr[inl], F, size)
    if not ok:
        print('stereoRectifyUncalibrated 失败：换一对图或增加匹配点再试')
        return
    # H1/H2 是"点怎么变换"；warpPerspective 内部会取逆，所以直接传 H 就对
    rect_l = cv2.warpPerspective(gl, H1, size)
    rect_r = cv2.warpPerspective(gr, H2, size)
    pl_h = cv2.perspectiveTransform(pl.reshape(-1, 1, 2), H1).reshape(-1, 2)
    pr_h = cv2.perspectiveTransform(pr.reshape(-1, 1, 2), H2).reshape(-1, 2)
    dy_before = np.abs(pl[:, 1] - pr[:, 1])
    dy_after = np.abs(pl_h[:, 1] - pr_h[:, 1])
    print(f'|Δy| 均值：{dy_before.mean():.3f}px -> {dy_after.mean():.3f}px'
          '（点变换后的残差，衡量极线是否水平）')
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.imshow(np.hstack([rect_l, rect_r]), cmap='gray', vmin=0, vmax=255)
    for yy in range(40, size[1], 40):
        ax.axhline(yy, color='lime', lw=0.7, alpha=0.65)
    ax.axvline(size[0], color='red', lw=1)
    ax.set_title('stereoRectifyUncalibrated：极线水平了，但画面被透视拉伸')
    ax.axis('off')
    show_or_save(fig, '07_无内参校正.png')
    print('结论：无内参也能把极线变水平，但有明显透视畸变，而且没有 Q -> 不能算真实深度；'
          '\n      有标定参数时 Bouguet 方法（stereoRectify）总是更值得用。')


# ------------------------------------------------------------------
# 第 9 步：三角测量 —— 用合成真值验证三维重建
# ------------------------------------------------------------------
def dm09():
    """用已知 3D 点投影出左右像点，再三角测量回 3D，验证标定参数的自洽性。"""
    step(9, '三角测量：从左右像点恢复三维点',
         '给两台相机的内参、畸变和相对位姿，能否从一对像点反算出空间点？')
    c = load_calibration_from_file()
    K1, D1, K2, D2 = c['K1'], c['D1'], c['K2'], c['D2']
    R, T = c['R'], c['T']                       # T 是 (3,1) 列向量，左相机 -> 右相机

    # 1. 造真值：左相机坐标系下的 3D 点，深度跨 12~70（单位 = 棋盘格边长）
    pts3d = np.array([[sx * z, sy * z, z] for z in np.linspace(12, 150, 8)
                      for sx in (-0.25, 0.0, 0.25) for sy in (-0.15, 0.0, 0.15)])
    rvec, _ = cv2.Rodrigues(R)
    zero = np.zeros((3, 1))
    p_l = cv2.projectPoints(pts3d, zero, zero, K1, D1)[0].reshape(-1, 2)
    p_r = cv2.projectPoints(pts3d, rvec, T, K2, D2)[0].reshape(-1, 2)  # 右相机 [R|T]
    # 只保留两条射线都落在传感器内的点（覆盖不同深度与视差）
    w, h = c['size']
    inside = ((p_l[:, 0] >= 0) & (p_l[:, 0] < w) & (p_l[:, 1] >= 0) & (p_l[:, 1] < h)
              & (p_r[:, 0] >= 0) & (p_r[:, 0] < w) & (p_r[:, 1] >= 0) & (p_r[:, 1] < h))
    pts3d, p_l, p_r = pts3d[inside], p_l[inside], p_r[inside]

    # 2. 三角测量：投影矩阵与像点必须在同一坐标系，所以先去畸变回无畸变像素
    uv_l = cv2.undistortPoints(p_l.reshape(-1, 1, 2), K1, D1, P=K1).reshape(-1, 2)
    uv_r = cv2.undistortPoints(p_r.reshape(-1, 1, 2), K2, D2, P=K2).reshape(-1, 2)
    PL = np.hstack([K1, np.zeros((3, 1))])      # 左相机：[I|0]
    PR = np.hstack([K2 @ R, K2 @ T])            # 右相机：[R|T]
    # 加入高斯噪声
    noise_gs = 1.0
    rng = np.random.default_rng(0)
    uv_l += rng.normal(0, noise_gs, size=uv_l.shape)
    uv_r += rng.normal(0, noise_gs, size=uv_r.shape)
    print(f'本次加高斯噪声{noise_gs}px')

    # ★必会 K8：输出 (4,N) 齐次点，除以第 4 行才是 3D；坐标在左相机系
    hom = cv2.triangulatePoints(PL, PR, uv_l.reshape(-1, 1, 2), uv_r.reshape(-1, 1, 2))
    est = (hom[:3] / hom[3]).T                  # (N,3)，与真值同坐标系、同单位

    # 3. 与真值对比
    err = np.abs(est[:,2] - pts3d[:,2])
    disp = uv_l[:, 0] - uv_r[:, 0]
    print(f'合成 {len(pts3d)} 个已知 3D 点：深度 Z = {pts3d[:, 2].min():.0f}~'
          f'{pts3d[:, 2].max():.0f}，视差 d = {disp.min():.1f}~{disp.max():.1f}px')
    print(f'三维误差（单位 = 棋盘格边长）：RMS均值 {np.sqrt(np.mean(err**2)):.3e} / 中位 {np.median(err):.3e} / 最大 {err.max():.3e}')
    i = int(np.argmax(err))
    print(f'最坏点 真值Z={pts3d[i, 2]:.2f} 估计Z={est[i, 2]:.2f} | 视差 {disp[i]:.2f}px | 误差 {err[i]:.3e}')
    for z in np.unique(pts3d[:, 2]):
        m = pts3d[:, 2] == z
        print(f'  Z = {z:5.1f}：视差均值 {disp[m].mean():6.1f}px，误差均值 {err[m].mean():.3e}')

def main():
    global SHOW
    SHOW = '--no-show' not in sys.argv
    print('必会关键代码：顶部有 K0~K8 速查表，正文搜索 # ★必会 可逐处跳转')
    # print('数据来源：OpenCV 官方 opencv/samples/data/ 立体标定图对 '
    #       '(stereo_calib.xml / stereo_calib.cpp 同款)')
    # dm01()   # 观察问题
    # dm02()   # 双目标定
    # dm03()   # 斜极线
    # dm04()   # 拆解输出
    # dm05()   # 校正 + 定量验证
    # dm06()   # 视差与深度
    # dm07()   # 自检与调参
    dm09()   # 三角测量：合成真值验证三维重建
    # dm08() # 进阶实验：无内参校正，去掉注释即可运行
    # print('\n全部完成。图在 data/stereo_rectify_learn/，'
    #       '想单独重看某一步，把上面其他 dmXX() 注释掉即可。')


if __name__ == '__main__':
    main()


