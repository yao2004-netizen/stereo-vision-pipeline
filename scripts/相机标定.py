"""
相机标定（简洁可用版）

用棋盘格标定内参 K、畸变系数 dist，并把结果存成 npz 供后续复用。
定位：能跑、能读、能接到别的代码里；原理与踩坑说明见 相机标定学习.py。

用法：
    在 PyCharm 里直接 Run 本文件。要换图/换板子，只改下面 CONFIG 那几行。
    当模块用也可以：from 相机标定 import calibrate, load_npz, undistort

注意：
    - K 与图像分辨率绑定，dist 不绑定（畸变作用在"除以焦距"的归一化坐标上）。
      结果存的是 SCALE 缩放后的分辨率；换回原图只要 fx/fy/cx/cy 同乘 1/SCALE。
    - 至少 3 张、且姿态要杂（平移 + 倾斜 + 棋盘压到画面四角），否则畸变系数不可信。
"""
import csv
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ------------------------------------------------------------------
# CONFIG：换一批标定图只改这几行
# ------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))

IMG_DIR = os.path.join(HERE, 'data', 'Camera')          # 标定图目录（也是批量去畸变的输入目录）
PATTERN = (9, 6)                    # 内角点数量 (列, 行)，不是方格数量！10x7 方格 -> (9, 6)
SQUARE_MM = 28.56                   # 一个方格的实测边长(mm)，只能靠尺子；填错只把 mm 量整体缩放
SCALE = 1                           # 统一缩放到该倍率再标定：检测更快，K 跟着缩放即可
OUT_NPZ = os.path.join(HERE, 'model', 'K_dist.npz')  # 键名与学习脚本一致，可互相读取
MIN_IMAGES = 5                      # 少于此数量直接停：样本不够，K 与位姿会互相吸收误差

ALPHA = 0.0                         # 0=裁掉黑边（推荐）；1=保留全部视场，角落有黑区
UNDIST_DIR = os.path.join(HERE, 'undistorted')      # 带标题的对比图放这里，不污染源图目录

# 角点检测：自适应二值化抗阴影 + 亮度均衡 + 快速否定（没棋盘的图提前退出，省时间）
DET_FLAGS = (cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
             | cv2.CALIB_CB_FAST_CHECK)
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-3)


def read_gray(path: str, scale: float) -> np.ndarray:
    """读图 -> 灰度 -> 按 scale 缩放。imread 失败返回 None，必须在这里拦住。"""
    img = cv2.imread(path)                 # OpenCV >=4.x 会自动应用 EXIF 方向
    if img is None:
        raise FileNotFoundError(f'读不出图片：{path}')
    if scale != 1.0:
        h, w = img.shape[:2]
        img = cv2.resize(img, (round(w * scale), round(h * scale)),
                         interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def detect_corners(gray: np.ndarray) -> np.ndarray | None:
    """找棋盘内角点并亚像素精修，返回 (列*行, 2) float32；没找到返回 None。

    findChessboardCorners 只给整数级的粗略位置，标定精度基本全靠 cornerSubPix。
    注意它就地修改传入数组，所以要比较精修前后必须先 copy（本函数不需要比较）。
    """
    found, corners = cv2.findChessboardCorners(gray, PATTERN, flags=DET_FLAGS)
    if not found:
        return None
    corners = cv2.cornerSubPix(gray, corners, (22, 22), (-1, -1), SUBPIX_CRITERIA)
    return corners.reshape(-1, 2)          # 统一成 (N, 2)：OpenCV 4 给 (N,1,2)，5 给 (N,2)


def make_object_points() -> np.ndarray:
    """棋盘平面上各内角点的 3D 坐标 (N, 3) mm，Z 恒为 0（板是平面）。

    顺序必须与 detect_corners 一致：行优先、每行 PATTERN[0] 个点。
    objectPoints 必须是 3 列（Point3f），少一列 OpenCV 会报难懂的维度断言。
    """
    col, row = np.meshgrid(np.arange(PATTERN[0]), np.arange(PATTERN[1]))
    pts = np.stack([col.ravel(), row.ravel(), np.zeros(PATTERN[0] * PATTERN[1])], axis=1)
    return (pts * SQUARE_MM).astype(np.float32)


def collect(img_dir: str, scale: float):
    """目录 -> (objs, imgs, 分辨率)；检测失败的图列出来，不静默丢弃。"""
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f'标定图目录不存在：{img_dir}（改 CONFIG 里的 IMG_DIR）')
    files = sorted(f for f in os.listdir(img_dir)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    if not files:
        raise FileNotFoundError(f'{img_dir} 里没有图片')
    objp = make_object_points()
    objs, imgs, failed, size = [], [], [], None
    for name in files:
        gray = read_gray(os.path.join(img_dir, name), scale)
        if size is None:
            size = (gray.shape[1], gray.shape[0])
        elif (gray.shape[1], gray.shape[0]) != size:
            raise ValueError(f'{name} 尺寸与前面的图不一致；K 只能对应一个分辨率')
        corners = detect_corners(gray)
        if corners is None:
            failed.append(name)
            continue
        objs.append(objp)                  # 板是刚性的：每张图共用同一份 3D 点
        imgs.append(corners)
    return objs, imgs, size, files, failed


def per_image_error(objs, imgs, rvecs, tvecs, K, dist):
    """逐图重投影残差均值 (px)。calibrateCamera 的 ret 只有全局值，看不出谁拖后腿。"""
    out = []
    for o, i, rv, tv in zip(objs, imgs, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, rv, tv, K, dist)
        out.append(float(np.linalg.norm(proj.reshape(-1, 2) - i.reshape(-1, 2),
                                        axis=1).mean()))
    return np.array(out)


def calibrate(img_dir: str = IMG_DIR, scale: float = SCALE, verbose: bool = True):
    """标定主入口，返回 dict：K, dist, rvecs, tvecs, rms, per, size, files。"""
    objs, imgs, size, files, failed = collect(img_dir, scale)
    if verbose and failed:
        print(f'[跳过 {len(failed)} 张未检出] {", ".join(failed)}')
    if len(objs) < MIN_IMAGES:
        raise RuntimeError(f'成功检出的图只有 {len(objs)} 张，至少需要 {MIN_IMAGES} 张')

    # cameraMatrix/distCoeffs 传 None：不给先验，让 OpenCV 走闭式解取初值再 LM 精修
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objs, imgs, size, None, None)
    # dist 的返回形状跟入参有关（None -> (1,5)），统一拉平，存取和比较才不会错
    dist = np.asarray(dist, dtype=np.float64).ravel()
    res = {'K': K.astype(np.float64), 'dist': dist, 'rvecs': rvecs, 'tvecs': tvecs,
           'rms': float(rms), 'per': per_image_error(objs, imgs, rvecs, tvecs, K, dist),
           'size': size, 'files': [f for f in files if f not in failed],
           'pattern': np.array(PATTERN), 'square_mm': SQUARE_MM, 'work_scale': scale}

    if verbose:
        report(res)
    return res


def report(res: dict) -> None:
    """打印结果 + 几个便宜的自检：这些数不对时，RMS 再小也不能用。"""
    K, dist, size, per = res['K'], res['dist'], res['size'], res['per']
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    # 从 npz 读回来时没有逐图记录，这里不假装知道用了多少张图
    files = res.get('files') or []
    print((f'成功 {len(files)} 张，' if len(files) > 1 else '（无逐图记录，只读的全局值）')
          + f'标定分辨率 {size[0]}x{size[1]}')
    print(f'K: fx={fx:.2f} fy={fy:.2f} cx={cx:.2f} cy={cy:.2f}  (SCALE={res["work_scale"]} 下)')
    print(f'dist: k1={dist[0]:+.5f} k2={dist[1]:+.5f} p1={dist[2]:+.5f} '
          f'p2={dist[3]:+.5f} k3={dist[4]:+.5f}')
    print(f'全局 RMS 重投影误差 = {res["rms"]:.3f}px；逐图 '
          f'{per.min():.3f} ~ {per.max():.3f}px')

    # 自检 1：fx/fy 差得多，通常是方格不是正方形（或像素非方），而不是标定失败
    rel = abs(fx - fy) / ((fx + fy) / 2)
    print(f'[自检] |fx-fy| 相对差 {rel * 100:.2f}% '
          + ('（正常，方格是正方形）' if rel < 0.01 else '（偏大：核对棋盘方格横竖是否等长）'))
    # 自检 2：主点应接近画面中心
    off = float(np.hypot(cx - size[0] / 2, cy - size[1] / 2))
    print(f'[自检] 主点偏离画面中心 {off:.1f}px '
          + ('（正常）' if off < 0.02 * size[0] else '（偏大：检查是否混用了不同 pattern）'))
    # 自检 3：把 fx 换算成视场角和等效焦距，用常识验一遍（手机主摄约 24~30mm）
    hfov = 2 * np.degrees(np.arctan(size[0] / 2 / fx))
    # 等效 135 焦距 = fx 折算到 36mm 宽的传感器上：每像素占 36/画面宽 毫米
    print(f'[自检] 水平视场角 {hfov:.1f}°，等效 135 焦距约 '
          f'{fx * 36 / size[0]:.1f}mm')
    # 自检 4：逐图误差的离散度。斜姿态的图本身残差就大（角点在像面上挤），属正常；
    #         拉开到 3 倍以上才说明有的图根本没约束住边缘畸变
    if len(files) > 1:
        print(f'[自检] 逐图误差最大/最小 = {per.max() / max(per.min(), 1e-6):.1f} 倍')
        if per.max() > 3 * per.min():
            print('[提醒] 个别图残差明显偏离其余，先看它是不是棋盘只在画面中央'
                  '（边缘没观测点，k2/k3/p1/p2 就是被外推出来的）；确认无效就剔掉重标')


def save_npz(res: dict, path: str = OUT_NPZ) -> None:
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    np.savez(path, K=res['K'], dist=res['dist'], image_size=np.array(res['size']),
             pattern=res['pattern'], square_mm=res['square_mm'],
             work_scale=res['work_scale'], rms=res['rms'])
    print(f'已保存 -> {path}')


def load_npz(path: str) -> dict:
    """读标定结果；dist 统一 ravel 成 (5,)，公式里可以直接 k1,k2,p1,p2,k3 = dist。"""
    d = np.load(path)
    return {'K': d['K'], 'dist': np.asarray(d['dist']).ravel(),
            'size': tuple(int(v) for v in d['image_size']),
            'pattern': tuple(int(v) for v in d['pattern']),
            'square_mm': float(d['square_mm']), 'work_scale': float(d['work_scale']),
            'rms': float(d['rms'])}


def undistort(gray: np.ndarray, calib: dict, alpha: float = 0.0):
    """去畸变。返回 (图, new_K, 有效区)。

    输出图的几何属于 new_K，不再是 calib['K']：后续换算务必用 new_K。
    测量类任务更推荐 cv2.undistortPoints 直接在坐标上做，避开重采样误差。
    """
    size = (gray.shape[1], gray.shape[0])
    if size != tuple(calib['size']):
        raise ValueError(f'图是 {size}，标定分辨率是 {calib["size"]}；'
                         f'先把 K 的 fx/fy/cx/cy 同乘倍率（dist 不变）再来')
    new_K, roi = cv2.getOptimalNewCameraMatrix(calib['K'], calib['dist'], size, alpha, size)
    map1, map2 = cv2.initUndistortRectifyMap(calib['K'], calib['dist'], None,
                                             new_K, size, cv2.CV_16SC2)
    return cv2.remap(gray, map1, map2, cv2.INTER_LINEAR), new_K, roi


def save_compare(gray: np.ndarray, out: np.ndarray, dst: str) -> None:
    """matplotlib 画 1x2 对比图：左原图、右去畸变，各带分图标题。"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 7))
    for ax, img, title in zip(axes, (gray, out), ('原图', '去畸变图')):
        ax.imshow(img, cmap='gray', vmin=0, vmax=255)
        ax.set_title(title, fontsize=14)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(dst, dpi=150)
    plt.close(fig)                 # 批量跑必须关掉，否则 figure 累积会吃内存并告警


def main() -> None:
    """直接 Run 就执行：标定 -> 打印自检 -> 存 npz -> 批量生成整个目录的对比图。"""
    res = calibrate(IMG_DIR, SCALE)
    save_npz(res)

    # 导出 csv：分辨率与均值都只有一个值，各自单独成行放在开头 / 结尾
    csv_path = os.path.join(HERE, 'data', 'per_image_error.csv')
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as csv_f:
        writer = csv.writer(csv_f)
        w, h = res['size']
        writer.writerow(['分辨率', f'{w}x{h}'])
        writer.writerow(['图片', '误差值'])
        for name, err in zip(res['files'], res['per']):
            writer.writerow([name, float(err)])
        writer.writerow(['均值', float(res['per'].mean())])

    # 批量去畸变：遍历目录里的图片名列表，每张存一张带分图标题的左右对比图
    files = sorted(f for f in os.listdir(IMG_DIR)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    os.makedirs(UNDIST_DIR, exist_ok=True)
    for name in files:
        gray = read_gray(os.path.join(IMG_DIR, name), SCALE)
        out, _, _ = undistort(gray, res, ALPHA)
        stem = os.path.splitext(name)[0]
        dst = os.path.join(UNDIST_DIR, f'{stem}_去畸变.jpg')
        save_compare(gray, out, dst)


if __name__ == '__main__':

    main()
    # res = load_npz('model/K_dist.npz')
    # print(res)