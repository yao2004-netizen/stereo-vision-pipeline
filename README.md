# stereo-vision-pipeline

个人项目：双目三维视觉链路 —— 相机标定 → 极线校正 → 手写 DLT 三角测量 → 误差传播分析 → 立体匹配模型复现验证。

配套项目：`siren-reproduction`（神经隐式表示复现）。

## 相关论文

DS-Stereo: Deep-Shallow Information Interaction for Stereo Matching
Jie Lin, Juan Du, Huake Wang. IEEE Robotics and Automation Letters, 2025.

- IEEE 官方页面：https://ieeexplore.ieee.org/document/11192657/
- DOI：https://doi.org/10.1109/LRA.2025.3617730
- 官方开源仓库：https://github.com/jieLin-world/DS-Stereo

本仓库只做个人实现的几何链路与模型推理验证，**不包含组内论文代码与预训练权重**；DS-Stereo 部分的使用请访问上方官方仓库。

## 目录

```
scripts/
  相机标定.py                  棋盘格标定 K / dist，输出 npz 供后续复用
  双目极线校正_最简实现.py       标定参数 -> stereoRectify -> remap -> 视差 -> 三维
  双目极线校正学习.py           逐步讲解版（为什么要校正、极线怎么变水平）
  dlt_triangulation.py          手写 DLT + 误差传播实验（无噪声 / 加噪 / Z^2 标度）
data/
  chessboard_10x7.png           标定板
  per_image_error.csv           逐图标定误差
  stereo_calib/                 左右相机棋盘格图像对
  stereo_rectify_min/calibration.yml  左右相机内参、畸变、R/T
  K_dist.npz                    单目标定结果
results/
  metrics.md                    实验数字汇总
```

## 运行

依赖：`numpy`、`opencv-python`（Python 3.8+）。

```bash
python scripts/dlt_triangulation.py       # 手写 DLT 与误差传播，纯合成数据
python scripts/相机标定.py                # PyCharm 中直接运行，改 CONFIG 换图
python scripts/双目极线校正_最简实现.py    # 端到端校正 + 三角测量
```

`dlt_triangulation.py` 不需要任何图片或权重，可直接复现误差结论。

## 实验结论

| 项目 | 结果 |
|---|---|
| 相机标定 | 重投影误差压在 1.0 px 以内 |
| DLT 无噪声 | 72 个合成点中位误差约 3e-7，离群来自数值精度 cond(A)，不是匹配误差 |
| 视差噪声线性性 | δd 从 0.1 到 1.0 px，深度误差随 δd 线性增长 |
| Z^2 标度 | 左右各加 1 px 独立噪声时视差噪声为 sqrt(2) px；修正后实测/理论比中位 0.886（历史记录） |
| 主点差 | 视差存在约 14.1 px 常数偏移，来自左右主点不一致，不影响 Z^2 标度 |
| DS-Stereo | 搭建 PyTorch + CUDA 环境，加载官方预训练权重，跑通视差推理 |

历史实验记录见 `results/metrics.md`。`dlt_triangulation.py` 为按实验记录重写的复现版，具体数值随采样网格与随机种子变化，重点看方法与量级。

## 说明

- 图像与标定参数为个人学习与实验中采集/使用的数据，未包含任何涉密内容。
- 仓库为公开仓库，仅用于求职展示；未经许可请勿用于商业用途。
