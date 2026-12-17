# R1 Pro 双腕多轮视觉定位

## 本次结果

2026 年 12 月 15 日，沿用原有腕部 RGB 内参、GP200 的 11 × 8 内角点和 15 mm 格距。每侧两轮共 40 张训练、10 张验证，100 张原图全部使用。候选模型供离线试验。原手眼文件、机器人参数和相机内参均保持不变。

[左腕候选和逐图误差](../results/wrist_optimized/left_candidate.json) · [右腕候选和逐图误差](../results/wrist_optimized/right_candidate.json) · [求解入口](../optimize_wrists.py) · [视觉正运动学](../wrist_model.py)

每张图独立要求棋盘标记内角点在基座系的位置差 ≤ 5 mm，板的旋转差 ≤ 0.5°。表中每格为达标帧数和总帧数。对照组和联合组用相同内参、相同样本、相同的三维损失、逐帧躯干反馈和相同验收条件。

| 验证方式 | 左腕刚体 | 左腕联合 | 右腕刚体 | 右腕联合 |
|---|---:|---:|---:|---:|
| 两轮一起训练，原验证图评分 | 8/10 | 10/10 | 8/10 | 10/10 |
| 训练图同步五折 | 32/40 | 38/40 | 26/40 | 40/40 |
| 单轮拟合，另轮原验证图评分，两个方向合计 | 7/10 | 9/10 | 8/10 | 10/10 |
| 单轮拟合，另轮训练图五折定位板，两个方向合计 | 31/40 | 34/40 | 25/40 | 40/40 |

| 联合模型 | 位置中位差 | 角度中位差 | 最大位置差 | 最大角度差 |
|---|---:|---:|---:|---:|
| 左腕，两轮一起训练的原验证图 | 1.352 mm | 0.1526° | 3.156 mm | 0.1999° |
| 右腕，两轮一起训练的原验证图 | 1.206 mm | 0.1352° | 2.342 mm | 0.2668° |
| 左腕，双向跨轮验证图 | 2.793 mm | 0.2299° | 5.218 mm | 0.3003° |
| 右腕，双向跨轮验证图 | 1.520 mm | 0.1981° | 2.963 mm | 0.3102° |

**左腕的跨轮稳定性仍有限。** 第一轮拟合后，第二轮[左腕验证第 1 张](../data/wrist_handeye_02/handeye/valid/left/1797315510927884277.png)位置差 5.218 mm，角度差 0.2551°。反向测试 5 张全部达标。双向跨轮训练图分折时，第一轮拟合、第二轮测试为 19/20，反向为 15/20。第一轮训练第 1、3、4、7、19 张和第二轮训练第 18 张均保留。左右两项最大值分开统计，可能来自不同姿态。

这些数据已参与算法比较。五折结果、跨轮结果及原验证图来自同一批采集，不能累加样本数或代替新数据。实测的是固定板在不同视角下的一致性。相机安装、关节零位、柔性、载荷、运动学和视觉误差可能互相抵消，夹爪尖端的绝对定位误差仍需外部基准测量。

## 复算和重放

在标定项目根目录执行。依赖与原求解器相同，使用 OpenCV、NumPy、SciPy、Pinocchio，无需 ROS 或连接机器人。

```bash
cd /home/lixiang/PROJECT/r1pro_calib
OPENBLAS_NUM_THREADS=1 python3 optimize_wrists.py fit --roots data data/wrist_handeye_02
python3 optimize_wrists.py replay
```

- `fit` 支持至少两轮，每轮至少 16 张训练图和 3 张验证图。默认处理两腕，可加 `--camera left` 或 `--camera right`。重跑会更新相应候选文件，可用 `--out` 分开保存。内参默认从 `results/` 读取，与候选输出目录相互独立。
- `replay` 从候选文件读取原采集目录，重新检测角点并走单帧预测路径，检查模型、内参、原图及记录哈希和每张验证图的误差。不会重新拟合。返回成功代表重放一致，精度达标看对应统计中的 `passed`。
- 每侧每轮独立估计一个板位姿。保存的 `rigid` 只拟合安装和板位姿，`joint` 额外拟合关节修正。两者均从 Park 初始化。没有自动合并到 `extrinsics.json`。
- `folds` 在各轮按拍摄时间切五段，同步留出第 k 段。初值、力矩均值和尺度都在各折内重算。`transfer_folds` 冻结其他轮拟合的参数，在目标轮仅用另外四段取板位姿均值，评分留出段。`transfer_valid` 冻结其他轮拟合的参数，以目标轮训练图平均板位姿为参考，评分该轮验证图。`validation` 使用所有轮训练时共同优化得到的板位姿。各项都保留逐图误差。
- [早期诊断](../results/wrist_handeye_02/comparison.md)使用躯干系、每轮第一帧的躯干角和未经中心化的力矩。新方案改用基座系逐帧计算，数字比较应以本次同条件刚体组为准。

## 算法和坐标

每帧用同侧七个关节反馈角 q 和四个躯干角 t，单位为 rad。Pinocchio 根据标定所用 URDF 计算名义重力矩 τ，单位为 N·m。其他支链取中性状态。没有同步实测驱动力矩。对第 2 至 6 轴拟合常量偏置，首尾轴常量固定为 0，减少与板位和安装旋转的耦合。七轴都可拟合重力矩相关项。

```text
q_eff = q + bias_rad + slope_rad_per_nm * (τ − center_nm)
T_base_board = T_base_torso(t) @ T_torso_gripper(q_eff) @ T_gripper_optical @ T_optical_board
```

每个关节单独计算。力矩减去训练均值，与常量偏置分离。斜率按 0.5° 除以训练力矩标准差和 0.5 N·m 两者中较大者缩放，避免小变化被过度放大。常量项尺度取 1°。这几个数用于正则化，属于根据训练集比较选定的建模参数。优化器对平移分量除以 5 mm、旋转向量分量除以 0.5°，并对无量纲修正系数追加惩罚，采用 soft-L1 损失。

模型参数只用于上层视觉换算。禁止用作电机指令或写入 HDAS，也不要重复叠加关节偏置。更改相机安装、工具或载荷后应重新验证。

## Python 单帧使用

`q` 与 `torso` 取与图像对应的同侧 HDAS 实测反馈，按关节编号递增。输入点为 RGB 光学系下以米为单位的三维坐标。相机系为右、下、前。这里用第二轮已记录的一帧举例。

```python
import json
from pathlib import Path

import handeye
from wrist_model import Arm, Model

arm = Arm(handeye.DEFAULT_URDF, "left")
record = json.loads(Path("results/wrist_optimized/left_candidate.json").read_text())
model = Model.restore(arm, record["joint"]["model"])
frame = json.loads(Path("data/wrist_handeye_02/handeye/valid/left/1797315510927884277.json").read_text())
pose = arm.camera_pose(model, frame["q"], frame["torso"]["q"])
print(pose.torso_camera, pose.base_camera, pose.outside_training)
```

将点 `[x, y, z, 1]` 左乘 `pose.torso_camera` 或 `pose.base_camera` 得到躯干系或基座系位置。矩阵已包含安装外参，勿再乘一次。仅取出单个安装矩阵无法复现联合模型。范围提醒 `outside_training` 检查每个关节角、躯干角和名义力矩是否超出各自的训练最小值或最大值。超出时需复核，处于范围内也不能保证精度。程序不会静默丢弃超范围验证帧。

## 有全新一轮数据时

继续使用相同相机、板和载荷，每侧在本轮训练与验证间保持板、底盘和躯干不动。新一轮目录示例为 `data/wrist_handeye_03`。可直接用下列命令验证已冻结的候选，原两轮数据需要保留用于查重和重放。

```bash
python3 optimize_wrists.py verify --roots data/wrist_handeye_03
```

只用新训练帧估计新板位姿，原验证集与新验证集均不进入参数拟合。结果存入新目录中的 `frozen_check_left.json` 和 `frozen_check_right.json`，包括参考组一致性、逐图误差和候选文件哈希。完成独立实测前，候选不作为已通过抓取验收的正式外参。
