# R1 Pro 相机标定结果与使用教程

## 选择标定结果

| 版本 | 读取文件 | 头部三维点的输入坐标系 | 双腕 |
|---|---|---|---|
| 原标定包，随包 Python 示例默认读取 | [head.json](extrinsic_param/head.json) 和对应腕部文件 | 原始左目或右目光学系 | `rigid` 或 `joint` |
| RUA，2026-12-15 21:38 重标头部 | [cameras.json](versions/20261215_213827_rigid/cameras.json) | 校正左目光学系 | `rigid` |

RUA 配置于 2026-12-17 从 `RUA/config/cameras.json` 原样归档，头部标定批次为 `head_20261215_01/20261215_213827_907477`。四路内参、双目校正参数及双腕刚体外参沿用原包。归档文件独立保存，后续修改 RUA 配置不会同步到这里。

**使用 RUA 配置时**，`link_to_camera` 按 `[x, y, z, qw, qx, qy, qz]` 读取，平移单位为米。头部矩阵直接将校正左目三维点变换到 `torso_link4`，无需再乘 `R1.T`。双腕矩阵将 RGB 光学系三维点变换到同侧 `gripper_link`。历史 GP200 共板复核中，左腕、右腕与头部估计的棋盘原点位置差中位数分别为 17.72 mm、15.56 mm，均高于 5 mm 目标。

下文示例及 `validation.json` 使用原标定包。运行 `r1pro_camera.py rigid` 仅选择腕部版本，头部仍读取 `extrinsic_param/head.json`。

```text
calib_result/
├── README.md                 # 详细使用教程
├── versions/
│   └── 20261215_213827_rigid/
│       └── cameras.json      # RUA 完整配置，校正左目到 torso_link4
├── intrinsic_param/          # 固定内参
│   ├── head_left.json
│   ├── head_right.json
│   ├── wrist_left.json
│   └── wrist_right.json
├── extrinsic_param/          # 外参
│   ├── head.json             # 头部安装外参
│   ├── stereo.json           # 双目外参与校正参数
│   ├── rigid/                # 普通版，无关节修正
│   │   ├── wrist_left.json
│   │   └── wrist_right.json
│   └── joint/                # 联合优化版
│       ├── wrist_left.json
│       └── wrist_right.json
├── support/
│   ├── r1pro.urdf            # 配套机器人模型
│   └── examples.json         # 实测关节示例
├── r1pro_camera.py           # 坐标转换代码
├── validation.json           # 精度验证结果
└── SHA256SUMS                # 文件完整性校验
```

## 原标定包使用教程

2026-12-15 整理。适用本机当前相机、夹爪安装和随包 URDF。**四路相机各一份内参，头部外参共用，双腕外参从 `rigid` 和 `joint` 中选一版。** 两版独立使用，不能相乘或叠加。

| 版本 | 用途 | 每帧如何计算 |
|---|---|---|
| [rigid 普通版](extrinsic_param/rigid/) | 使用原始关节反馈的刚体正运动学，适合现有 FK 流程和对照实验 | 用原始反馈角计算 FK，再乘本版相机安装矩阵 |
| [joint 联合优化版](extrinsic_param/joint/) | 优先用于验证高精度定位。需要配套模型和同帧关节反馈 | 用原始反馈角计算名义重力矩，修正等效关节角，计算 FK，再乘本版安装矩阵 |

这里的“普通版”指**不做关节偏置和重力矩修正**。两版都使用相同两轮图像，以 Park 为初值拟合安装外参。普通版也做了刚体位姿拟合，不能把它当成仅 Park 的初始解。头部没有加入腕部关节修正。

## 1. 先运行示例

可以整体复制本目录到其他工程。下面的示例只读本地文件，不启动 ROS，不发布控制指令。环境实测为 Python 3.10.12、NumPy 1.21.5、OpenCV 4.5.4、机器人动力学库 Pinocchio 4.1.0。读 JSON 无需这些第三方库。安装 Pinocchio 时注意 Python 导入名为 `pinocchio`，PyPI 发行包为 `pin`。URDF 只用于运动学与动力学计算，无需加载网格。

```bash
cd /home/lixiang/PROJECT/r1pro_calib/readme/calib_result
sha256sum -c SHA256SUMS
python3 -B r1pro_camera.py rigid
python3 -B r1pro_camera.py joint
```

[示例数据](support/examples.json)包含两侧各一帧实测关节反馈及一个假设的相机系测试点 `[0.05, 0.02, 0.40]` m。以左腕为例，普通版输出约 `[0.874323, 0.202711, 0.576652]` m，联合版输出约 `[0.861061, 0.207626, 0.575929]` m。程序将它们与原项目算法的输出核对。**复算通过只说明计算一致**，这个测试点没有物理真值。

## 2. 找到对应参数

### 固定内参

所有文件均保留原始精度和采集来源。下表的数字仅供核对，代码请直接读取 JSON 的 `K` 和 `D`。焦距和主点的单位为像素，尺寸顺序为宽、高。

| 相机名和文件 | 原图 | 模型 | fx | fy | cx | cy |
|---|---|---|---:|---:|---:|---:|
| [head_left](intrinsic_param/head_left.json) | 1920×1080 | fisheye | 1015.264 | 1015.118 | 959.056 | 541.170 |
| [head_right](intrinsic_param/head_right.json) | 1920×1080 | fisheye | 1012.240 | 1012.178 | 958.023 | 540.714 |
| [wrist_left](intrinsic_param/wrist_left.json) | 640×480 | pinhole | 394.664 | 394.573 | 320.007 | 241.511 |
| [wrist_right](intrinsic_param/wrist_right.json) | 640×480 | pinhole | 393.891 | 393.741 | 317.068 | 235.637 |

- 头部使用 OpenCV fisheye 的 `[k1,k2,k3,k4]`。腕部使用 OpenCV 针孔模型的 `[k1,k2,p1,p2,k3]`。
- 文件内旧工程的 `camera` 字段依次为 `head`、`head_right`、`left`、`right`。本目录示例的相机名统一使用上表第一列。
- 这些参数适用于各文件 `source` 中指定的原图。裁剪、缩放、去畸变或双目校正后的像素须匹配相应新参数。两腕按各自实测 RGB 内参读取，未将驱动 CameraInfo 混入。
- 四路标定记录都提示画面角落覆盖不全，左腕还有一个方向覆盖不足 70%。做边缘定位时应额外核验。

### 安装外参

约定 `T_A_B` 将 B 系列向量变到 A 系。三维点按 `p_A = T_A_B @ [x_B, y_B, z_B, 1]` 计算。矩阵最后一列的前三项为 B 系原点在 A 系的位置，单位米。原始光学坐标系 X 向右、Y 向下、Z 向前。

| 数据 | 字段 | 变换方向 |
|---|---|---|
| [头部共用](extrinsic_param/head.json) | `T_torso_link4_head_left_optical` | 左目原始光学系 → torso_link4 |
| 同一文件 | `T_torso_link4_head_right_optical` | 右目原始光学系 → torso_link4，由左目和双目关系推导 |
| [头部双目](extrinsic_param/stereo.json) | `T_right_left` | 左目原始光学系 → 右目原始光学系 |
| 左腕 [rigid](extrinsic_param/rigid/wrist_left.json) / [joint](extrinsic_param/joint/wrist_left.json) | `T_gripper_optical` | 左腕 RGB 光学系 → left_gripper_link |
| 右腕 [rigid](extrinsic_param/rigid/wrist_right.json) / [joint](extrinsic_param/joint/wrist_right.json) | `T_gripper_optical` | 右腕 RGB 光学系 → right_gripper_link |

`torso_link4` 位于躯干第 4 关节之后。腕部的 `gripper_link` 是夹爪本体，与第 7 关节之后的 `arm_link7` 有固定偏移。若目标是夹爪指尖 TCP，还要使用实际工具的 TCP 变换。头部右目关系为 `T_torso_right = T_torso_left @ inv(T_right_left)`，文件已计算好。

### 实机输入

| 量 | ROS 2 话题 |
|---|---|
| 头部左目、右目 | `/hdas/camera_head/left_raw/image_raw_color/compressed`、`/hdas/camera_head/right_raw/image_raw_color/compressed` |
| 腕部 RGB | `/hdas/camera_wrist_left/color/image_raw/compressed`、`/hdas/camera_wrist_right/color/image_raw/compressed` |
| 腕部对齐深度 | `/hdas/camera_wrist_left/aligned_depth_to_color/image_raw`、`/hdas/camera_wrist_right/aligned_depth_to_color/image_raw` |
| 左右臂反馈 | `/hdas/feedback_arm_left`、`/hdas/feedback_arm_right`，同侧关节 1–7 |
| 躯干反馈 | `/hdas/feedback_torso`，关节 1–4 |

使用与成像时刻匹配的实测 `position`，按编号排列，单位 rad。不要传目标角或已修正过的角度。头部按话题左右顺序使用。示例不读取实时话题，实际应用需自行同步传感器输入。

## 3. 从像素换算到躯干或基座

在本目录运行以下 Python 示例。每个线程启动时创建一次 `Cameras`，每帧调用 `pose`。使用普通版只需把构造参数改成 `"rigid"`。结果矩阵已包含安装外参。

```python
import json
from pathlib import Path
import numpy as np
from r1pro_camera import Cameras, intrinsics, unproject

rig = Cameras("joint")
frame = json.loads(Path("support/examples.json").read_text())["left"]
t, q = frame["torso_rad"], frame["arm_rad"]
cam = "wrist_left"
print(intrinsics(cam)["K"])

# 示例像素与 Z 仅演示计算。实机需换成同帧的目标像素和有效深度。
p_camera = unproject(cam, 320, 240, 0.40)
pose = rig.pose(cam, t, q)
p_torso = (pose.torso_camera @ np.r_[p_camera, 1.0])[:3]
p_base = (pose.base_camera @ np.r_[p_camera, 1.0])[:3]
print("躯干系和基座系，单位 m", p_torso, p_base)
print("是否超出逐轴训练范围", pose.outside_training)

# 头部只需躯干角。只查固定安装矩阵时，可直接读 extrinsic_param/head.json。
head = rig.pose("head_left", t)
print(head.torso_camera, head.base_camera)
```

右腕调用时同时换成 `wrist_right` 和右臂反馈。已知光学系三维点时直接构造 `p_camera`，无需反投影。若输入是相机系的物体位姿矩阵，则使用 `pose.torso_camera @ T_camera_object`。

`unproject` 接收原始 RGB 像素和对应的光轴深度 Z，单位米。示例没有将卷尺斜距当作 Z。腕部应使用与 RGB 对齐的深度，核实编码和单位后换算，例如确认每单位为 0.001 m 时用 `depth[v,u] * 0.001`。过滤无效深度、遮挡边缘和不同步帧。RGB 内参本身无法从单个像素确定距离。头部的双目深度需另行估计。

### 两版如何接入已有 FK

```text
rigid     q_eff = q
joint     q_eff = q + bias_rad + slope_rad_per_nm * (tau - center_nm)

T_torso_camera = T_torso_gripper(q_eff) @ T_gripper_optical
T_base_camera  = T_base_torso(t) @ T_torso_camera
```

- `tau` 由配套 [URDF](support/r1pro.urdf)、原始 q 和 t 用 Pinocchio 逐帧计算，单位 N·m。其余关节取模型中性值。七轴逐元素计算，只有关节 2–6 具有常量偏置。系数只用于视觉正运动学，不发给控制器，不写入驱动。
- `rigid` 文件保留统一的参数结构，偏置和斜率全为零。普通版可以直接复用现有的 `T_torso_gripper`。示例仍计算力矩以提供训练范围提示。
- `joint` 需要该版的安装矩阵及同一文件的全部修正系数。若只拿常规 TF 乘该版安装矩阵，无法复现联合模型。调用 `pose` 后不要再叠加一次修正。
- `outside_training` 表示有任一关节角、躯干角或名义力矩超出逐轴训练范围。头部返回 `None`。在范围内也要保留定位精度检查。

## 4. 头部双目校正

双目基线约 119.908 mm。两种输出都从 1920×1080 原图直接采样。启动时生成并缓存两个映射，输入图像不要预先缩小。

```python
import cv2
from r1pro_camera import rectify_maps

maps_l = rectify_maps("head_left", "half")
maps_r = rectify_maps("head_right", "half")

def rectify_pair(left_raw, right_raw):
    return (cv2.remap(left_raw, *maps_l, cv2.INTER_LINEAR),
            cv2.remap(right_raw, *maps_r, cv2.INTER_LINEAR))
```

`half` 输出 960×540，`full` 输出 1920×1080。校正后的有效内参取 `stereo.json` 对应 `rectification` 项中 `P1` 或 `P2` 的前三列，畸变为零。校正图不要再调用原图的 `unproject`。若用同尺寸的 `Q` 和像素视差 `x_left - x_right` 恢复点，得到的是校正左目系坐标。先乘 `R1.T` 转回原始左目光学系，再应用左目安装外参。

## 5. 精度和适用范围

[验收数据](validation.json)按每张固定板位置差 ≤ 5 mm 且角度差 ≤ 0.5° 统计。每侧两轮共 40 张训练和 10 张验证。跨轮验证时，只用一轮拟合安装参数及修正系数，在另一轮用训练图定位新板，再评估该轮验证图，两个方向合计 10 张。

| 模型 | 原验证位置 / 角度中位差 | 原验证达标 | 跨轮达标 |
|---|---:|---:|---:|
| 左腕 rigid | 2.694 mm / 0.359° | 8/10 | 7/10 |
| 左腕 joint | 1.352 mm / 0.153° | 10/10 | 9/10 |
| 右腕 rigid | 2.857 mm / 0.350° | 8/10 | 8/10 |
| 右腕 joint | 1.206 mm / 0.135° | 10/10 | 10/10 |

双目校正验证通过，原尺寸纵向差均值 0.059 px。头部左目安装外参验证 4/5，最大角度差 0.515°。右目安装矩阵由双目关系推导，未独立验收。左腕 joint 跨轮最大位置差 5.218 mm。保留上述超限结果。这些数值反映固定板一致性，不能直接当作夹爪 TCP 绝对误差。正式抓取前应在工作区用独立基准复核。

## 6. 数据来源和更新

原标定包来自 `r1pro_calib/results/`。重跑求解器不会改变本目录中的已归档结果。

- 四份内参依次原样复制自 `head.json`、`head_right.json`、`left.json`、`right.json`。
- 头部取自 `handeye_head.json` 和 `stereo.json`。校正映射可现场生成，无需复制原缓存。
- 腕部逐侧导出 `wrist_optimized/{side}_candidate.json` 的 `rigid.model` 和 `joint.model`，两版均为原始浮点精度。随包 URDF 的 SHA-256 与模型一致。
- 单独复制本目录时请保留目录结构。更换相机、支架、夹爪或载荷后，先做新的精度验证。使用新标定时整套更新，避免跨版本混用。
