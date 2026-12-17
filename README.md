# R1 Pro 头部双目与双腕标定

**第一次只做第 1、2 步。** 机器人保持静止，移动 GP600。采集工具只订阅 ROS 2 图像和实测关节反馈，不发送控制指令，不修改驱动或 Orin 的标定文件。后面的机器人姿态变化由操作员按既有流程完成。

| 顺序 | 项目 | 棋盘 | 改变的对象 | 建议有效样本 |
| --- | --- | --- | --- | --- |
| 1 | 头部左右目各自的内参、畸变 | GP600 | 板 | 35 对训练，另拍 10 对验证 |
| 2 | 左右目相对外参、双目校正 | GP600 | 复用第 1 步同步原图 | 同一批图 |
| 3 | 左腕 RGB 内参及对齐深度核验 | GP200 | 板 | 30 张训练，10 张验证，另拍 10 对 RGB 与对齐深度 |
| 4 | 右腕 RGB 内参及对齐深度核验 | GP200 | 板 | 同左腕，单独采集 |
| 5 | 头部左目至躯干，推导右目安装位姿 | GP600 | 躯干 | 20–30 姿态，另留 5–10 姿态 |
| 6 | 左腕至左夹爪本体 | GP200 | 左臂 | 引导训练至少 20 张，双轴覆盖达到 4° 后验证 5 张 |
| 7 | 右腕至右夹爪本体 | GP200 | 右臂 | 同左腕 |
| 8 | [四路共板验收](#common-verify)，夹爪 CAD 投影 | GP200 | 新板位，分次变换腕姿 | 左、中、右各 16 张，自动比较 rigid 与 joint |

## 运行环境与输入

在可以收到相机话题的 ROS 2 Humble 终端运行。沿用机器人现有的网络、DDS 和 ROS_DOMAIN_ID 配置。工作区使用系统 Python 3、OpenCV、NumPy、SciPy 和 Pinocchio。采图不需要运行离线求解器、MPC、抓取程序或双目深度网络。

| 图像 | 代码名 | 原图尺寸 | ROS 2 话题 |
| --- | --- | --- | --- |
| 头部左目 | `head` | 1920 × 1080 | `/hdas/camera_head/left_raw/image_raw_color/compressed` |
| 头部右目 | `head_right` | 1920 × 1080 | `/hdas/camera_head/right_raw/image_raw_color/compressed` |
| 左腕 RGB | `left` | 640 × 480 | `/hdas/camera_wrist_left/color/image_raw/compressed` |
| 右腕 RGB | `right` | 640 × 480 | `/hdas/camera_wrist_right/color/image_raw/compressed` |

双目工具内部 `left` 和 `right` 始终对应 `left_raw` 和 `right_raw`。**不会交换图像、交换内参或强制视差为正。** 首次使用时实际核对两路尺寸与时间戳。保存的是收到的 JPEG 解码后以 PNG 无损存放的原尺寸像素，预览缩放和角点标记不写进原图。

两块板均为 12 × 9 个方格，OpenCV 内角点为 11 × 8，共 88 个。已按商品规格预置，开拍前可用尺子跨 10 格核对，分别应为 450 mm 和 150 mm。格距影响外参和深度的米制尺度。

| 板型 | 单格 | 图案尺寸 | 板外形 | 配置 |
| --- | --- | --- | --- | --- |
| GP600 | 45 mm | 540 × 405 mm | 600 × 450 mm | [gp600.json](configs/gp600.json) |
| GP200 | 15 mm | 180 × 135 mm | 200 × 200 mm | [gp200.json](configs/gp200.json) |

旧的 `board.json` 只作模板，当前流程无需填写。历史头部自标结果保留在 `reference/`，不会参与双目拟合。重做整轮时给采集和求解传同一个新 `--root` 数据目录，所有求解命令用同一个新 `--out` 结果目录。综合验收使用另一个独立的 `--root`。默认分别是 `data`、`results`、`validation`。

## 第 1、2 步　头部双目

### 先检查一对图

打开原始相机话题。GP600 横向，先放在头部前约 80 cm，让板面正对镜头。两路都要能看到完整棋盘和白边，避开强反光和手指遮挡。

```bash
cd /home/lixiang/PROJECT/r1pro_calib
source /opt/ros/humble/setup.bash
python3 capture_stereo.py --check
```

只检查一对图，无窗口、不保存。先看两路是否都是 1920 × 1080、均检测到 88 个角点、时间差不超过 5 ms，再看质量提示。若收不到同步对，运行 `python3 capture.py check` 查两端 ROS 时钟差、话题、分辨率、CameraInfo 和关节名。断流检查使用本机单调时钟记录接收时间，电脑与相机存在固定时差也能预览。左右目必须共享时间基准，程序始终按原始消息时间戳配对。

### 采训练图和验证图

```bash
python3 capture_stereo.py --split train
python3 capture_stereo.py --split valid
```

先运行 train。窗口下方显示总序号、当前组、组内第几个、摆板方法、注意事项及已保存数量。等板停稳 1–2 秒并显示 **READY** 后按空格。只有保存成功才进入下一步，重启按当前集合的有效对数续拍。摆板距离和角度是操作提示，程序不会自动判定你是否摆到了指定姿态。窗口中文依赖 Pillow 和 Noto Sans CJK，终端也会打印完整步骤。无桌面时加 `--no-preview`，终端回车保存。按 **q** 退出。

| 训练图序号 | 摆放方式 |
| --- | --- |
| 01–05 | 居中正对镜头，01 约 80 cm。相对 01 依次靠近 10、20 cm，再远离 15、30 cm。最近时板占画面高度约 70%–80% |
| 06–13 | 依次左、右、上、下，每处按近、中两个距离拍摄 |
| 14–17 | 左上、右上、左下、右下，尽量靠边并保留整板白边 |
| 18–23 | 左边靠近、右边靠近，分别倾斜 15°、25°、35° |
| 24–29 | 上边靠近、下边靠近，分别倾斜 15°、25°、35° |
| 30–35 | 左上、右上、左下、右下四个角依次靠近，再近距离顺时针旋转和远距离逆时针旋转，组合倾斜每轴约 15°–25° |

以上角度以正对相机为 0°。提示重复时调整位置、距离或倾角。每对图的 `pair.json` 用 `pose_guide` 保存当时显示的步骤。拍满 35 对后可以补拍，按 q 退出，再单独运行 `--split valid`。验证组另拍 10 个新姿态，依次为近距离、中距离、远距离、画面边缘倾斜和实际抓取区，每组 2 对。无需点击棋盘原点。两目角点顺序自动对齐，歧义太大时拒绝该对。数据在 `data/stereo/{train,valid}/左目时间戳/`，每对含 `left.png`、`right.png`、`pair.json`。默认时间差 5 ms，显式使用 `--max-skew-ms` 时采集和求解需保持一致。

### 离线求解与验收

```bash
python3 calibrate_stereo.py
```

重新读取原图，检查话题、尺寸、frame_id、时间戳、图像重复和验证集近重复姿态。最少需要 15 对训练和 5 对验证。用训练集三折交叉验证及全幅可逆性检查比较针孔五参数、八参数有理模型、鱼眼四参数。左右目保持相同模型类型，K 和 D 分别拟合。固定两目内参后求解双目旋转和平移，再由独立验证集计算验收指标。需要分析特定模型时可传 `--model pinhole`、`rational` 或 `fisheye`，另设 `--out` 便于比较。

| 结果文件 | 内容 |
| --- | --- |
| `results/head.json`、`results/head_right.json` | 各自原图 K、D、模型、来源、覆盖与单图 RMS |
| `results/stereo.json` | 左右目参数、`T_right_left`、基线米数、视差符号、两种分辨率 R1/R2/P1/P2/Q、验证报告 |
| `results/rectify_maps.npz` | 全尺寸和半尺寸两套映射，输入均为 1920 × 1080 原图 |
| `results/epipolar_check.jpg` | 一对校正后验证图加水平参考线，用于检查两图对应点高度 |

基础目标要求留出图两侧单目重投影 RMS 和全尺寸对应角点纵向绝对误差均值都 ≤ 0.5 px，且三角化无无效深度。未达到时写 `stereo_rejected.json` 和预览，不替换原有正式双目参数和映射。严格检查还要求 P95 纵向误差、双目拟合 RMS 和跨目重投影 RMS 都 ≤ 0.5 px。结合覆盖警告和 `verification.by_pair` 检查局部误差，尤其注意四角。

校正视差定义为左图 x 减右图 x。若 `disparity_sign` 为 −1，后续算法要能处理负视差。半尺寸 960 × 540 校正图直接从全尺寸原图采样，使用相应的 `rectification.half` 参数，避免重复去畸变。

```python
import cv2 as cv
import numpy as np

maps = np.load("results/rectify_maps.npz")
def rectify(raw_bgr, eye, size="half"):
    tag = f"{size}_{eye}"   # eye 取 left 或 right
    return cv.remap(raw_bgr, maps[tag+"_x"], maps[tag+"_y"], cv.INTER_LINEAR)
```

格距和左目 PnP 只能检查几何自洽性。如有独立量测，给 `python3 calibrate_stereo.py --known-z z.json` 传一个 JSON 对象，例如 `{"1800000000000000000": 0.800}`，键替换为验证对目录名。值为棋盘图案中心在**原始左目光学系**下的 Z 米数，不能用从外壳到板的斜距代替。程序报告逐对有符号误差、均值和 P95，不用这些距离拟合。

## 第 3、4 步　两腕 RGB 与深度对齐

### 一次采完双腕 RGB

保持机器人静止，移动 GP200，每次只给当前高亮的腕部相机摆板。运行一次下面的命令即可。无需手工切换相机、创建文件夹或移动验证图片。

```bash
cd /home/lixiang/PROJECT/r1pro_calib
source /opt/ros/humble/setup.bash
python3 capture.py intrinsics wrists --preview
```

| 顺序 | 阶段 | 成功保存 | 目录 |
| --- | --- | --- | --- |
| 1 | 左腕训练 | 30 张 | `data/intrinsics/left/` |
| 2 | 左腕验证 | 10 张 | `data/intrinsics/valid/left/` |
| 3 | 右腕训练 | 30 张 | `data/intrinsics/right/` |
| 4 | 右腕验证 | 10 张 | `data/intrinsics/valid/right/` |

每个姿态按提示摆板，停稳后等 **READY**，按一次空格或回车保存一张。程序按原分辨率保存 PNG 和同名 JSON，叠加的角点和提示只在预览里显示。角点不全、模糊、仍在移动、与同侧已保存姿态近重复时，界面显示 **WAIT** 和原因。建议的角度和距离由操作者把握。只有成功保存才切换下一步，按 **Q** 暂停，重新执行同一命令可续拍。最后一张验证图保存后自动退出。两腕各自拍摄 40 张，本轮共 80 张。

![GP200 腕部内参采集界面示例，使用合成棋盘](docs/wrist_preview.png)

右侧 5×5 网格按当前相机和当前训练或验证集单独统计。蓝色表示已保存的内角点覆盖区，黄色描边表示当前帧，深色表示还没有样本。窗口底部的组别提示随采集数量变化。每腕训练组按以下顺序进行。

| 序号 | 摆板提示 |
| --- | --- |
| 01–04 | 正对镜头，从约 30 cm 开始，依次靠近、再靠近、稍远，全程留白边 |
| 05–12 | 左、右、上、下，各拍近距离和中距离 |
| 13–16 | 左上、右上、左下、右下，尽量让角点进入四角区域 |
| 17–20 | 左边、右边依次靠近镜头，各倾斜约 15°、30° |
| 21–24 | 上边、下边依次靠近镜头，各倾斜约 15°、30° |
| 25–30 | 两轴组合倾斜，四个角依次靠近，再做近距离顺时针、远距离逆时针旋转 |

验证阶段另选训练集未用过的新姿态，按近、中、远、边缘倾斜、实际抓取区各 2 张采集。若只需对某一组补拍，可独立使用 `python3 capture.py intrinsics left --split valid --preview`，按需将相机改为 `right`、分组改为 `train`。单组命令按 Q 退出。

### 计算双腕 RGB 内参

自动采集完成时只保存数据，不自动求解或启动深度采集。后续可分别执行下列命令。

```bash
python3 solve.py intrinsics left
python3 solve.py intrinsics right
```

内参每侧最少 15 张训练、5 张验证。默认选用本次重标的结果，写入 `results/left.json` 和 `results/right.json`。同时在相同留出图上对比 [历史彩色 CameraInfo 快照](reference/rgb_intrinsics.json)，保存两组参数和整体、边缘、P95 误差到 `results/left_comparison.json` 和 `results/right_comparison.json`。这份参考文件不会自动刷新，请用 `capture.py check` 核对实际相机。可选 `--wrist-source camera-info` 或 `--wrist-source auto`。自动选择时会使用验证集评分，后续另采新图验收。

### 手臂遮住外缘时，每腕补拍 5 对并自动验证

沿用本机的双腕 RGB 内参和图案居中的 GP200。机器人保持静止，手从板的下方或一侧托住白边，保留全部 88 个内角点。上边和一条侧边的后方尽量留出约 20 cm 的空间。让身体和椅子偏离这两条边，后面可放有纹理的哑光纸箱。

```bash
cd /home/lixiang/PROJECT/r1pro_calib
source /opt/ros/humble/setup.bash
python3 wrist_depth.py capture wrists --recheck --preview
```

![模拟下边被遮挡时的补拍引导，其余三边可用](docs/wrist_depth_recheck.png)

**看右下角的「轮廓」和「可定位」。** 轮廓数表示检测到板面与远背景分离的边数，可定位数表示深度跳变足够清晰、位置足够集中的边数。绿色实线表示可定位，黄色实线表示能看到轮廓但无法稳定定位，灰虚线表示证据不足。两图的框都来自 RGB。右图白点表示扫描线上远背景的起点，遇到空洞时白点和真实板边之间可能有距离。

**READY 后按一次空格或回车**。优先让相邻两边变绿。黄色 READY 也能保存 Z 和已有的板边记录，并占用一组名额。如果长时间只有一边变绿，换一个拍摄角度或背景再保存，无需等四条边都变绿。按 Q 暂停，再运行同一命令续拍。更新脚本后须退出旧进程再重启。补拍期间只读订阅同侧彩色和已对齐深度的 `camera_info`，若收到会把快照和原始时间戳另记在 `observed_camera_info`。缺少快照不影响采图，快照不参与替换内参。

| 每腕序号 | GP200 摆放建议 |
| --- | --- |
| 1 | 居中正对约 45 cm，从下方托住 |
| 2 | 后移到约 55 cm，保持居中正对 |
| 3 | 靠近到约 40 cm，稍微偏左 |
| 4 | 约 45 cm，稍微偏右，在画面内顺时针旋转约 25° |
| 5 | 约 50 cm，改从另一侧托住，逆时针旋转约 25° |

拍满左腕 5 对自动换到右腕，右腕 5 对保存后自动离线验证。补拍只读取本轮的 `data/depth_recheck/left/` 和 `data/depth_recheck/right/`，报告为 `results/depth_recheck_left.json` 和 `results/depth_recheck_right.json`。保留先前的 10 对数据和原报告。若只需离线复算这批图像，运行 `python3 wrist_depth.py verify wrists --recheck`。

补拍模式沿 RGB 预测外框的法线在 ±40 px 内寻找分界。轮廓检测允许较宽的空洞或过渡带，最多 24 个采样点。单边定位要求两侧各至少 2 个连续有效点，中间最多 3 个缺失或过渡点。每边至少 8 条集中且有足够跨度的扫描线才可定位。报告里的 `offset_by_edge_px` 按投影四角的环序记录单边法向偏移，正值朝外，无法定位时为空。若只有一条边或两条对边，可保留单边测量，不输出二维偏移。多边偏移无法用同一平移解释时也不输出二维偏移。

`summary.visible_sides` 和 `summary.localized_sides` 分别统计轮廓边数和可定位边数。`summary.measured_edges`、`summary.partial_edges` 和 `summary.indeterminate_edges` 分别统计四边测量、相邻边粗估和二维偏移不可判定的图像对数。局部估计不能直接用作全图校正量。离线验证会从原图重新计算，原始 JSON 里的 `edge_preview` 仅反映拍照时的版本。

### 常规采集双腕 RGB 和对齐深度，每腕 10 对

已拍过的 RGB 内参图可以保留。每对新数据包含**同一只腕相机的彩色图和对齐深度图**。保持机器人静止，只移动 GP200。先在左腕前约 35 cm 居中摆好，完整露出 200 × 200 mm 的四条外边，板后留至少 10 cm 的距离，手指和夹爪避开四边。不要让板平贴桌面或墙壁。

```bash
cd /home/lixiang/PROJECT/r1pro_calib
source /opt/ros/humble/setup.bash
python3 wrist_depth.py capture wrists --preview
```

左腕 10 对采满后自动切换到右腕。把板移到右腕前，按同样的顺序再拍 10 对。全部保存后程序退出。只订阅当前腕部的两路图像。

| 侧别 | 彩色图 CompressedImage | 对齐深度 Image |
| --- | --- | --- |
| 左腕 | `/hdas/camera_wrist_left/color/image_raw/compressed` | `/hdas/camera_wrist_left/aligned_depth_to_color/image_raw` |
| 右腕 | `/hdas/camera_wrist_right/color/image_raw/compressed` | `/hdas/camera_wrist_right/aligned_depth_to_color/image_raw` |

![双腕深度采集预览，使用合成数据](docs/wrist_depth_preview.png)

左图为彩色图，右图用固定色标显示深度，暖色近、冷色远、黑色无有效深度。白框是根据 RGB 角点和图案居中假设估算的板外缘。两图上的点和线都来自 RGB，仅供观察。看右侧板与背景的颜色分界是否贴近白框。板内 Z 中位数表示沿光轴的深度，统计区为内角点围成的区域向内缩两像素。

| 每腕序号 | 摆板方式 |
| --- | --- |
| 01–03 | 居中正对镜头，分别约 35、45、55 cm。近处板内发黑时稍微后退 |
| 04–07 | 约 45 cm，依次移到画面左、右、上、下，板外留出一圈背景 |
| 08–09 | 回到中央，先让左边靠近镜头，再让上边靠近镜头，分别倾斜约 15°–25° |
| 10 | 在常用抓取距离让板的右下角靠近镜头，两个方向各倾斜约 15°–25° |

每个姿态停稳 1–2 秒，等 **READY**，核对实际摆板后按一次**空格或回车**。角度和距离按现场条件调整，界面按成功保存数量提示下一步。**Q** 暂停，重新执行同一命令续拍。每对以 RGB 原始时间戳命名，分侧写入 `data/depth/left/` 和 `data/depth/right/`。PNG 为无叠加彩色图，NPY 保留原始深度，JSON 记录时间戳、话题、坐标系、编码、单位、角点和姿态提示。缺文件时会指出样本名。需另开一轮时可指定新的 `--root`，验证时传入同一目录。

**WAIT 排查**

- 只收到一路时，另一半显示等待。看终端列出的实际 `frame_id`、深度编码和消息帧率，检查当前电脑能否收到两个图像话题。仅列出 `camera_info` 或话题名无法确认收到了图像。
- 两路均需 640 × 480、同一光学系、原始时间戳差 ≤ 20 ms。程序用本地接收时间判断停流。16UC1 默认每单位 0.001 m，若设备配置不同，采集时用 `--depth-scale` 指定实际米数。32FC1 按米读。
- 棋盘需检测到 88 个清晰角点。估算的外框四周至少留 12 像素。板内有效深度至少 64 个像素且占比 ≥ 10%，拍摄时尽量减少黑色空洞。连续检测到相近位置后允许保存，已拍过的相似姿态会提示调整。**READY 只表示可以保存，不能据此判定深度精度合格。**
- 只需单腕额外补拍时，可沿用 `python3 wrist_depth.py capture left --preview` 或将 `left` 换成 `right`。单腕命令为手动模式，按 Q 结束，支持 `--depth-topic` 指向同侧已对齐的 `sensor_msgs/Image`。

### 离线验证双腕深度

先确认 GP200 图案在板上居中。图案为 180 × 135 mm，横放时左右白边应各约 10 mm，上下白边各约 32.5 mm。确认后运行以下命令，同时检查深度和板外缘偏移。

```bash
python3 wrist_depth.py verify wrists --centered-gp200
```

图案偏心或未确认时，运行 `python3 wrist_depth.py verify wrists`，只比较板面 Z。之后核实居中即可用原数据加参数复算。验证读取 `results/left.json` 和 `results/right.json`，写入 `results/depth_left.json` 和 `results/depth_right.json`。仅需单腕时将 `wrists` 换成 `left` 或 `right`。

- `samples[].median_bias_mm` 是深度图实测 Z 减去 RGB 内参和棋盘位姿推算的板面 Z 的中位数，正值表示读数偏远。`p95_abs_mm` 为该图板内有效像素绝对差的第 95 百分位。推算值受内参及格距误差影响。
- `samples[].alignment.shift_xy_px` 表示由板边估算的深度相对 RGB 偏移，向右、向下为正。四边深度跳变证据不足时标为 `indeterminate`，可看 `reason` 和各边支持数。优先排查板后背景距离、手指遮挡和边缘空洞。
- `summary.measured_z` 和 `summary.measured_edges` 是可计算的对数。只测板面 Z 无法证明像素对齐，有限板边也不能证明整幅图像处处对齐。验证程序不会改写相机驱动、RGB 内参或手眼外参。

## 第 5–7 步　头部与双腕手眼外参

### 固定、关节与棋盘原点

- **每个相机的 train 和 valid 期间，板和底盘都不能移动。** 换到下一相机前可以重新选板位。腕部每侧整组采集还要固定躯干。姿态应包含至少两个不平行的转轴，只有平移或只转单关节会退化。
- 先执行 `python3 capture.py check`。核对 `/hdas/feedback_torso` 的四个躯干角和 `/hdas/feedback_arm_left`、`/hdas/feedback_arm_right` 的七个实测臂角，单位 rad。只有组名时，确认 position 对应 URDF 的躯干关节 1–4、同侧臂关节 1–7 后使用下方的 `--hdas-order`。能从单关节名识别排序时可去掉该选项。
- 关节与图像匹配误差上限 20 ms，曝光附近检查静止，关节极差上限 0.003 rad。停稳约 1 秒再保存。若报反馈不足或时间差过大，核对主机时钟、话题频率与时间戳。
- 默认运动学模型为工作区 `R1PROVRTeleop/r1pro_model_baselines/04_galaxea_sdk_e1_non2026/r1pro_urdf/urdf/r1pro.urdf`。请核对实机版本和夹爪参考系。如需替换，每条手眼求解、合并和验收命令使用同一 `--urdf 文件路径`。
- 在棋盘一角的白边做小标记，勿覆盖图案。**点击靠标记的同一个实体内角点**，程序会在四个黄圈中确认原点并保存。板在图像中转动时也要认准标记。点击只定编号，求解用自动检测的亚像素位置。单靠程序不能识别所有 180° 反选。
- 手动分组模式可按空格或终端回车保存，求解前运行 `python3 label.py head --stage handeye --split train` 补标。相机名和 split 随采集组修改。加 `--redo` 可更正已标注照片。无桌面采集时去掉 `--preview` 和 `--guided`，指定单侧和分组，再在有桌面的机器补标。引导模式仅支持点击黄圈保存。

### 第 5 步　GP600 固定，改变躯干姿态

**推荐使用中文分步引导**。固定 GP600，保持底盘和双臂不动，只改变躯干姿态。使用头部左目与四个躯干关节角求解。右目安装外参由后续 `solve.py combine` 用已标定的左右目关系推导，无需再拍一轮右目。

```bash
cd /home/lixiang/PROJECT/r1pro_calib
source /opt/ros/humble/setup.bash
python3 capture.py handeye head --guided --preview --hdas-order
```

1. 首张让整板在画面中央，四周留出运动余量。棋盘一角白边贴小标记。整个训练和验证期间都要保持板和底盘的位置不变。
2. 调整躯干后停稳 1–2 秒，等界面显示 READY。每张都用鼠标左键点同一实体标记旁的黄色内角点，点击即保存。引导模式下空格和回车不保存，避免漏记原点。
3. 按提示依次拍基准与俯仰 5 张、左右偏航 5 张、组合转动 6 张、高度与朝向 4 张。右侧显示相对第一张的变化，低头为正、机器人左转为正。角度是建议值，按实际可见范围和设备运动限制调整。READY 表示图像质量和关节反馈符合采集条件，仍须人工确认姿态和原点。
4. 训练满 20 张且转动离散度第二奇异值达到 4° 后自动切换至独立验证。未达标时按提示补拍不同方向的训练姿态。验证组选择 5 个新姿态，收齐后自动退出。程序只订阅数据，不控制机器人。
5. 按 Q 暂停。板和底盘没动时，执行同一命令可续拍。若移动了板或底盘，请用新的 `--root` 开始一轮，求解时传相同的 `--root`。默认数据目录为 `data/handeye/train/head` 和 `data/handeye/valid/head`。
6. 收齐后运行 `python3 solve.py handeye head`，检查 `results/handeye_head.json` 中的独立验证误差。通过验收前请保留板位。

需要手动分组时仍可使用下方命令，每组结束后按 Q 退出。

```bash
python3 capture.py handeye head --split train --preview --hdas-order
python3 capture.py handeye head --split valid --preview --hdas-order
python3 solve.py handeye head
```

### 第 6、7 步　GP200 固定，分别改变左右腕姿

**每个腕部独立标定。** 使用 GP200 小板，12 × 9 方格、11 × 8 内角点、单格 15 mm。与头部 GP600 的角点数相同，程序不能自动判定实际边长。先收起视野中的其他棋盘。腕部手眼计算只需要该侧的 RGB 内参、彩色图、实测臂角和躯干反馈，可以独立于头部验收进行。以前移动棋盘采的内参图、深度图都不能代替本次数据。

#### 准备和启动

1. 在 GP200 选定一角的白边做小标记，把板固定在稳固的支架或桌面上。从常用工作距离开始，让镜头能看到整板和白边，并给改变视角留出空间。避开夹爪遮挡和反光。手不要扶板。
2. 同侧从第一张训练到最后一张验证都要保持板、底盘和躯干不动，仅通过已有的操作方式调整对应机械臂。全程确认运动空间和线缆余量。相机安装不能松动。程序只订阅反馈，不发送任何动作。画面中的角度是观察建议，不是单个关节的目标值。
3. 以下命令在有图形桌面的工作站执行。保留 `--hdas-order` 的前提是已确认本机 HDAS 整组反馈的关节顺序。左腕先采，完成后自动转到右腕。**只有在右腕还没有样本时才能为右腕重新选择板位。** 如果两腕共用一个板位，也可以全程不挪板。

```bash
cd /home/lixiang/PROJECT/r1pro_calib
source /opt/ros/humble/setup.bash
python3 capture.py handeye wrists --guided --preview --hdas-order
```

也可以依次单独启动，每侧各一条。共用同一保存目录，选择一种方式即可。先拍右腕时把右腕命令放在前面。

```bash
python3 capture.py handeye left --guided --preview --hdas-order
python3 capture.py handeye right --guided --preview --hdas-order
```

![腕部引导界面示例，使用合成棋盘和示例统计](docs/wrist_handeye_preview.png)

#### 每侧采集顺序

| 张号 | 组别 | 操作 |
|---|---|---|
| 训练 01–05 | 正视、左右斜看 | 正视居中，分别从棋盘左右两侧朝板心观察，约 10° 和 20° |
| 训练 06–09 | 上下斜看 | 上下各两张，保持镜头朝向棋盘，约 10° 和 20° |
| 训练 10–13 | 画面内旋转 | 板固定，改变腕姿，让图案相对首张顺时针和逆时针各转约 12°、25° |
| 训练 14–17 | 组合角度 | 从左上、右上、左下和右下观察，两个方向各约 10°–15° |
| 训练 18–20 | 距离和方向 | 近、远和常用工作距离各一张，同时换观察角度 |
| 必要时补拍 | 第二转轴 | 对比已存与保存后预计覆盖，改绕另一方向旋转，不能只做平移或一直转最后一个关节 |
| 验证 01–05 | 未用于求解的新姿态 | 近处右上、远处左下、左侧加顺时针、上侧加逆时针、实际工作视角 |

- 停稳 1–2 秒，出现 **READY** 后点击标记旁的同一个黄色内角点。不要每次都按屏幕中的左上位置点击。每次确认终端出现“已保存”且计数增加，再换姿态。空格和回车不会保存。**READY 只代表采集检查通过**，仍需人工核对当前板型、位姿和标记。误点导致方向不一致时，等画面刷新后重新点击。
- 界面显示相对本侧首张的夹爪转角和位移。程序使用同侧七个实测关节做正运动学。右侧“保存后预计”按加入当前帧后的所有训练姿态计算，可能比已保存值低。至少 20 张训练且第二独立转轴离散度达到 4° 后进入验证。验证不改变训练覆盖，满 5 张后结束该侧。
- 同侧彩色图 640 × 480，手臂和躯干各自对齐到图像时间戳，时差各不超过 20 ms。曝光附近和同侧整轮躯干关节极差限制均为 0.003 rad。启动时需短暂积累反馈。若一直 WAIT，按右下角原因检查话题、静止、清晰度、遮挡或重复姿态。保持镜头朝向板心时，画面相似也可能是新视角，因此同时检查末端转角和棋盘像素位移。
- 按 Q 暂停，保持本侧板位、底盘、躯干和相机安装不变，再执行原命令即可续拍。不要同时运行两个采集进程。若板或底盘移位，选择单侧命令并用新目录重新采该侧，如 `--root data/wrist_handeye_02`，求解时带上相同的 `--root`。新目录不会自动包含另一侧数据。
- 每张有同名 PNG 原图和 JSON 记录，存放在 `data/handeye/{train,valid}/{left,right}/`。JSON 包含帧时间、同侧臂角、躯干角、角点、选中原点和步骤。程序不检测板或底盘是否被外力移动。原点跨帧方向检查假定视角转动幅度适中，无法识别所有误点。

#### 仅求解手眼外参

```bash
python3 solve.py handeye wrists
```

读取现有 `results/left.json` 和 `results/right.json`，分别写入 `results/handeye_left.json` 与 `results/handeye_right.json`。这条命令不会重算头部或改写综合外参。单侧先拍完时可先运行 `python3 solve.py handeye left` 或 `python3 solve.py handeye right`，建议在拆除板位前查看本侧验收。重复求解会更新对应输出文件。

结果 `transforms` 中的 `T_left_gripper_link_left_optical` 和 `T_right_gripper_link_right_optical` 分别将同侧腕部 **RGB 光学系** 的三维点变换到夹爪本体，平移单位为米。夹爪尖端或自定义 TCP 还需额外的本体到工具变换。

正式结果用 Park 初值和稳健重投影优化。单独列出的 `park_only` 只用于对照。每张独立验证图都要满足固定棋盘原点平移差 ≤ 5 mm 且转角差 ≤ 0.5°。检查 `validation.passed` 和逐张误差。未通过时保留样本并检查板位、角点方向、实测关节与模型。不能仅凭训练像素误差判断实机抓取精度，也不能依据同一验证组自动换算法。

#### 双腕多轮优化与冻结重放

已有两轮独立的 GP200 数据时，可运行下列离线命令。每轮内保持底盘、躯干和板位固定，轮与轮之间可以更换板位。程序复用 `results/left.json` 和 `results/right.json`，将视觉修正候选单独写到 `results/wrist_optimized/`。旧版 `combine` 和机器人控制均不会加载这些候选。

```bash
python3 optimize_wrists.py fit --roots data data/wrist_handeye_02
python3 optimize_wrists.py replay
```

详见[实测对比、坐标换算与新数据验收](docs/wrist_optimization.md)。使用联合模型时，安装矩阵和同一文件中的关节修正系数需要配套使用。

#### 可选的手动分组命令

```bash
python3 capture.py handeye left --split train --preview --hdas-order
python3 capture.py handeye left --split valid --preview --hdas-order
python3 solve.py handeye left

python3 capture.py handeye right --split train --preview --hdas-order
python3 capture.py handeye right --split valid --preview --hdas-order
python3 solve.py handeye right
```

手动求解最低要求为每路 12 个训练姿态、3 个有效的留出姿态，建议按引导收齐。各路验收后可用 `python3 solve.py combine` 合并已有结果。`python3 solve.py handeye all` 会连头部一起重新求解并合并。验证组不参与安装矩阵或板位置的拟合。

单路报告为 `results/handeye_head.json`、`handeye_left.json`、`handeye_right.json`。检查逐帧板位姿差、中位数、P95 和最大值。每个留出姿态的平移和旋转差目标为 ≤ 5 mm 和 ≤ 0.5°。合并时核对 URDF 哈希、双目参数和各路内参快照。合并文件 `results/extrinsics.json` 可以在指标未达标时生成以便排查，使用前先查 `component_goals_met`。换了内参需重新求对应手眼并合并。

### 坐标系与调用

`T_A_B` 把 B 系坐标映射到 A 系，平移为米。原始相机光学系 x 向右、y 向下、z 向前。用 B、T、G、L、R、C、P 分别表示基座、躯干末端、夹爪本体、头部左目、头部右目、腕部相机和棋盘。三个训练组的棋盘位姿分别估计。

```text
头部     T_B_P = T_B_T(q_torso) · T_T_L · T_L_P
右目     T_T_R = T_T_L · inverse(T_right_left)
腕部     T_T_P = T_T_G(q_arm) · T_G_C · T_C_P
```

`transforms` 保留 `T_torso_link4_head_optical` 作为左目别名。转换原始光学系三维点到 `base_link` 的示例在下方。关节角取图像曝光时刻的实测值。用 Q 反投影得到的校正左目点先乘 R1 的转置，回到原始左目光学系。单个 RGB 像素还需要独立深度或几何约束才能确定三维位置。

```python
import json
from pathlib import Path
import numpy as np
from handeye import Robot, WRISTS
from mounts import STEREO_KEYS

calib = json.loads(Path("results/extrinsics.json").read_text())
robot = Robot(Path(calib["urdf"]))

def to_base(cam, point_m, torso_q, arm_q=None):
    T = robot.fk("torso", torso_q)
    if cam in WRISTS:
        T = T @ robot.fk(cam + "_arm", arm_q)
    T = T @ np.array(calib["transforms"][STEREO_KEYS[cam]])
    return (T @ np.r_[point_m, 1.0])[:3]
```

<a id="common-verify"></a>

## 第 8 步　四路独立验收和夹爪投影

### 使用已整理的标定包对比 rigid 和 joint

准备**一块 GP200**，用不遮挡方格的标记贴标出一角白边。选在两腕都能观察、头部双目也能识别 88 个内角点的共同工作区。左侧、中央、右侧均指这个工作区内的板位。左右不必选在机械臂行程极限。板可以斜放，但要固定牢靠。本次只用四路彩色图和实测关节角。

```bash
cd /home/lixiang/PROJECT/r1pro_calib
source /opt/ros/humble/setup.bash
python3 common_verify.py capture --hdas-order
```

`--hdas-order` 沿用本机已确认的整组反馈顺序，手臂关节 1–7、躯干关节 1–4。脚本只读订阅当前相机及相关反馈。用原有遥操作方式改变腕姿，程序不控制机器人。

1. 先固定底盘和躯干，将板放在左侧。窗口显示板位、相机、进度、角点、清晰度和时差。确认后按 **Enter**。该键只确认板位。
2. 每次停稳 1–2 秒，等 **READY**，用鼠标左键点白边标记旁的黄色内角点。黄圈内点击会吸附到原图角点，圈外不保存。不同相机里板可能旋转，要认同一个实体标记，不能始终点屏幕左上角。跨相机误点对角可能无法自动识别。
3. 按下表采满 **16 张**。相机会自动切换。**从头部换到腕部、从左腕换到右腕时都不能移板**。各路依次拍摄，无需四路同时曝光。
4. 看到新板位提示后再把板移到中央，固定后按 Enter。中央完成后同样换到右侧。共 **48 张**，最后一张保存后自动离线验收。

| 每个板位的顺序 | 数量 | 动作 |
| --- | ---: | --- |
| 头部左目 | 3 | 机器人和板保持静止，分三次点击，测重复性 |
| 头部右目 | 3 | 继续保持静止，检查双目一致性 |
| 左腕 | 5 | 只调整左臂，依次正看、左斜看、右斜看、从上方斜看、常用抓取视角 |
| 右腕 | 5 | 只调整右臂，按同样顺序换五个视角 |

[查看采集界面示例](docs/common_preview.png)（历史左腕图像回放，进度为演示值）。无图时先核对窗口里的话题，必要时运行 `python3 capture.py check`。程序检查完整角点、清晰度、连续两帧稳定性及曝光附近反馈。图像和关节反馈的时间差不超过 20 ms，同板位各躯干关节的角度极差不超过 0.003 rad。新板位与之前的左目画面过于相似时，界面会提示移板。程序无法仅靠关节反馈发现底盘或板被碰动。

**暂停与复算**　按 Q 或 Esc 暂停。当前板位、底盘和躯干都未移动时，原命令会从首个未完成的相机继续。若中途移位或另采新一轮，用 `--root validation/common_02` 指定新的空目录。原图和同名反馈 JSON 保存在 `validation/common_01/<板位>/extrinsics/<相机>/`。已采齐时重复运行只复算，保留原始数据。以下命令无需 ROS 或机器人。

```bash
python3 common_verify.py verify --root validation/common_01
```

**怎么看结果**　用浏览器打开本轮目录的 `comparison.html`，逐帧矩阵和数值在 `comparison.json`。可先试用[交互报告示例（模拟数据）](docs/common_report_demo.html)。

采集时记录参数和原图的 SHA-256，续拍及复算时检查。每张图从原图重检角点，按相机模型求一次棋盘到光学系的位姿。两版共用这个位姿及同一组反馈，分别计算 `T_torso_board = T_torso_camera @ T_camera_board`。两版读取 [calib_result](readme/calib_result/) 中的固定内参、头部外参、同侧 `gripper_link` 安装外参及配套 URDF。只有 joint 在计算腕部正运动学时应用关节偏置与重力矩修正。程序不重拟合也不改写标定包。

- 每个板位单独取左目三张图的平均位姿作参考。先看左目重复性和右目对左目，再看左右腕各自相对左目的 15 张。右腕对左腕使用同板位左腕五张的均值作参考。
- 位置偏差是标记旁内角点在 `torso_link4` 下的三维距离，旋转偏差是相对旋转角。单帧同时满足 ≤ 5 mm、≤ 0.5° 才达标。两版都保留超限和超出训练范围的帧。按板位切换 XY、XZ、YZ，点击点位或最大偏差记录定位到逐帧数据。
- 这一步检查相机间的一致性。要核对抓取点的绝对误差，还需独立测量工作区基准点。不要用这批验收图再拟合参数后把它们当成独立验证。

### 旧版单板位验收

以下命令沿用 `results/extrinsics.json`，只验收一版固定外参。使用上面的双版本引导时跳过此段。

另选抓取工作区内的新板位，固定一块 GP200。固定底盘与躯干。四路可以先后观察，整轮都用同一实体原点。头部左右目分别采几帧，左右腕分别改变姿态，每路至少两张有效图。换板位时四路统一换新的 `--root` 目录。

```bash
python3 capture.py verify head --preview --hdas-order
python3 capture.py verify head_right --preview --hdas-order
python3 capture.py verify left --preview --hdas-order
python3 capture.py verify right --preview --hdas-order
# 如需补标，运行 python3 label.py --root validation
python3 solve.py verify --root validation
```

`validation/verification.json` 报告头部左目重复性、两腕相对头部、右目相对左目、右腕相对左腕的偏差。检查 `component_goals_met`、`cross_camera_goals_met`、逐图误差与上面的独立深度报告。跨相机一致性无法排除 URDF 和关节零偏等共同误差。要确认原先约 30 mm 偏差是否消除，另用基座系下独立测量的多个工作区点检查绝对三维误差。

可选 CAD 对照需提供与实拍开合状态一致的定制夹爪 STL 和 CAD 到对应 gripper_link 的刚性安装矩阵。矩阵文件是 4 × 4 JSON 数组，平移为米。只有两个坐标系完全重合时才用 `--aligned` 替代 `--mount`。

```bash
python3 capture.py cad head --arm left --preview --hdas-order
python3 project_gripper.py --image data/cad/head/实际时间戳.png --side left \
    --mesh 夹爪.stl --units mm --mount T_gripper_cad.json
```

右侧同时替换 `--arm` 和 `--side`。投影轮廓和报告写在 `results/cad/left/` 或 `results/cad/right/`。可加 `--landmarks 点对.json`，字段 `xyz` 是 N × 3 个 CAD 点，单位随 `--units`，`uv` 是 N × 2 个实测原图像素。轮廓不模拟场景遮挡或手指开合。像素残差不能直接当作三维毫米误差。

## 离线测试与旧数据

```bash
python3 -B -m unittest discover -s tests
```

旧版三路单目固定板模式仍由 `capture.py extrinsics` 和 `solve.py extrinsics` 支持，可用 `--extra-root` 提供附加固定板位。旧版 `--head-arm` 方式要求把板与一侧夹爪刚性连接。请为旧模式使用独立结果目录，避免覆盖新流程的同名文件。随附 ChArUco 示例只用于旧流程回归测试，需要 OpenCV aruco 模块。

```bash
python3 -m zipfile -e demo.zip demo
python3 solve.py intrinsics --root demo/data --out demo/results --board demo_board.json
python3 solve.py extrinsics --root demo/data --out demo/results
python3 solve.py verify --root demo/validation --out demo/results
```
