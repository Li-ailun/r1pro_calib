# 星海图 R1 Pro 三路 RGB 标定代码核查

调研日期为 2026-12-14。目标是头部左目、左腕、右腕的内参和相对于机器人刚性连杆的外参。检索覆盖 GitHub 仓库、源码和提交记录、星海图公开文档及中文和英文网页，也查了 Gitee 和 Hugging Face。重点交叉搜索了 R1 Pro、R1Pro、Galaxea、R1、HDAS 话题名、连杆名、ChArUco、calibrateHandEye、hand-eye 和手眼标定。公开检索可能遗漏未索引的仓库。

**结论**　有 R1 Pro 专用代码可以参考，但未查到同时公开三路完整求解、独立真机验收和高精度结果的 R1 Pro 仓库。建议按硬件选择内参读取方法，用 ROS-Industrial 做独立求解对照，用 Team-Robo 的留出姿态方法验收。以下数据来自另一台 R1，不能把其中的参数装到自己的 R1 Pro 上。

## 直接对应 R1 Pro 的代码

| 仓库或文件 | 核实到的内容 | 适用范围和限制 |
| --- | --- | --- |
| [ZJU-Walker/r1pro_control](https://github.com/ZJU-Walker/r1pro_control/tree/5d8e76f0d9f98fab3b7fba11908becc456540de6/camera_calibration_ros2) | [内参读取](https://github.com/ZJU-Walker/r1pro_control/blob/5d8e76f0d9f98fab3b7fba11908becc456540de6/camera_calibration_ros2/get_intrinsic.py#L5-L22)取 ZED HD720 已校正参数。[采集端](https://github.com/ZJU-Walker/r1pro_control/blob/5d8e76f0d9f98fab3b7fba11908becc456540de6/camera_calibration_ros2/aruco_ee_detect_ros2.py#L59-L74)观测末端单枚 48 mm 标记，使用自定义末端话题，包含运动目标发布器。 | 可参考固定头相机看移动标记的几何关系。没有核实到同一套代码的双腕和独立精度报告。未核实到根目录许可文件，按公开可读代码处理。不要直接启动控制脚本。 |
| [DimensionalOS/dimos，R1 Pro 头相机](https://github.com/dimensionalOS/dimos/blob/60aee3c05e86ae15c9e38df960918414cf1904c1/dimos/robot/galaxea/r1pro/head_cameras.py#L15-L27) | 这台机器使用 GMSL2 相机。[读取代码](https://github.com/dimensionalOS/dimos/blob/60aee3c05e86ae15c9e38df960918414cf1904c1/dimos/robot/galaxea/r1pro/head_cameras.py#L90-L118)从厂商文件取未校正的左右眼 K、D，使用八参数 rational_polynomial。 | 该实现默认读取机载端 `/opt/galaxea/body/stereo.yaml`，对应 1920×1536。需核对实机文件、机型和图像处理过程。本工作站未找到该目录。双目之间的外参与头部相对躯干的外参是两个不同量。 |
| [Avant-US/R1PROClients 实机话题记录](https://github.com/Avant-US/R1PROClients/blob/58e1ca992605d166d0ef2a3e08469faed5009b50/new/r1pro_chassis/docs/r1pro_ros2_topics_and_cameras.md) | 另一台实机头左目 640×360，双腕 640×480。两腕有 CameraInfo，头左目未见。 | 仅说明同名话题可以有不同配置，不能复制其参数。 |
| [jarkenau/r1pro-charuco-mount](https://github.com/jarkenau/r1pro-charuco-mount) | 2026 版末端夹具，用于固定头相机、移动标定板。 | 适配 200 × 150 × 4 mm 实体板。现有 A4 图案本身就有 243 × 189 mm，不能直接装入。 |
| [wrist-video-policy 机器人端](https://github.com/jerryliujy/wrist-video-policy/blob/356c0453abcdb3989683725e176e3b75d054584d/clients/README.md#hand-eye-calibration) | 展示怎样使用腕相机光学系到工具系的 `tool_from_camera`。 | 要求用户提供标定结果。工具坐标与夹爪本体不重合时要再做一次固定坐标变换。 |

星海图的 [R1 传感器采集文档](https://github.com/userguide-galaxea/Product_User_Guide/blob/galaxea/main/docs/zh/Guide/R1/R1_Sensor_Calibration_Data_Collection_Method.md)以采集和回传为主。[R1 Pro 2026 规格](https://docs.galaxea-dynamics.com/R1Pro/docs/2026/)有多种腕部镜头。先在真机运行 `python3 capture.py check`，确认左右、时间戳、分辨率、原图或校正图，再选模型。当前 [vision.py](../vision.py) 的拟合分支为普通五参数和 OpenCV 鱼眼四参数。如果实机使用八参数有理模型，不宜简单截成五项。可保留原模型在独立图上投影比较，或先匹配校正图与新 K。

### ZJU 代码中容易误读的两处

1. [RANSAC 源码](https://github.com/ZJU-Walker/r1pro_control/blob/5d8e76f0d9f98fab3b7fba11908becc456540de6/camera_calibration_ros2/camera_cali_ransac.py#L195-L219)里的 0.01 m 是筛选内点的距离门槛。它配准视觉标记中心和末端坐标。若两者有安装偏移，转动末端会改变这个偏移在基座系中的方向。这个门槛无法证明独立误差小于 10 mm。
2. [Tsai 脚本](https://github.com/ZJU-Walker/r1pro_control/blob/5d8e76f0d9f98fab3b7fba11908becc456540de6/camera_calibration_ros2/camera_cali_v2.py#L28-L94)依赖固定的 CSV 路径，将末端到标签的平移设成零，直接把相乘后的机器人位姿送入求解器。若反馈是夹爪在基座下的位姿，固定头相机的手眼求解应先对机器人位姿取逆。参考 [MoveIt 的分支处理](https://github.com/moveit/moveit_calibration/blob/ros2/moveit_calibration_plugins/handeye_calibration_solver/src/handeye_solver_opencv.cpp#L150-L178) 和 [OpenCV 的输入定义](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)。只在输出端取逆不能修复输入方向。

## 有完整数据的相近机型

[Team-Robo/public-manip-R1](https://github.com/Team-Robo/public-manip-R1/tree/f4cb7d2f173be7fc62d6d3395c04b82433d00ee7/calibration) 使用 ROS 2 Humble、D455 头相机、两台 D405 腕相机、7 × 5 格 ChArUco 板。其目标为至少三个新姿态，每个姿态都低于 10 mm 和 3°。作者将三路结果均标为暂定。这个门槛属于该项目，不代表你的应用要求。

我用 [benchmark_r1.py](benchmark_r1.py) 在 OpenCV 4.5.4 重算了五种算法。下表为**未参与求解的姿态相对训练参考位姿的最大平移差，单位 mm**。完整的训练和验收 RMS、最大平移和旋转差在 [comparison.csv](comparison.csv)。

| 相机 | 训练 / 验收数 | Tsai | Park | Horaud | Andreff | Daniilidis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [头部 D455](https://github.com/Team-Robo/public-manip-R1/blob/f4cb7d2f173be7fc62d6d3395c04b82433d00ee7/calibration/data/head_d455/validation.json) | 17 / 6 | 18.50 | 16.47 | 16.46 | 226.49 | 16.53 |
| [左腕 D405](https://github.com/Team-Robo/public-manip-R1/blob/f4cb7d2f173be7fc62d6d3395c04b82433d00ee7/calibration/data/left_d405/validation.json) | 16 / 1 | 4.13 | 4.17 | 4.15 | 8.15 | 4.09 |
| [右腕 D405](https://github.com/Team-Robo/public-manip-R1/blob/f4cb7d2f173be7fc62d6d3395c04b82433d00ee7/calibration/data/right_d405/validation.json) | 14 / 2 | 19.55 | 19.56 | 19.57 | 23.65 | 19.85 |

训练集用于估计相机安装变换和参考板位姿，验收集只做比较。固定头部看夹爪上的板，检查板相对夹爪是否保持固定。腕相机看静止板，检查板相对该臂基座是否保持固定。三路均使用各自的坐标系。数据是已经估出的刚体位姿，无法用它重新检验角点、内参或像素优化，也无法测量基座系下的绝对定位误差。

Park、Horaud、Daniilidis 的三路共 9 组留出统计与仓库公布值逐项相符，差值小于 0.001 mm 或 0.001°。Tsai 和 Andreff 是本次补算。头部 Andreff 在这批数据上明显异常。左腕只有一个独立姿态，不能据此判断长期稳定性，也不宜根据这张表给算法做通用排名。

## 提高精度时优先参考的求解器

| 项目 | 可直接借鉴的部分 |
| --- | --- |
| [ROS-Industrial industrial_calibration](https://github.com/ros-industrial/industrial_calibration/blob/main/examples/extrinsic_hand_eye.cpp#L121-L185) | 首选独立基线。支持固定相机和腕相机两种几何，筛选异常观测，联合优化相机和靶板安装位姿。附 [16 组 ChArUco 图像和位姿](https://github.com/ros-industrial/industrial_calibration/blob/main/examples/data/test_set_charuco/cal_data.yaml)及[离线 GUI 说明](https://ros-industrial.github.io/industrial_calibration/page_extrinsic_hand_eye_calibration.html)。[手眼投影函数](https://github.com/ros-industrial/industrial_calibration/blob/main/core/include/industrial_calibration/core/utils.h#L16-L39)只接收针孔焦距和主点，须使用已去畸变图像及相应 K。示例中的 6 mm 是与同图 PnP 平均差的测试门槛。 |
| [MoveIt Calibration ROS 2](https://github.com/moveit/moveit_calibration/blob/ros2/moveit_calibration_plugins/handeye_calibration_solver/src/handeye_solver_opencv.cpp#L93-L178) | 适合核对矩阵方向和五种 OpenCV 解法。换成图形界面本身不会消除姿态、时间戳或镜头误差。 |
| [mrcal](https://github.com/dkogan/mrcal) | 适合查看[投影不确定度](https://mrcal.secretsauce.net/uncertainty.html)和分区域残差，排查画面边缘精度。需适配数据格式和角点。 |
| [Kalibr](https://github.com/ethz-asl/kalibr) | 有[多种镜头模型](https://github.com/ethz-asl/kalibr/wiki/Supported-models)。若采用其[标准靶板流程](https://github.com/ethz-asl/kalibr/wiki/Calibration-targets)，可另印 AprilGrid。原来的 ChArUco 不能直接当作 AprilGrid。手腕会相对头部运动，不能将三路当作刚性多相机阵列求一个固定外参。 |

## 用于本机的实验设计

1. **内参**　保留出厂 K、D 和图像流信息。用同一批新照片比较出厂参数和重标参数，分开看中心、四角和典型工作距离的像素误差。实测板尺寸和两个方向的缩放比例。
2. **两腕**　保留现有 [Park 初值与鲁棒重投影优化](../handeye.py#L90)，用一致的实测关节、板尺寸和坐标约定与 ROS-Industrial 交叉核验。两次解算必须使用同一批训练图和独立验收图。
3. **头部**　现有[头部解](../handeye.py#L125)依赖双腕对板位姿的平均值。增加一组独立实验，把板刚性固定在一侧夹爪，固定躯干和头部，用多姿态头图与夹爪实测位姿求头部安装变换，同时估计板在夹爪上的偏移。无需假设板与夹爪原点重合。比较两个解在工作区不同位置的预测偏差。
4. **验收**　保留从未用于拟合或调参的板位和腕姿，覆盖工作距离、边缘和左右两侧。用独立测量的基准点检验基座系三维误差，报告样本数、中位数、最大值，样本充分再报告 P95。若只能通过三路互相比较，就把结果标为跨相机一致性。容差应来自实际任务。

## 离线复算与来源

```bash
cd /home/lixiang/PROJECT/r1pro_calib/research
python3 benchmark_r1.py
```

依赖 OpenCV、NumPy、SciPy 和 PyYAML。脚本核对样本 SHA-256，执行三路求解，覆盖本目录 comparison.csv，并自动核查三种已公布方法。它不访问 ROS 或网络。

`team_robo_r1/` 保留 Team-Robo/public-manip-R1 版本 `f4cb7d2f173be7fc62d6d3395c04b82433d00ee7` 的[三路 samples.yaml 和 validation.json](https://github.com/Team-Robo/public-manip-R1/tree/f4cb7d2f173be7fc62d6d3395c04b82433d00ee7/calibration/data)，以及[原 Apache-2.0 许可证](team_robo_r1/LICENSE)。本地对比脚本单独编写，仅载入数据文件。未执行第三方机器人控制节点。
