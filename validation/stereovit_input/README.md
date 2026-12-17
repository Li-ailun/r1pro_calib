# R1 Pro 头部双目接入 StereoViT

这里有 10 对已校正的 GP600 验证图，来自 `data/stereo/valid/`，每对左右原图消息时间戳相同。未运行模型。每个时间戳目录中都有 `left.png`、`right.png` 和 `corners.csv`。CSV 的视差来自已保存的棋盘对应角点，深度来自校正参数和角点视差，二者仅作几何参考。所有 880 个角点的纵向差绝对值平均为 0.0293 px。

## 第一次使用

StereoViT 负责从头部双目校正图估计逐像素视差。结合本机的焦距与基线即可恢复深度。模型可以直接用预训练权重。离线演示无需启动 ROS、连接机器人或移动手臂。建议用独立环境，在主机的新终端运行以下命令。

```bash
source /home/lixiang/miniconda3/etc/profile.d/conda.sh
conda create -n stereovit python=3.11 pip -y
conda activate stereovit
cd /home/lixiang/PROJECT
git clone https://github.com/cvg/stereovit.git
cd stereovit
python -m pip install -e .
python -c 'import torch; print("PyTorch", torch.__version__, "CUDA", torch.cuda.is_available(), "BF16", torch.cuda.is_available() and torch.cuda.is_bf16_supported())'
```

之后只需激活该环境并进入 `/home/lixiang/PROJECT/stereovit`。首次推理需联网从 Hugging Face 下载权重。官方推荐支持 BF16 的 CUDA 显卡。[推理实现](https://github.com/cvg/stereovit/blob/main/stereovit/inference.py) 在 CUDA 不可用时可选 CPU 浮点推理，适合试一对静态图，实时性能要另测。

## 在模型环境试一对

按 [StereoViT 官方仓库](https://github.com/cvg/stereovit#installation) 准备推理环境，在该仓库的 `demo.py` 所在目录执行。首对使用 `stereovit-m` 举例。若移到其他机器，修改 `ROOT`。

```bash
ROOT=/home/lixiang/PROJECT/r1pro_calib/validation/stereovit_input
PAIR="$ROOT/1797256336194415938"
python demo.py "$PAIR/left.png" "$PAIR/right.png" \
  --model stereovit-m --no_check \
  --fx 447.068618093 --baseline 0.119908217558 \
  --cx 479.19695 --cy 270.392385 \
  --out "$PAIR/stereovit-m"
```

[官方示例程序](https://github.com/cvg/stereovit/blob/main/demo.py) 支持上述参数。这里的左右顺序与极线已检查过，使用 `--no_check` 避免示例自动交换或再次校正。仅对这种已经验证的输入使用这个开关。数值视差是 `disp.npy`，单位是校正左图上的像素。`disp.png` 用于显示。

## 对比角点视差

运行完上一段后，在同一终端执行。脚本对 88 个校正左目角点做双线性插值，列出有效率、视差绝对差和换算的轴向深度绝对差。重复棋盘纹理可能使匹配困难，仍需用真实物体和独立测距验证。

```bash
python - "$PAIR" <<'PY'
from pathlib import Path
import sys
import numpy as np
folder = Path(sys.argv[1])
disp = np.load(folder / 'stereovit-m/disp.npy', allow_pickle=False)
if disp.shape != (540,960):
    raise ValueError(f'需要 960×540 视差图，收到 {disp.shape}')
u,v,_,_,ref,z = np.loadtxt(folder / 'corners.csv', delimiter=',', skiprows=1).T
x,y = u.astype(int),v.astype(int)
a,b = u-x,v-y
values = np.array([disp[y,x],disp[y,x+1],disp[y+1,x],disp[y+1,x+1]])
valid = (np.isfinite(values) & (values > 0)).all(axis=0)
print('有效角点', valid.sum(), '/', len(u))
if not valid.any():
    raise ValueError('没有有效视差')
weights = np.array([(1-a)*(1-b),a*(1-b),(1-a)*b,a*b])
d = (values[:,valid]*weights[:,valid]).sum(axis=0)
print('视差绝对差中位数和 P95 (px)', np.percentile(abs(d-ref[valid]),[50,95]))
print('深度绝对差中位数和 P95 (mm)', np.percentile(abs(53.60720112/d-z[valid])*1000,[50,95]))
PY
```

## 转到躯干和基座坐标

在线时从 1920×1080 的 `left_raw` 和 `right_raw` 两路原图直接用 [标定包](../../readme/calib_result/README.md) 的 `rectify_maps` 生成 `half` 校正图。在校正后的左图上检测目标，确保视差和目标像素来自同一帧和同一图像网格。下例在 `r1pro_calib` 目录运行，`u,v` 是整数像素。无效视差、遮挡和物体边缘要排除。

```python
import json
from pathlib import Path
import numpy as np
from readme.calib_result import r1pro_camera as rc

g = json.loads(Path('validation/stereovit_input/geometry.json').read_text())
Q, R1 = np.array(g['Q']), np.array(g['R1'])
head = json.loads((rc.ROOT / 'extrinsic_param/head.json').read_text())
T = np.array(head['T_torso_link4_head_left_optical'])

def to_torso(u, v, d):
    if not (0 <= u < 960 and 0 <= v < 540 and np.isfinite(d) and d > 0 and u-d >= 0):
        raise ValueError('像素或视差无效')
    h = Q @ [u, v, d, 1.]
    p_rect = h[:3] / h[3]
    p_left = R1.T @ p_rect
    return (T @ np.r_[p_left, 1.])[:3]  # torso_link4，米
```

若要输出到 `base_link`，使用曝光时刻的四轴躯干实测角 `torso_q`，将上例的 `T` 换成 `rc.Cameras("rigid").pose("head_left", torso_q).base_camera`。两版的头部参数相同。此处需要配套的 Pinocchio 环境。仅有历史双目验证对时无需也不应假设躯干反馈为零。本次共板验收中头腕存在约 5 cm 偏差，使用新的视差估计不会自动消除这项误差。
