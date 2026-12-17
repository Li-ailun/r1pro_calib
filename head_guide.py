"""固定 GP600，依靠躯干两轴运动采集头部手眼样本。仅提供提示，不发送控制指令。"""
import numpy as np

from capture import MS, matched_pose
from handeye_guide import HandEyeGuide
import target
from workflow import GP600

WINDOW = "GP600 | Head hand-eye"
TRAIN = (
    ("基准与俯仰", "偏航尽量回到首张。角度为相对首张的建议值，整板入镜优先。", (
        "保持当前躯干姿态，正对左目固定 GP600",
        "轻微抬头，俯仰约 −4°",
        "再抬头一些，俯仰约 −8°",
        "回到基准后轻微低头，俯仰约 +4°",
        "再低头一些，俯仰约 +8°")),
    ("左右偏航", "俯仰回到首张附近。左右方向以机器人自身为准，不移动底盘。", (
        "躯干向左转约 5°", "躯干向左转约 10°", "躯干向左转约 15°",
        "回到基准后向右转约 6°", "向右转约 12°")),
    ("组合转动", "同时改变俯仰和偏航。保持整板清晰，不必精确凑角度。", (
        "左转约 8°，同时抬头约 5°", "左转约 12°，同时低头约 6°",
        "右转约 8°，同时抬头约 5°", "右转约 12°，同时低头约 6°",
        "左转约 5°，同时低头约 8°", "右转约 5°，同时低头约 8°")),
    ("高度与朝向", "以首张为基准，小幅改变躯干高度。若不能升降，可换新的组合角度。", (
        "稍升高，向左转并轻微低头", "稍升高，向右转并轻微低头",
        "稍降低，向左转并轻微抬头", "稍降低，向右转并轻微抬头")),
)
VALID = (
    ("新组合", "棋盘和底盘保持原位。选训练中没拍过的角度，验证图不参与求解。", (
        "左转约 6°，同时低头约 3°", "右转约 6°，同时低头约 3°",
        "左转约 11°，同时抬头约 3°", "右转约 11°，同时抬头约 3°")),
    ("工作姿态", "保持板和底盘不动。拍完后保留现场，先核验精度。", (
        "在常用工作高度，选择一个新的俯仰和偏航组合",)),
)
GROUPS = {"train": TRAIN, "valid": VALID}
LIMIT = {s: sum(len(items) for _, _, items in groups) for s, groups in GROUPS.items()}


def current(split, saved):
    groups = GROUPS[split]
    offset = saved
    for i, (title, note, items) in enumerate(groups, 1):
        if offset < len(items):
            if split == "train" and saved == 0:
                note = "在一角白边做标记。此后只调整躯干，每次停稳 1–2 秒，始终点同一个实体内角点。"
            return dict(split=split, number=saved+1, total=LIMIT[split], group=i, groups=len(groups),
                        title=title, index=offset+1, count=len(items), instruction=items[offset], note=note)
        offset -= len(items)
    return dict(split=split, number=saved+1, total=LIMIT[split], group=len(groups), groups=len(groups),
                title="补拍", index=offset+1, count=offset+1, instruction="双轴覆盖不足，请补拍变化较少的方向",
                note="检查俯仰和偏航是否都有明显变化。第二方向达到 4° 后自动进入验证。")


class Guide(HandEyeGuide):
    label, motion, board_name = "头部左目", "躯干", "GP600"
    empty_stats = dict(dt_ms=None, pitch_deg=None, yaw_deg=None, height_mm=None)

    def __init__(self, root, topic, board, allow_order):
        if board != target.load_board(GP600):
            raise ValueError("头部外参引导使用 GP600，11 × 8 内角点，单格 45 mm")
        super().__init__(root, "head", topic, board, allow_order, LIMIT)

    def step(self):
        step = current(self.split, self.count)
        if self.split == "train" and self.count >= LIMIT["train"]:
            a = np.array(self.angles)
            weaker = "抬头或低头" if np.ptp(a[:,0]+a[:,1]-a[:,2]) < np.ptp(a[:,3]) else "左转或右转"
            step["instruction"] = f"双轴覆盖不足，建议补拍更明显的{weaker}姿态"
        return step

    def _match(self, history, ts):
        self.torso = matched_pose(history, ts, "torso", self.allow_order)
        q = np.asarray(self.torso["q"])
        self.stats["dt_ms"] = abs(self.torso["joint_stamp_ns"]-ts)/MS
        if self.angles:
            # R1 Pro 2025 的四个关节轴依次为 +Y、+Y、-Y 和 +Z。
            d = np.rad2deg(q-self.angles[0])
            dz = self.robot.fk("torso", q)[2,3] - self.train_fk[0][2,3]
            self.stats.update(pitch_deg=d[0]+d[1]-d[2], yaw_deg=d[3], height_mm=1000*dz)
        return q

    def preview(self):
        import head_preview
        image = self.frame.preview(self.board, True) if self.frame else None
        return head_preview.render(image, self.step(), self.stats, self.reason)
