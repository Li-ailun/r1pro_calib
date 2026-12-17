"""GP200 静置，按同侧七轴实测角计算夹爪相对于 torso_link4 的运动。"""
import numpy as np

from capture import IMAGES, MS, matched_pose
import handeye
from handeye_guide import HandEyeGuide
import target
from workflow import GP200
from wrist_handeye_preview import WINDOW, LIMIT, current, render


class Guide(HandEyeGuide):
    board_name = "GP200"
    empty_stats = dict(arm_dt_ms=None, torso_dt_ms=None, torso_drift_rad=None,
                       rotation_deg=None, displacement_mm=None, projected_deg=None)

    def __init__(self, root, side, topic, board, allow_order):
        if side not in handeye.WRISTS or topic != IMAGES[side]:
            raise ValueError("请选择左腕或右腕及对应的 RGB 话题")
        if board != target.load_board(GP200):
            raise ValueError("腕部外参引导使用 GP200，11 × 8 内角点，单格 15 mm")
        self.label, self.motion = ("左腕", "左臂") if side == "left" else ("右腕", "右臂")
        super().__init__(root, side, topic, board, allow_order, LIMIT)

    def step(self):
        return current(self.side, self.split, self.count)

    def _check_torso(self, torso):
        # 与离线求解完全相同，检查同侧全部训练和验证样本的极差。
        drift = self.stats["torso_drift_rad"] = float(np.ptp([*self.torsos, torso], axis=0).max())
        if drift > .003:
            raise ValueError("本侧躯干变化超过 0.003 rad。检查是否移位，换板位或躯干姿态后须另开 --root")

    def _match(self, histories, ts):
        try:
            self.arm = matched_pose(histories[self.side], ts, self.side, self.allow_order)
        except ValueError as error:
            raise ValueError(f"{self.motion}反馈  {error}") from error
        self.stats["arm_dt_ms"] = abs(self.arm["joint_stamp_ns"]-ts)/MS
        try:
            self.torso = matched_pose(histories["torso"], ts, "torso", self.allow_order)
        except ValueError as error:
            raise ValueError(f"躯干反馈  {error}") from error
        self.stats["torso_dt_ms"] = abs(self.torso["joint_stamp_ns"]-ts)/MS
        self._check_torso(np.asarray(self.torso["q"]))
        q = np.asarray(self.arm["q"])
        self.pose = pose = self.robot.fk(self.side + "_arm", q)
        if self.train_fk:
            change = handeye.error(self.train_fk[0], pose)
            self.stats.update(rotation_deg=change["deg"], displacement_mm=change["mm"])
        if self.split == "train":
            self.stats["projected_deg"] = handeye.rotation_spread_deg(np.stack([*self.train_fk, pose]))
        return q

    def _duplicate(self, points):
        return any(handeye.wrist_view_duplicate(points, uv, self.board, self.pose, old_pose)
                   for uv, old_pose in zip(self.seen, self.poses))

    def preview(self):
        image = self.frame.preview(self.board, True) if self.frame else None
        return render(image, self.step(), self.stats, self.reason)
