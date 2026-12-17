"""头部与眼在手上的引导共用保存、续拍、角点和双轴覆盖判定。"""
import numpy as np

from capture import ARMS, MS, RGB_SIZES, TORSO, stamp
from capture_stereo import MIN_SHARPNESS, _distance, is_duplicate, sharpness
import handeye
import target
from vision import read_sample
from workflow import sample_dir


class HandEyeGuide:
    def __init__(self, root, camera, topic, board, allow_order, limits):
        self.side, self.limits = camera, limits
        self.board, self.allow_order = board, allow_order
        self.robot = handeye.Robot(handeye.DEFAULT_URDF)
        self.frame_id = self.axes = None
        self.stamps, self.seen, self.angles, self.train_fk = set(), [], [], []
        self.torsos, self.poses = [], []
        self.stats = dict(train=0, valid=0, spread_deg=0.)
        self.wait(f"等待{self.label}图像和关节反馈")
        for part in ("train", "valid"):
            folder = sample_dir(root, "handeye", camera, part)
            files = sorted(folder.glob("*.png"), key=lambda p: (len(p.stem), p.stem))
            if {f.stem for f in files} != {f.stem for f in folder.glob("*.json")}:
                raise ValueError(f"{folder} 存在未配对的图像或记录，请检查后再续拍")
            for path in files:
                image, meta = read_sample(path, board)
                if (meta.get("topic") != topic or meta.get("stage") != "handeye" or meta.get("camera") != camera
                        or meta.get("split") != part or meta.get("board") != board
                        or image.shape[1::-1] != RGB_SIZES[camera] or "frame_id" not in meta
                        or str(meta.get("stamp_ns")) != path.stem):
                    raise ValueError(f"{path} 与{self.label}手眼采集的相机、分组或棋盘配置不符")
                if meta.get("origin_uv") is None:
                    raise ValueError(f"{path} 缺少原点，请先运行 python3 label.py {camera} --stage handeye --split {part} --root {root}")
                self._record(meta)
        if self.stats["valid"] and self.split == "train":
            raise ValueError("已有验证图但训练数量或双轴覆盖不足，请核对数据或使用原分组命令补拍训练图")

    @property
    def split(self):
        enough = (self.stats["train"] >= self.limits["train"]
                  and self.stats["spread_deg"] >= handeye.MIN_SPREAD_DEG)
        return "valid" if enough else "train"

    @property
    def count(self):
        return self.stats[self.split]

    @property
    def complete(self):
        return self.stats["valid"] >= self.limits["valid"]

    def prompt(self):
        if self.complete:
            return (f"{self.label}训练和验证采集完成。请保留板位直到核验。"
                    f"单侧求解命令 python3 solve.py handeye {self.side}")
        s = self.step()
        part = "训练" if self.split == "train" else "独立验证"
        return (f"{self.label}{part}  第 {s['number']:02d}/{s['total']} 张   第 {s['group']}/{s['groups']} 组  "
                f"{s['title']}   组内 {s['index']}/{s['count']}\n{s['instruction']}\n{s['note']}")

    def _check_origin(self, uv, origin):
        if origin is None:
            raise ValueError("请用鼠标点击标记旁的黄色内角点保存")
        grid = target.orient_corners(uv, self.board, origin)
        n = self.board["inner_cols"]
        axes = grid[[n-1, -n]] - grid[0]
        # 本轮引导的小幅视角变化下，棋盘横纵向都不应相对首张翻转。
        if self.axes is not None and np.any((axes*self.axes).sum(axis=1) <= 0):
            raise ValueError("原点方向与首张不一致，请点击同一标记侧的黄色内角点")
        return axes

    @staticmethod
    def _joints(record, ts, topic, n):
        q = np.asarray(record.get("q"), float)
        joint_ts = record.get("joint_stamp_ns")
        if (q.shape != (n,) or not np.isfinite(q).all() or record.get("joint_topic") != topic
                or type(joint_ts) is not int or joint_ts <= 0 or abs(ts-joint_ts) > 20*MS):
            raise ValueError(f"{ts} 的 {topic} 实测角度或同步记录无效")
        return q

    def _record(self, meta):
        ts, part = meta["stamp_ns"], meta["split"]
        if type(ts) is not int or ts <= 0 or ts in self.stamps or self.frame_id not in (None, meta["frame_id"]):
            raise ValueError(f"{ts} 来源不一致或重复时间戳")
        torso = self._joints(meta.get("torso") or {}, ts, TORSO, 4)
        q = torso
        if self.side in ARMS:
            q = self._joints(meta, ts, ARMS[self.side], 7)
            self._check_torso(torso)
        uv = np.asarray(meta.get("uv"), np.float32)
        if uv.shape != (88,2) or not np.isfinite(uv).all():
            raise ValueError(f"{ts} 角点记录无效")
        axes = self._check_origin(uv, meta.get("origin_uv"))
        if self.axes is None:
            self.axes = axes
        self.frame_id = meta["frame_id"]
        self.stamps.add(ts)
        self.seen.append(uv)
        self.angles.append(q)
        self.torsos.append(torso)
        group = self.side + "_arm" if self.side in ARMS else "torso"
        self.poses.append(self.robot.fk(group, q))
        self.stats[part] += 1
        if part == "train":
            self.train_fk.append(self.poses[-1])
            self.stats["spread_deg"] = handeye.rotation_spread_deg(np.stack(self.train_fk))

    def _duplicate(self, points):
        return any(is_duplicate(points, uv, self.board) for uv in self.seen)

    def wait(self, reason):
        self.frame = self.previous = self.torso = self.arm = None
        self.stats.update(corners=0, sharpness=None, **self.empty_stats)
        self.reason = reason

    def observe(self, frame, history):
        prev = self.previous
        self.wait("")
        self.frame = frame
        self.stats["corners"] = len(frame.points)
        ts = stamp(frame.msg)
        try:
            q = self._match(history, ts)
        except ValueError as e:
            self.reason = str(e)
            return
        if self.frame_id not in (None, frame.msg.header.frame_id):
            self.reason = f"图像来源发生变化，请核对{self.label}话题"
        elif len(frame.points) != 88 or not np.isfinite(frame.points).all():
            self.reason = f"请让 {self.board_name} 完整入镜，避开遮挡和反光"
        else:
            score = self.stats["sharpness"] = float(sharpness(frame.image, frame.points))
            if not np.isfinite(score) or score < MIN_SHARPNESS:
                self.reason = "角点清晰度不足，请停稳并检查反光"
            elif ts in self.stamps or any(np.max(np.abs(q-prev_q)) <= .003 for prev_q in self.angles):
                self.reason = f"{self.motion}姿态重复。固定底盘和板，调整{self.motion}后再拍"
            elif self._duplicate(frame.points):
                self.reason = f"与已有视角近重复，请改变{self.motion}姿态"
            else:
                self.previous = frame
                if prev is None or not 100*MS <= ts-stamp(prev.msg) <= 2000*MS:
                    self.reason = "请保持静止，等待连续两次检测"
                elif _distance(frame.points, prev.points, self.board) > 2.5:
                    self.reason = f"棋盘图像仍有移动，请等{self.motion}停稳并检查板的固定"

    def metadata(self, frame, origin):
        if self.reason or self.frame is not frame or self.complete:
            raise ValueError(self.reason or "请等待新的稳定画面")
        self._check_origin(frame.points, origin)
        self.pending = dict(pose_guide=self.step(), uv=frame.points.tolist(), sharpness=self.stats["sharpness"],
                            origin_uv=origin, torso=self.torso, frame_id=frame.msg.header.frame_id,
                            stamp_ns=stamp(frame.msg), split=self.split)
        if self.arm is not None:
            self.pending.update(self.arm)
        return self.pending

    def committed(self):
        self._record(self.pending)
        self.wait(f"已保存第 {self.pending['pose_guide']['number']} 张，请调整到下一姿态")
