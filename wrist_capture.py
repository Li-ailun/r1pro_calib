"""GP200 单腕内参采集的步骤、质量判断和预览。进度按有效的原图和同名记录统计。"""
import json

import cv2 as cv
import numpy as np

from capture import stamp, MS
from capture_stereo import MIN_SHARPNESS, _distance, is_duplicate, sharpness
import pose_guide
import target
from vision import read_sample
from workflow import sample_dir

WINDOW = "GP200 | Wrist RGB"
STAGES = (("left", "train"), ("left", "valid"), ("right", "train"), ("right", "valid"))
SIDES = {"left": "左腕", "right": "右腕"}
LABELS = {"train": "训练", "valid": "验证"}


def cells(uv):
    """与内参求解的 5×5 区域划分一致。每张只对触及的分区计一次。"""
    return np.histogram2d(uv[:, 1], uv[:, 0], bins=5, range=((0, 480), (0, 640)))[0] > 0


class Guide:
    def __init__(self, root, side, split, topic, board, automatic):
        self.side, self.split, self.board = side, split, board
        self.automatic = automatic
        self.index = STAGES.index((side, split))
        self.label = SIDES[side] + LABELS[split]
        self.required = target.min_corners(board)
        self.total = pose_guide.current(split, 0, wrist=True)["total"]
        self.count = 0
        self.covered = np.zeros((5, 5), bool)
        self.stamps = set()
        self.seen = []
        self.frame_id = None
        self.wait(f"等待{SIDES[side]} RGB 图像，请将 GP200 放入画面")
        for part in LABELS:
            folder = sample_dir(root, "intrinsics", side, part)
            for path in sorted(folder.glob("*.png")):
                if not path.with_suffix(".json").is_file():
                    print(f"缺少同名采集记录，未计入进度 {path}")
                    continue
                image, meta = read_sample(path, board)
                if (meta.get("topic") != topic or image.shape[:2] != (480, 640)
                        or meta.get("camera", side) != side or meta.get("stage", "intrinsics") != "intrinsics"
                        or meta.get("split", part) != part or meta.get("board") != board):
                    raise ValueError(f"{path} 与当前腕部相机、分组或标定板配置不符")
                uv = np.asarray(meta["uv"], np.float32) if "uv" in meta else target.detect(image, board)[1]
                if uv.shape != (self.required, 2) or not np.isfinite(uv).all():
                    raise ValueError(f"{path} 的角点记录不完整，请检查数据")
                self._record(uv, meta["stamp_ns"], meta["frame_id"], part)

    def _record(self, uv, ts, frame_id, part):
        if ts <= 0 or ts in self.stamps or self.frame_id not in (None, frame_id):
            raise ValueError(f"{self.label} 的图像来源不一致或时间戳重复")
        self.frame_id = frame_id
        self.stamps.add(ts)
        self.seen.append(uv)
        if part == self.split:
            self.covered |= cells(uv)
            self.count += 1

    @property
    def complete(self):
        return self.automatic and self.count >= self.total

    def prompt(self):
        if self.complete:
            return f"{self.label}完成，已有 {self.count} 张。"
        return f"{SIDES[self.side]}  " + pose_guide.format_prompt(self.split, self.count, wrist=True)

    def wait(self, reason):
        self.frame = self.previous = self.score = None
        self.reason = reason

    def _quality(self, frame):
        if self.frame_id not in (None, frame.msg.header.frame_id):
            return "相机 frame_id 变更，请检查图像来源"
        pts = frame.points
        if len(pts) != self.required:
            return f"检测到 {len(pts)}/{self.required} 个角点，请让棋盘完整入镜"
        self.score = sharpness(frame.image, pts)
        if not np.isfinite(self.score) or self.score < MIN_SHARPNESS:
            return "角点不够清晰，请停稳并检查对焦或反光"
        if stamp(frame.msg) in self.stamps or any(is_duplicate(pts, uv, self.board) for uv in self.seen):
            return "与已有训练或验证图像重复，请换个位置或角度"
        return ""

    def observe(self, frame, check_motion=True):
        self.frame, self.score = frame, None
        self.reason = self._quality(frame)
        prev = self.previous
        self.previous = None if self.reason else frame
        if not self.reason and check_motion:
            if prev is None or not 100*MS <= stamp(frame.msg) - stamp(prev.msg) <= 2000*MS:
                self.reason = "保持静止，等待连续两次检测到棋盘"
            elif _distance(frame.points, prev.points, self.board) > 2.5:
                self.reason = "棋盘还在移动，请停稳后再拍"

    def metadata(self, frame):
        if frame is not self.frame or self.reason:
            raise ValueError(self.reason or "请等待下一帧")
        return dict(pose_guide=pose_guide.current(self.split, self.count, wrist=True),
                    uv=frame.points.tolist(), sharpness=float(self.score))

    def committed(self):
        self._record(self.frame.points, stamp(self.frame.msg), self.frame.msg.header.frame_id, self.split)
        self.previous = None
        self.reason = f"已保存第 {self.count} 张，请调整至下一姿态"

    def preview(self):
        frame = self.frame
        if frame is None:
            rgb = np.full((480, 640, 3), (39, 31, 25), np.uint8)
            cv.putText(rgb, f"{self.side.upper()}   WAIT", (189, 244), cv.FONT_HERSHEY_SIMPLEX,
                       1.1, (212, 222, 230), 2, cv.LINE_AA)
        else:
            rgb = frame.image.copy()
            for point in np.rint(frame.points).astype(int):
                cv.circle(rgb, tuple(point), 3, (15, 17, 19), 1, cv.LINE_AA)
                cv.circle(rgb, tuple(point), 2, (70, 189, 255) if self.reason else (125, 255, 80), -1, cv.LINE_AA)
        points = frame.points if frame is not None else np.empty((0, 2), np.float32)
        area = cv.contourArea(cv.convexHull(points))/(640*480) if len(points) >= 3 else 0.
        score = "—" if self.score is None else f"{self.score:.0f}"
        try:
            stats = self._stats(points, area, score)
        except (ImportError, OSError):
            stats = np.full((480, 512, 3), (48, 34, 20), np.uint8)
            lines = [f"{self.side.upper()}   GP200    640x480", f"Corners   {len(points)} / {self.required}",
                     f"Sharpness   {score if self.score is not None else '--'}", f"Grid area   {area:.1%}",
                     f"Covered cells   {self.covered.sum()} / 25"]
            for index, line in enumerate(lines):
                cv.putText(stats, line, (24, 58+index*72), cv.FONT_HERSHEY_SIMPLEX,
                           .85, (215, 224, 230), 2, cv.LINE_AA)
        bottom = pose_guide.panel(self.split, self.count, self.reason, width=1152, wrist=True)
        return np.vstack([np.hstack([rgb, stats]), bottom])

    def _stats(self, points, area, score):
        from PIL import Image, ImageDraw
        panel = Image.new("RGB", (512, 480), "#162436")
        draw = ImageDraw.Draw(panel)
        white, muted = "#F5F9FF", "#ADBED2"
        accent = "#86CBFF" if self.split == "train" else "#A9DFA6"
        def text(x, y, value, size=17, color=white, anchor="lm"):
            draw.text((x, y), value, font=pose_guide._font(pose_guide.FONT_PATH, size), fill=color, anchor=anchor)

        text(24, 34, f"{SIDES[self.side]}  {self.side.upper()}", 26)
        stage = f"    {self.index + 1} / {len(STAGES)}" if self.automatic else ""
        text(485, 34, "RGB 内参采集" + stage, 19, accent, "rm")
        text(24, 74, "GP200     15 mm / 格     640 × 480", 17, muted)
        for i, (side, split) in enumerate(STAGES):
            x = 24 + i*117
            active = i == self.index
            draw.rounded_rectangle((x, 103, x+110, 139), radius=6, fill=accent if active else "#213449")
            text(x+55, 120, SIDES[side] + LABELS[split], 17, "#102031" if active else muted, "mm")
        for x, label, value in ((24, "内角点", f"{len(points)} / {self.required}"),
                                (194, "清晰度", score), (352, "角点占比", f"{area:.1%}")):
            text(x, 172, label, 16, muted)
            text(x, 205, value, 25)
        draw.line((24, 238, 487, 238), fill="#3B4E60")
        text(24, 266, LABELS[self.split] + "集角点覆盖", 19)
        text(486, 266, f"已覆盖 {self.covered.sum()} / 25 区", 17, accent, "rm")
        active_cells = cells(points)
        for row, col in np.ndindex(5, 5):
            x, y = 24 + col*46, 295 + row*34
            draw.rounded_rectangle((x, y, x+41, y+29), radius=4,
                                   fill="#4095BE" if self.covered[row, col] else "#2B4057",
                                   outline="#FFD27F" if active_cells[row, col] else None, width=3)
        for i, (label, fill) in enumerate((("本张角点", None), ("已保存", "#4095BE"), ("未覆盖", "#2B4057"))):
            y = 312 + i*34
            draw.rounded_rectangle((287, y-8, 309, y+8), radius=3, fill=fill,
                                   outline=None if fill else "#FFD27F", width=2)
            text(324, y-1, label, 16, muted)
        text(287, 440, f"四角覆盖   {self.covered[::4, ::4].sum()} / 4", 19, accent)
        return cv.cvtColor(np.asarray(panel), cv.COLOR_RGB2BGR)
