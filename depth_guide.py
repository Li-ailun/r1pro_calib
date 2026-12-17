"""GP200 双腕深度验证的摆板顺序、实时质量检查及断点进度。"""
import cv2 as cv
import numpy as np

from capture import MS
from capture_stereo import MIN_SHARPNESS, _distance, is_duplicate, sharpness
import target
from vision import View


NAMES = {"left": "左腕", "right": "右腕"}
GROUPS = (
    ("正对镜头", "露出四条外边，背景至少远 10 cm。若板内发黑，稍微后退。", (
        "居中正对腕部镜头，距离约 35 cm",
        "保持居中正对，后移至约 45 cm",
        "保持居中正对，再后移至约 55 cm",
    )),
    ("四边覆盖", "保持约 45 cm。板外留出一圈背景，避开夹爪，手指不要遮挡板边。",
     tuple(f"正对镜头，将整板移到画面{edge}侧" for edge in "左右上下")),
    ("倾斜与抓取区", "每个方向约 15°–25°。避免反光，板后至少留 10 cm，停稳 1–2 秒。", (
        "回到中央，让标定板左边靠近镜头",
        "回到中央，让标定板上边靠近镜头",
        "在常用抓取距离，让右下角靠近镜头",
    )),
)
TOTAL = sum(len(items) for _, _, items in GROUPS)
RECHECK = (
    ("正对镜头", "可从下方托板，手臂留在下边。上方和侧边留出约 20 cm 背景间距。", (
        "居中正对，约 45 cm，尽量露出上方两个角",
        "后移到约 55 cm，保持棋盘居中",
        "靠近到约 40 cm，向画面左侧稍移",
    )),
    ("换握板位置", "手臂可挡一条外边。尽量让两条相邻边变绿，保留 88 个内角点。", (
        "约 45 cm，稍向右移，在画面内顺时针转约 25°",
        "约 50 cm，换手托住另一侧，逆时针转约 25°",
    )),
)
RECHECK_TOTAL = sum(len(items) for _, _, items in RECHECK)


def step(saved, recheck=False):
    groups, total = (RECHECK, RECHECK_TOTAL) if recheck else (GROUPS, TOTAL)
    offset = saved
    for group, (title, note, items) in enumerate(groups, 1):
        if 0 <= offset < len(items):
            return dict(number=saved+1, total=total, group=group, groups=len(groups), title=title,
                        index=offset+1, count=len(items), instruction=items[offset], note=note)
        offset -= len(items)
    raise ValueError("当前腕部的引导采集已完成")


def roi(uv, shape):
    """四周内缩两像素，预览和离线验证统计同一区域。"""
    mask = np.zeros(shape, np.uint8)
    cv.fillConvexPoly(mask, cv.convexHull(np.rint(uv).astype(np.int32)), 1)
    return np.nonzero(cv.erode(mask, np.ones((5, 5), np.uint8)))


def analyze(pair, board, evaluator=None):
    image, raw, meta = pair
    xyz, points = target.detect(image, board)
    z = raw.astype(float)*meta["depth_scale_m"]
    fields = dict(image=image, z=z, points=points,
                  delta_ms=abs(meta["stamp_ns"]-meta["depth_stamp_ns"])/MS)
    if len(points) != target.min_corners(board):
        return fields
    # 用平面单应进行粗略的取景提示。离线测量使用 RGB 内参与带畸变的投影。
    H, _ = cv.findHomography(xyz[:, :2], points)
    if H is not None:
        corners = xyz[:, :2].mean(axis=0) + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*.100
        fields["outline"] = cv.perspectiveTransform(corners[None], H)[0]
    depths = z[roi(points, z.shape)]
    good = depths[np.isfinite(depths) & (depths > 0)]
    fields.update(score=sharpness(image, points), valid_fraction=len(good)/max(1, len(depths)),
                  median_mm=float(np.median(good)*1000) if len(good) >= 64 else None)
    if evaluator:
        edge = evaluator(View("预览", xyz, points, meta), z)["alignment"]
        edge.setdefault("used_edges", [])
        fields["edge"] = edge
    return fields


class Guide:
    def __init__(self, side, board, counts, sources, evaluator=None):
        self.side, self.board, self.counts, self.sources = side, board, counts, sources
        self.evaluator = evaluator
        self.camera_info = {}
        self.total = RECHECK_TOTAL if evaluator else TOTAL
        self.seen = []
        self.wait(f"等待{NAMES[side]} RGB 和对齐深度，请把 GP200 放到镜头前")

    @property
    def complete(self):
        return self.counts[self.side] >= self.total

    @property
    def current(self):
        return step(self.counts[self.side], self.evaluator is not None)

    def prompt(self):
        name = NAMES[self.side]
        if self.complete:
            return f"{name}采集完成，已保存 {self.counts[self.side]} 对。"
        s = self.current
        return (f"{name}  第 {s['number']:02d}/{self.total} 对    第 {s['group']}/{s['groups']} 组"
                f"  {s['title']}  组内 {s['index']}/{s['count']}\n{s['instruction']}\n{s['note']}")

    def wait(self, reason, fields=None):
        self.fields, self.reason = fields or {}, reason
        self.previous = self.pair = None

    def _quality(self, meta):
        try:
            self.sources.check(meta)
        except ValueError as exc:
            return str(exc)
        points = self.fields["points"]
        if len(points) != target.min_corners(self.board):
            return "请让 GP200 全部入镜，确认能看到 88 个内角点"
        outline = self.fields.get("outline")
        if outline is None or not np.isfinite(outline).all():
            return "外框投影异常，请换一个姿态"
        if not self.evaluator and (np.any(outline < 12) or np.any(outline > [627, 467])):
            return "请让整块板的外框入镜，四周留出一圈背景"
        score = self.fields["score"]
        if not np.isfinite(score) or score < MIN_SHARPNESS:
            return "角点模糊，请停稳并检查反光或对焦"
        if self.fields["median_mm"] is None or self.fields["valid_fraction"] < .1:
            return "板内有效深度过少，稍微后退或改变倾角"
        for old in self.seen:
            if is_duplicate(points, old, self.board):
                # 居中倾斜 15° 的整体位移可能不足半格。去掉平移后再看网格形状。
                change = _distance(points - points.mean(axis=0), old - old.mean(axis=0), self.board)
                if change < .85:
                    return "与已保存姿态重复，请改变位置、距离或角度"
        return ""

    def observe(self, pair, fields=None):
        self.fields = fields if fields is not None else analyze(pair, self.board, self.evaluator)
        self.pair = pair
        meta = pair[2]
        self.reason = self._quality(meta)
        if self.reason:
            self.previous = None
            return
        points = self.fields["points"]
        ts = meta["stamp_ns"]
        prev = self.previous
        if prev is None or ts - prev[0] > 1500*MS:
            self.previous = ts, points
            self.reason = "请保持静止，等待连续两次检测"
        elif ts - prev[0] < 100*MS:
            self.reason = "请保持静止，等待下一帧"
        else:
            self.previous = ts, points
            if _distance(points, prev[1], self.board) > 2.5:
                self.reason = "棋盘仍在移动，请停稳 1–2 秒"

    def metadata(self, meta):
        if self.reason or self.pair is None or self.pair[2] is not meta:
            raise ValueError(self.reason or "请等待新的同步预览")
        details = dict(camera=self.side, stage="depth", pose_guide=self.current,
                       uv=self.fields["points"].tolist(), sharpness=self.fields["score"],
                       valid_fraction=self.fields["valid_fraction"], median_mm=self.fields["median_mm"])
        if self.evaluator:
            details["edge_preview"] = self.fields["edge"]
        return details

    def record(self, meta, points):
        self.sources.record(meta)
        self.seen.append(points)
        self.counts[self.side] += 1
        self.wait(f"已保存第 {self.counts[self.side]} 对，请调整姿态")

    def preview(self):
        import depth_preview
        return depth_preview.render(self.side, self.counts, self.current, self.reason, **self.fields)
