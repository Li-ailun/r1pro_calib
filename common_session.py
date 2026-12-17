"""GP200 共板验收。只读标定快照，逐板位保存四路独立观测。"""
import hashlib

import numpy as np

import capture
from capture_stereo import _distance, is_duplicate, sharpness, MIN_SHARPNESS
import common_preview as panel
from handeye_guide import HandEyeGuide
from readme.calib_result import r1pro_camera as rc
import target
from vision import read_sample
from workflow import GP200, sample_dir

BOARD = target.load_board(GP200)
SITES, COUNTS = panel.SITES, panel.LIMIT
NAMES = dict(head="head_left", head_right="head_right", left="wrist_left", right="wrist_right")
VERSIONS = ("rigid", "joint")
SCHEMA = "r1pro.common.v1"
HEAD_STEPS = ("保持相机静止，拍下完整的 GP200", "保持原位，再拍一张独立图像", "继续保持原位，拍第 3 张检查重复性")
WRIST_STEPS = ("正对 GP200，让棋盘居中", "从左侧斜看板心，约 15°", "从右侧斜看板心，约 15°",
               "从上方斜看板心，改变俯仰角", "用常见抓取距离和腕姿观察整板")


def intrinsic(camera):
    return rc.intrinsics(NAMES[camera])


def fingerprint():
    """文档、历史验证报告不参与运行。核对实际参与比较的标定文件。"""
    manifest = {}
    for line in (rc.ROOT / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        manifest[path.removeprefix("./")] = digest
    files = ["r1pro_camera.py", "support/r1pro.urdf", "extrinsic_param/head.json",
             "extrinsic_param/stereo.json"]
    files.extend(f"intrinsic_param/{name}.json" for name in NAMES.values())
    files.extend(f"extrinsic_param/{v}/wrist_{side}.json" for v in VERSIONS for side in capture.ARMS)
    check = hashlib.sha256()
    for path in sorted(files):
        digest = hashlib.sha256((rc.ROOT / path).read_bytes()).hexdigest()
        if digest != manifest.get(path):
            raise ValueError(f"标定包校验失败，请核对 {path} 和 SHA256SUMS")
        check.update(f"{path} {digest}\n".encode())
    return check.hexdigest()


def axes(uv, origin):
    grid = target.orient_corners(uv, BOARD, origin)
    n = BOARD["inner_cols"]
    return grid[[n-1, -n]] - grid[0]


def check_origin(records, camera, uv, origin):
    a = axes(uv, origin)
    for group, saved in records.items():
        if not saved:
            continue
        first = saved[0]
        b = axes(np.asarray(first["uv"]), first["origin_uv"])
        # 同一面棋盘跨相机允许滚转，角点坐标系的手性应保持一致。
        if np.linalg.det(a) * np.linalg.det(b) <= 0 or (
                camera == group and np.any((a*b).sum(axis=1) <= 0)):
            raise ValueError("原点方向不一致，请点白边标记旁的同一物理角点")


def check_torso(records, q):
    previous = [m["torso"]["q"] for group in records.values() for m in group]
    if previous and np.ptp([*previous, q], axis=0).max() > .003:
        raise ValueError("本板位躯干变化超过 0.003 rad，请核对固定状态，移位后须另开一轮")


def check_view(camera, saved, ts, uv, q):
    if not saved:
        return
    if ts <= saved[-1]["stamp_ns"]:
        raise ValueError("时间戳重复或倒退，请检查相机时钟")
    if camera in capture.ARMS:
        if any(np.max(np.abs(q-m["q"])) <= .003 or is_duplicate(uv, np.asarray(m["uv"]), BOARD)
               for m in saved):
            raise ValueError("腕姿或视角重复，请只调整当前手臂，再等画面稳定")
    elif _distance(uv, np.asarray(saved[0]["uv"]), BOARD) > 2.5:
        raise ValueError("与本目首张相比棋盘发生移动，请检查底盘、躯干和板位")
    elif ts - saved[-1]["stamp_ns"] < 500*capture.MS:
        raise ValueError("请保持静止，等待下一张独立图像")


class Session:
    def __init__(self, root):
        self.root = root
        self.digest = fingerprint()
        self.records = {site: {cam: [] for cam in COUNTS} for site in SITES}
        self.stamps = {cam: set() for cam in COUNTS}
        gap = False
        for site, groups in self.records.items():
            for camera, saved in groups.items():
                folder = sample_dir(root/site, "verify", camera)
                paths = sorted(folder.glob("*.png"), key=lambda p: (len(p.stem), p.stem))
                if {p.stem for p in paths} != {p.stem for p in folder.glob("*.json")}:
                    raise ValueError(f"{folder} 存在未配对的图像或记录，请核对文件")
                if (paths and gap) or len(paths) > COUNTS[camera]:
                    raise ValueError(f"{folder} 次序或数量不符，请核对是否混入其他轮数据")
                for path in paths:
                    image, meta = read_sample(path, BOARD)
                    try:
                        if str(meta.get("stamp_ns")) != path.stem:
                            raise ValueError("图像文件名与曝光时间不符")
                        if meta.get("image_sha256") != hashlib.sha256(image.tobytes()).hexdigest():
                            raise ValueError("图像内容与保存时不符，请检查是否放错文件")
                        self.validate(site, camera, meta)
                    except (KeyError, TypeError, ValueError) as error:
                        raise ValueError(f"{path} 记录异常，{error}") from error
                    self.append(site, camera, meta)
                if len(saved) < COUNTS[camera]:
                    gap = True

    def remaining(self):
        for site, groups in self.records.items():
            for cam, saved in groups.items():
                if len(saved) < COUNTS[cam]:
                    yield site, cam

    def check_pose(self, site, camera, ts, uv, q):
        saved = self.records[site][camera]
        if camera == "head" and not saved:
            for other, group in self.records.items():
                if group["head"] and is_duplicate(uv, np.asarray(group["head"][0]["uv"]), BOARD):
                    raise ValueError(f"与{SITES[other]}板位过近，请将 GP200 移至新的{SITES[site]}板位并固定")
        check_view(camera, saved, ts, uv, q)

    def validate(self, site, cam, m):
        groups = self.records[site]
        intr = intrinsic(cam)
        src = intr["source"]
        expected = dict(schema=SCHEMA, camera=cam, site=site, stage="verify", split="common",
                        index=len(groups[cam])+1, pack_sha256=self.digest, board=BOARD,
                        width=src["size"][0], height=src["size"][1], frame_id=src["frame_id"],
                        topic=src["topic"], corners=88)
        for key, value in expected.items():
            if m.get(key) != value:
                raise ValueError(f"{key} 与本轮配置不符，请核对数据或更换 --root")
        ts = m["stamp_ns"]
        if (type(ts) is not int or ts <= 0 or ts in self.stamps[cam] or
                ts in intr["sample_stamps_ns"] or ts in intr["validation_stamps_ns"]):
            raise ValueError("曝光时间戳无效或混入旧样本")
        torso = HandEyeGuide._joints(m["torso"], ts, capture.TORSO, 4)
        check_torso(groups, torso)
        q = None
        if cam in capture.ARMS:
            q = HandEyeGuide._joints(m, ts, capture.ARMS[cam], 7)
        elif m.get("q") is not None:
            raise ValueError("头部记录混入手臂反馈")
        uv = np.asarray(m["uv"], float)
        if (uv.shape != (88, 2) or not np.isfinite(uv).all()
                or not np.isfinite(m["sharpness"]) or m["sharpness"] < MIN_SHARPNESS):
            raise ValueError("角点或清晰度记录无效")
        self.check_pose(site, cam, ts, uv, q)
        check_origin(groups, cam, uv, m["origin_uv"])

    def append(self, site, camera, meta):
        self.records[site][camera].append(meta)
        self.stamps[camera].add(meta["stamp_ns"])


class Guide:
    split = "common"
    window = panel.WINDOW

    @staticmethod
    def point(frame, x, y):
        return panel.origin_point(frame, BOARD, x, y)

    def __init__(self, session, site, camera, allow_order, confirm):
        self.session, self.site, self.camera = session, site, camera
        self.groups = session.records[site]
        self.saved = self.groups[camera]
        self.source = intrinsic(camera)["source"]
        self.allow_order = allow_order
        self.confirm = confirm
        self.wait("等待相机图像和实测关节反馈")

    @property
    def count(self):
        return len(self.saved)

    @property
    def complete(self):
        return self.count >= COUNTS[self.camera]

    def instructions(self):
        if self.confirm:
            if any(self.groups.values()):
                return ("续拍前确认本板位没有移动", "核对底盘、躯干、板位和标记。若已移动，请按 Q 退出并另开一轮。")
            return (f"把 GP200 固定在工作区{SITES[self.site]}，按 Enter 确认",
                    "四路都要能看到完整棋盘。在一角白边做标记，本板位采满 16 张后才能移板。")
        if self.camera in capture.ARMS:
            arm = "左臂" if self.camera == "left" else "右臂"
            return (WRIST_STEPS[self.count],
                    f"固定底盘、躯干和 GP200，只调整{arm}。停稳 1–2 秒，点同一标记旁的黄圈。")
        return (HEAD_STEPS[self.count], "固定底盘、躯干和板，双臂避开棋盘。左右目都点同一标记旁的黄圈。")

    def prompt(self):
        label = f"{SITES[self.site]}板位  {panel.CAMERAS[self.camera]}"
        if self.complete:
            return label + (" 已完成，本板位 16 张已采齐。" if self.camera == "right" else " 已完成，请勿移动标定板。")
        msg, tip = self.instructions()
        return f"{label}  第 {self.count+1}/{COUNTS[self.camera]} 张\n{msg}\n{tip}"

    def wait(self, reason):
        self.frame = self.previous = self.arm = self.torso = None
        self.score = self.torso_ms = self.arm_ms = None
        self.reason = reason

    def confirm_site(self):
        self.confirm = False
        self.wait("已确认，等待连续两次稳定检测")

    def observe(self, frame, history):
        previous = self.previous
        self.wait("")
        self.frame = frame
        ts = capture.stamp(frame.msg)
        try:
            if frame.msg.header.frame_id != self.source["frame_id"]:
                raise ValueError("相机 frame_id 与标定包不符，请核对相机和话题")
            if self.confirm:
                raise ValueError("固定好板位、底盘和躯干后按 Enter，按键不会保存图像")
            wrist = self.camera in capture.ARMS
            self.torso = capture.matched_pose(history["torso"] if wrist else history, ts, "torso", self.allow_order)
            self.torso_ms = abs(self.torso["joint_stamp_ns"]-ts)/capture.MS
            check_torso(self.groups, self.torso["q"])
            q = None
            if wrist:
                try:
                    self.arm = capture.matched_pose(history[self.camera], ts, self.camera, self.allow_order)
                except ValueError as e:
                    raise ValueError("手臂反馈  " + str(e)) from e
                self.arm_ms = abs(self.arm["joint_stamp_ns"]-ts)/capture.MS
                q = np.asarray(self.arm["q"])
            if len(frame.points) != 88 or not np.isfinite(frame.points).all():
                raise ValueError("请让 GP200 全部入镜，避开反光和遮挡")
            self.score = float(sharpness(frame.image, frame.points))
            if not np.isfinite(self.score) or self.score < MIN_SHARPNESS:
                raise ValueError("角点清晰度不足，检查对焦、照明和稳定性")
            self.session.check_pose(self.site, self.camera, ts, frame.points, q)
            if previous is None or not 100*capture.MS <= ts - previous[0] <= 2000*capture.MS:
                self.reason = "请保持静止，等待连续两次检测"
            elif _distance(frame.points, previous[1], BOARD) > 2.5:
                self.reason = "画面仍在移动，请等待停稳"
            self.previous = (ts, frame.points)
        except ValueError as error:
            self.reason = str(error)

    def metadata(self, frame, origin):
        if self.reason or self.frame is not frame or self.complete or self.confirm:
            raise ValueError(self.reason or "等待新的稳定画面")
        meta = dict(schema=SCHEMA, stage="verify", split=self.split, camera=self.camera, site=self.site,
                    index=self.count+1, pack_sha256=self.session.digest, board=BOARD,
                    image_sha256=hashlib.sha256(frame.image.tobytes()).hexdigest(),
                    width=frame.image.shape[1], height=frame.image.shape[0], topic=self.source["topic"],
                    frame_id=frame.msg.header.frame_id, stamp_ns=capture.stamp(frame.msg), corners=len(frame.points),
                    uv=frame.points.tolist(), origin_uv=origin, sharpness=self.score, torso=self.torso,
                    instruction=self.instructions()[0])
        if self.arm:
            meta.update(self.arm)
        self.session.validate(self.site, self.camera, meta)
        self.pending = meta
        return meta

    def committed(self):
        self.session.append(self.site, self.camera, self.pending)
        self.wait(f"已保存第 {self.count} 张，请按下一步提示采集")

    def preview(self):
        instruction, tip = self.instructions()
        return panel.render(dict(site=self.site, camera=self.camera, board=BOARD, frame=self.frame,
                                 counts={k: len(v) for k, v in self.groups.items()},
                                 sharpness=self.score, torso_ms=self.torso_ms, arm_ms=self.arm_ms,
                                 reason=self.reason, instruction=instruction, tip=tip,
                                 confirm=self.confirm, topic=self.source["topic"]))
