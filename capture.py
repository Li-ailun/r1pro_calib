#!/usr/bin/env python3
"""只订阅 R1 Pro 的 ROS 2 图像与实测关节反馈，手动采集静态样本。"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import select
import shlex
import sys
import time

import cv2
import numpy as np

from workflow import board_path, sample_dir


# 头部双目按 ROS 话题名区分左右。三路采集命令中的 left、right 仍指手腕。
HEAD_TOPICS = {
    "left": "/hdas/camera_head/left_raw/image_raw_color/compressed",
    "right": "/hdas/camera_head/right_raw/image_raw_color/compressed",
}
IMAGES = {
    "head": HEAD_TOPICS["left"],
    "left": "/hdas/camera_wrist_left/color/image_raw/compressed",
    "right": "/hdas/camera_wrist_right/color/image_raw/compressed",
}
TORSO = "/hdas/feedback_torso"
ARMS = {side: f"/hdas/feedback_arm_{side}" for side in ("left", "right")}
RGB_SIZES = {"head": (1920, 1080), "left": (640, 480), "right": (640, 480)}
DEFAULT_BOARD = board_path("extrinsics", "head")
MS = 1_000_000


def stamp(msg):
    ts = msg.header.stamp
    return ts.sec * 10**9 + ts.nanosec


class StreamClock:
    """按本机单调时钟计算断流时间，绝不改写相机原始时间戳。"""
    def __init__(self):
        self.last_stamp = 0
        self.received_ns = 0

    def observe(self, msg, received_ns):
        ts = stamp(msg)
        if ts <= self.last_stamp or not 0 <= msg.header.stamp.nanosec < 10**9:
            return False
        # 首帧允许任意主机时差。后续比较两个时钟各自走过的时间，排除跳变。
        if self.last_stamp and abs(ts - self.now(received_ns)) > 750 * MS:
            return False
        self.last_stamp = ts
        self.received_ns = received_ns
        return True

    def now(self, local_ns):
        if not self.last_stamp:
            return 0
        return self.last_stamp + (local_ns - self.received_ns)


def decode(msg):
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    if frame is None:
        raise ValueError(f"无法解码压缩图像，format={msg.format!r}")
    return frame


def check_size(side, image):
    w, h = image.shape[1], image.shape[0]
    expected_w, expected_h = RGB_SIZES[side]
    if (w, h) != (expected_w, expected_h):
        raise ValueError(f"{side} 实收 {w}×{h}，标定要求 {expected_w}×{expected_h}，请核对相机输出模式")


def check(node, topic):
    """短时探测默认图像、反馈，并根据实际发布的话题发现相机参数。"""
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, CompressedImage, JointState

    # 两路头图共用 head 的尺寸检查，不改变原有三路采集目录。
    image_types = {topic: side for side, topic in IMAGES.items()}
    image_types[HEAD_TOPICS["right"]] = "head"
    wanted = {name: CompressedImage for name in image_types}
    if topic:
        wanted[topic] = CompressedImage
    for name in [*ARMS.values(), TORSO]:
        wanted[name] = JointState
    received = set()
    subscribed = set()
    discovered = {}

    def report(name, msg):
        if name in received:
            return
        received.add(name)
        elapsed_ms = (node.get_clock().now().nanoseconds - stamp(msg)) / MS
        print(f"{name}   frame={msg.header.frame_id!r}   stamp_ns={stamp(msg)}"
              f"   本机 ROS 时钟减消息戳 {elapsed_ms:+.1f} ms")
        if not isinstance(msg, CameraInfo) and not -100 <= elapsed_ms <= 750:
            print("  两端时钟可能不同步。采集按本机接收时间检查断流，传感器之间仍按原始时间戳配对。")
        if isinstance(msg, JointState):
            print(f"  关节数={len(msg.position)}   name={list(msg.name)}")
        elif isinstance(msg, CameraInfo):
            print(f"  {msg.width}×{msg.height}  {msg.distortion_model}  "
                  f"K={list(msg.k)}  D={list(msg.d)}")
        else:
            try:
                image = decode(msg)
                h, w = image.shape[:2]
                print(f"  {w}×{h}  {msg.format}")
                if name in image_types:
                    check_size(image_types[name], image)
            except ValueError as error:
                print(f"  {error}")

    stop = time.monotonic() + 5
    next_scan = 0
    while rclpy.ok() and time.monotonic() < stop:
        if time.monotonic() >= next_scan:
            next_scan = time.monotonic() + 0.5
            for name, types in node.get_topic_names_and_types():
                if "camera" in name or "/feedback_" in name:
                    discovered[name] = types
                if "sensor_msgs/msg/CameraInfo" in types:
                    wanted[name] = CameraInfo
            for name, cls in wanted.items():
                if name in subscribed:
                    continue
                qos = qos_profile_sensor_data
                if cls is CameraInfo:
                    publishers = node.get_publishers_info_by_topic(name)
                    if not publishers:
                        continue
                    # HDAS 在启动时发布并保留标定消息，普通视频订阅会错过这些数据。
                    if all(p.qos_profile.durability == DurabilityPolicy.TRANSIENT_LOCAL
                           and p.qos_profile.reliability == ReliabilityPolicy.RELIABLE
                           for p in publishers):
                        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                         reliability=ReliabilityPolicy.RELIABLE)
                node.create_subscription(cls, name, lambda msg, n=name: report(n, msg), qos)
                subscribed.add(name)
        rclpy.spin_once(node, timeout_sec=0.05)
    for name in sorted(set(wanted) - received):
        print(f"5 秒内未收到 {name}")
    for name in sorted(set(discovered) - set(wanted)):
        if node.count_publishers(name):
            print(f"另有 {name}  {', '.join(discovered[name])}")


def arm_angles(msg, side, allow_order):
    q = np.asarray(msg.position, dtype=float)
    names = [s.lower() for s in msg.name]
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError("需要 7 个有效的机械臂实测关节角")
    if names == [f"{side}_arm"]:
        # 本机 HDAS 为整臂给出一个组名，无法按单关节名称排序。
        names = []
    if names and len(names) != 7:
        raise ValueError("反馈中关节名与位置数量不符")
    other = "right" if side == "left" else "left"
    if any(other in n for n in names):
        raise ValueError("反馈中含另一侧机械臂的关节名")
    if any(names) and (not all(names) or len(set(names)) != 7):
        raise ValueError("关节名重复或部分为空，无法确认顺序")
    for prefix in (f"{side}_arm_joint", f"{side}_joint", f"r1pro_{side}_arm_joint"):
        for sep in ("", "_"):
            for first in (1, 0):
                order = [f"{prefix}{sep}{i}" for i in range(first, first + 7)]
                if set(names) == set(order):
                    return q[[names.index(n) for n in order]]
    if allow_order:
        return q
    raise ValueError(f"关节名无法映射 {names}，确认反馈按关节 1–7 排列后可加 --hdas-order")


def torso_angles(msg, allow_order):
    q = np.asarray(msg.position, dtype=float)
    names = [s.lower() for s in msg.name]
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError("需要 4 个有效的躯干实测关节角")
    if names in ([], ["torso"], [""] * 4):
        if allow_order:
            return q
        raise ValueError("请确认躯干 position 对应 torso_joint1–4 后加 --hdas-order")
    for prefix in ("torso_joint", "torso_joint_", "r1pro_torso_joint"):
        order = [prefix + str(i) for i in range(1, 5)]
        if len(names) == 4 and set(names) == set(order):
            return q[[names.index(n) for n in order]]
    raise ValueError(f"躯干关节名无法映射 {names}")


def matched_pose(history, image_ns, side, allow_order):
    # 对曝光前后的一段实测角度做静止检查，避免运动中仅凭一帧误判。
    window = [msg for msg in history if -300*MS <= stamp(msg) - image_ns <= 100*MS]
    times = np.array([stamp(msg) for msg in window], dtype=np.int64)
    if len(times) < 2 or times[0] > image_ns - 250*MS or times[-1] < image_ns + 50*MS:
        raise ValueError("图像附近关节反馈不足，请检查时间同步并停稳 1 秒再拍")
    if np.any(np.diff(times) <= 0) or np.max(np.diff(times)) > 60*MS:
        raise ValueError("关节时间戳乱序、重复或有超过 60 ms 的间断")
    i = int(np.argmin(abs(times - image_ns)))
    if abs(times[i] - image_ns) > 20*MS:
        raise ValueError("相机与关节反馈时间差超过 20 ms")
    angles = np.array([torso_angles(m, allow_order) if side == "torso" else arm_angles(m, side, allow_order)
                       for m in window])
    if np.ptp(angles, axis=0).max() > 0.003:
        raise ValueError("曝光附近关节仍在运动，停稳后再采集")
    return dict(q=angles[i].tolist(), joint_stamp_ns=int(times[i]),
                joint_names_raw=list(window[i].name), joint_topic=TORSO if side == "torso" else ARMS[side])


@dataclass
class Frame:
    msg: object
    image: np.ndarray
    xyz: np.ndarray
    points: np.ndarray

    @property
    def scale(self):
        h, w = self.image.shape[:2]
        return min(1.0, 960 / w, 720 / h)

    def preview(self, board, mark_origin):
        from target import min_corners, origin_choices

        display = cv2.resize(self.image, None, fx=self.scale, fy=self.scale)
        if board is None:
            return display
        required = min_corners(board)
        count = len(self.points)
        color = (50, 250, 50) if count >= required else (0, 80, 255)
        for center in np.rint(self.points * self.scale).astype(int):
            cv2.circle(display, tuple(center), 2, color, -1, cv2.LINE_AA)
        if mark_origin and count >= required:
            for point in origin_choices(self.points, board):
                center = tuple(np.rint(point * self.scale).astype(int))
                cv2.circle(display, center, 9, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.circle(display, center, 9, (0, 255, 255), 2, cv2.LINE_AA)
        label = f"Corners {count}  (min {required})"
        for ink, width in [((0, 0, 0), 4), (color, 2)]:
            cv2.putText(display, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, ink, width, cv2.LINE_AA)
        return display


def prepare_frame(msg, side, board):
    from target import detect

    image = decode(msg)
    check_size(side, image)
    # 保存无损 BGR 原图，离线读回后由 detect 以相同方式转灰度。
    if board is None:
        return Frame(msg, image, np.empty((0, 3)), np.empty((0, 2)))
    xyz, points = detect(image, board)
    return Frame(msg, image, xyz, points)


def capture(node, args, board):
    if args.camera == "wrists" and args.stage == "handeye":
        print("腕部手眼引导，先左腕后右腕。每侧至少 20 张训练，覆盖达标后再拍 5 张验证。")
        for side in ARMS:
            if not _capture_stage(node, args, board, side, "train"):
                print("已暂停双腕手眼采集，保持板位和躯干不变，可用原命令续拍。")
                return
            if side == "left":
                print("左腕已完成。右腕可另选固定板位，右腕已有样本时请保持原板位。")
        print("双腕手眼采集完成。请运行 python3 solve.py handeye wrists")
        return
    if args.camera == "wrists":
        from wrist_capture import STAGES
        print("自动分组，左腕训练 30 张 → 左腕验证 10 张 → 右腕训练 30 张 → 右腕验证 10 张。")
        print("保存成功后计数，按 Q 暂停整轮。再次运行会从未完成的步骤继续。")
        for side, split in STAGES:
            if not _capture_stage(node, args, board, side, split):
                print("已暂停双腕采集。")
                return
        print("双腕四组采集完成，已退出。")
        return
    _capture_stage(node, args, board, args.camera, getattr(args, "split", "train"))


def _capture_stage(node, args, board, side, split, *, common=None):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, JointState
    from target import min_corners, orient_corners

    sensor = "head" if side == "head_right" else side
    topic = args.topic or (HEAD_TOPICS["right"] if side == "head_right" else IMAGES[side])
    guide = None
    window = side
    guided = getattr(args, "guided", False)
    if common is not None:
        guide, window, split = common, common.window, common.split
        if not guided or args.stage != "verify" or topic != common.source["topic"]:
            raise ValueError("共板验收需要标定包指定的原始相机话题和引导模式")
        print(guide.prompt(), flush=True)
    elif guided:
        if side == "head":
            from head_guide import Guide, WINDOW
            guide = Guide(args.root, topic, board, args.hdas_order)
            print("头部外参引导，固定 GP600 和底盘。训练 20 张，双轴覆盖达标后自动切换验证 5 张。")
        else:
            from wrist_handeye import Guide, WINDOW
            guide = Guide(args.root, side, topic, board, args.hdas_order)
            print(f"{guide.label}外参引导，固定 GP200、底盘和躯干，仅手动调整{guide.motion}。"
                  "训练至少 20 张，双轴覆盖达标后自动切换验证 5 张。")
        window, split = WINDOW, guide.split
        print(guide.prompt(), flush=True)
        if guide.complete:
            return True
    if args.stage == "intrinsics" and side in ARMS:
        from target import load_board
        from workflow import GP200
        if board == load_board(GP200):
            from wrist_capture import Guide, WINDOW
            guide = Guide(args.root, side, split, topic, board, args.camera == "wrists")
            window = WINDOW
            print(guide.prompt(), flush=True)
            if guide.complete:
                return True
    folder = sample_dir(args.root, args.stage, side, split)
    folder.mkdir(parents=True, exist_ok=True)
    latest = deque(maxlen=1)
    histories = {}
    stream = StreamClock()

    def receive(msg):
        if stream.observe(msg, time.monotonic_ns()):
            latest.append(msg)

    subscriptions = [node.create_subscription(CompressedImage, topic, receive, qos_profile_sensor_data)]
    arm = None
    if args.stage == "cad":
        arm = args.arm
    if args.stage == "extrinsics":
        arm = side if side in ARMS else args.head_arm
    if args.stage in ("handeye", "verify"):
        arm = side if side in ARMS else None
    joints = [arm] if arm else []
    if args.stage in ("handeye", "verify"):
        joints.append("torso")
    def subscribe(group):
        channel = TORSO if group == "torso" else ARMS[group]
        buf = histories[group] = deque(maxlen=2048 if guided else 1024)
        qos = qos_profile_sensor_data
        if guided and qos is not None:
            # 500 Hz 躯干反馈，保留足够的消息跨过界面重绘和原图落盘。
            from copy import copy
            qos = copy(qos)
            qos.depth = 256
        subscriptions.append(node.create_subscription(JointState, channel, buf.append, qos))
        print(f"实测关节反馈 {channel}")
    for group in joints:
        subscribe(group)
    seen = []
    if not guide and args.stage in ("intrinsics", "handeye"):
        for part in ("train", "valid"):
            for item in sample_dir(args.root, args.stage, side, part).glob("*.json"):
                old = json.loads(item.read_text())
                if old.get("board") != board or old.get("topic") != topic:
                    raise ValueError(f"{item} 标定板或话题不同，请更换 --root")
                if "uv" in old:
                    seen.append(np.asarray(old["uv"], dtype=np.float32))
    saved_count = guide.count if guide else len(list(folder.glob("*.png")))
    print(f"图像 {topic}  →  {folder}")
    w, h = RGB_SIZES[sensor]
    required = min_corners(board) if board else 0
    if args.stage == "cad":
        print(f"记录头部左目原图及 {arm} 实测关节角，用于离线投影。")
    else:
        print(f"标定原图 {w}×{h}，仅预览缩小显示。{board['type']} 需要至少 {required} 个角点。")
    if args.stage == "handeye":
        print("底盘和标定板在训练与验证两组间均不能移动。"
              + ("每次改变躯干姿态后停稳。" if not arm else "固定躯干，每次改变腕姿后停稳。"))
    elif args.stage == "verify":
        print("整轮四路相机都看同一块固定 GP200。固定底盘与躯干，在新腕姿处停稳采集。")
    elif args.head_arm:
        print(f"固定底盘、躯干和头部。标定板须刚性固定在 {arm} 侧夹爪上，随该臂改变姿态。")
    elif args.stage == "extrinsics":
        print("本组外参采集期间固定底盘、躯干、头部和标定板。")
    mark_origin = args.stage in ("extrinsics", "handeye", "verify") and board["type"] == "chessboard"
    if mark_origin and args.preview:
        print("停稳约 1 秒后，左键点击黄色圆圈中的内角点保存。各路、各姿态都要点棋盘上同一个物理角点。")
    if guided:
        print("引导模式仅点击黄圈保存。按 Q 暂停，底盘与棋盘没动时可用原命令续拍。")
    else:
        print("停稳约 1 秒后，在终端回车或预览窗口按空格保存。在终端输入 q 回车或在预览窗口按 q 退出。")
    if mark_origin and not guided:
        label = ["python3", "label.py", side, "--root", str(args.root)]
        if args.stage == "handeye":
            label.extend(["--stage", "handeye", "--split", split])
        if args.board != DEFAULT_BOARD:
            label.extend(["--board", str(args.board)])
        print(f"键盘保存后需在求解前补标原点，请运行 {shlex.join(label)}")

    def check_fresh(msg):
        ts = stamp(msg)
        if ts <= 0 or not 0 <= stream.now(time.monotonic_ns()) - ts <= 750*MS:
            raise ValueError("图像流已过期，请等待相机恢复")

    def save(frame, origin=None):
        nonlocal saved_count, folder, split
        if frame is None:
            raise ValueError("还没有可用图像，请稍候或先运行 check")
        if args.preview:
            # 当前帧在检测前已检查过时钟。点击时仅核对视频流没有中断，检测耗时不计作传输延迟。
            check_fresh(latest[-1])
            if stream.now(time.monotonic_ns()) - stamp(frame.msg) > 2500 * MS:
                raise ValueError("显示帧已过期，请等待更新后再保存")
        msg = frame.msg
        ts = stamp(msg)
        if len(frame.points) < required:
            raise ValueError(f"只识别到 {len(frame.points)} 个角点，需要至少 {required} 个")
        if required and np.linalg.matrix_rank(frame.xyz[:, :2] - frame.xyz[0, :2]) < 2:
            raise ValueError("有效角点共线，请让更多区域入镜")
        meta = dict(topic=topic, frame_id=msg.header.frame_id, stamp_ns=ts,
                    board=board, head_arm=args.head_arm, q=None, joint_stamp_ns=None,
                    width=w, height=h, corners=len(frame.points))
        meta.update(camera=side, stage=args.stage, split=split)
        if arm and args.stage == "cad":
            meta["arm"] = arm
        if guided:
            meta.update(guide.metadata(frame, origin))
        elif guide:
            if not args.preview:
                guide.observe(frame, check_motion=False)
            meta.update(guide.metadata(frame))
        elif board and board["type"] == "chessboard" and args.stage in ("intrinsics", "handeye"):
            from capture_stereo import is_duplicate, sharpness, MIN_SHARPNESS
            score = float(sharpness(frame.image, frame.points))
            if not np.isfinite(score) or score < MIN_SHARPNESS:
                raise ValueError(f"角点局部清晰度不足 {score:.1f}，请停稳并检查对焦")
            if any(is_duplicate(frame.points, uv, board) for uv in seen):
                raise ValueError("当前视角与已有训练或验证图像近重复，请更换姿态")
            meta.update(uv=frame.points.tolist(), sharpness=score)
        if origin is not None and not guided:
            orient_corners(frame.points, board, origin)  # 与离线标注共用点击范围检查。
            meta["origin_uv"] = origin
        if histories and not guided:
            until = time.monotonic() + 0.35
            while any(not h or stamp(h[-1]) < ts + 60*MS for h in histories.values()) and time.monotonic() < until:
                rclpy.spin_once(node, timeout_sec=0.01)
            for group, history in histories.items():
                matched = matched_pose(history, ts, group, args.hdas_order)
                if group == "torso":
                    meta["torso"] = matched
                else:
                    meta.update(matched)
        png = folder / f"{ts}.png"
        if png.exists() or png.with_suffix(".json").exists():
            raise ValueError("同一时间戳已有样本，请换姿态再拍")
        if not cv2.imwrite(str(png), frame.image):
            raise OSError(f"写入失败 {png}")
        record = png.with_suffix(".json")
        try:
            record.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
        except (OSError, TypeError, ValueError):
            # 只清理本次新建且未配对成功的样本。
            png.unlink(missing_ok=True)
            record.unlink(missing_ok=True)
            raise
        saved_count += 1
        if guide:
            guide.committed()
        elif "uv" in meta:
            seen.append(frame.points)
        print(f"已保存 {png}   {len(frame.points)} 个角点，本目录累计 {saved_count} 张")
        if guide:
            if guided and split != guide.split:
                split, saved_count = guide.split, guide.count
                folder = sample_dir(args.root, args.stage, side, split)
                folder.mkdir(parents=True, exist_ok=True)
                print(f"训练完成，进入独立验证，棋盘和底盘保持不动。保存至 {folder}")
            print(guide.prompt(), flush=True)
            if args.preview and not guide.complete and not guided:
                cv2.imshow(window, guide.preview())
        if mark_origin and origin is None:
            print(f"该图尚未标注原点，请在求解前运行 {shlex.join(label)}")

    shown = None
    clicks = deque(maxlen=1)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and shown is not None:
            if common is not None:
                pixel = common.point(shown, x, y)
                if pixel is not None and not common.confirm:
                    clicks.append((shown, pixel))
                return
            if guided and not (0 <= x < round(w * shown.scale) and 0 <= y < round(h * shown.scale)):
                return
            # 连同点击时实际显示的帧一起保留，后到的图像不能替代该帧。
            clicks.append((shown, [x / shown.scale, y / shown.scale]))

    if args.preview:
        cv2.namedWindow(window)
        if guide:
            cv2.imshow(window, guide.preview())
        if mark_origin:
            cv2.setMouseCallback(window, on_mouse)

    # 仅保留一个正在检测的任务。检测耗时较长时仍接收关节反馈，不排队处理过期帧。
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = last_msg = None
        next_preview = next_input = 0
        last_reason = None
        read_stdin = True
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            now = time.monotonic()
            if now < next_input:
                continue
            next_input = now + 0.02
            try:
                if guide and shown is not None:
                    now_ns = stream.now(time.monotonic_ns())
                    if now_ns - stamp(latest[-1]) > 750*MS or now_ns - stamp(shown.msg) > 2500*MS:
                        shown = None
                        guide.wait("图像流已过期，请等待新画面")
                        cv2.imshow(window, guide.preview())
                key = cv2.waitKey(1) if args.preview else -1
                if key in (27, ord("q"), ord("Q")):
                    break
                # 部分 HighGUI 后端以 -1 表示不支持查询可见性，不能当成关闭。
                if common is not None and cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) == 0:
                    break
                requested = key in (10, 13, ord(" "))
                enter = key in (10, 13)
                if read_stdin and select.select([sys.stdin], [], [], 0)[0]:
                    line = sys.stdin.readline()
                    if line.strip().lower() == "q" or (not line and not args.preview):
                        break
                    read_stdin = bool(line)
                    requested |= bool(line) and not line.strip()
                    enter |= bool(line) and not line.strip()
                if common is not None and enter and common.confirm:
                    common.confirm_site()
                    clicks.clear()
                    shown = None
                    cv2.imshow(window, common.preview())
                    print(common.prompt(), flush=True)
                    continue
                if clicks:
                    save(*clicks.pop())
                    if guided:
                        shown = None
                        if guide.complete:
                            break
                elif requested:
                    if guided:
                        raise ValueError("请在 READY 时点击标记旁的黄色内角点保存")
                    if args.preview:
                        save(shown)
                    elif latest:
                        check_fresh(latest[-1])
                        job = worker.submit(prepare_frame, latest[-1], sensor, board)
                        while rclpy.ok() and not job.done():
                            rclpy.spin_once(node, timeout_sec=0.01)
                        if rclpy.ok():
                            save(job.result())
                    else:
                        raise ValueError("未收到图像，请先运行 check")
                    if guide and guide.complete:
                        break

                if pending is not None and pending.done():
                    if guided:
                        # 检测快于反馈时先继续 spin，等到曝光后 60 ms 再做整窗检查。
                        ts = stamp(last_msg)
                        if now < feedback_deadline and any(
                                not buf or stamp(buf[-1]) < ts + 60*MS for buf in histories.values()):
                            continue
                    done, pending = pending, None
                    shown = None
                    frame = done.result()
                    if guide:
                        if guided:
                            guide.observe(frame, histories if arm else histories["torso"])
                            if guide.reason != last_reason:
                                last_reason = guide.reason
                                print("WAIT  " + last_reason if last_reason else "READY  点击标记旁的黄圈保存", flush=True)
                        else:
                            guide.observe(frame)
                        display = guide.preview()
                    else:
                        display = frame.preview(board, mark_origin)
                        cv2.putText(display, f"{side}  {split}  saved {saved_count}",
                                    (12, 54), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 230, 255), 2, cv2.LINE_AA)
                    cv2.imshow(window, display)
                    shown = frame
                if (args.preview and pending is None and latest and latest[-1] is not last_msg
                        and now >= next_preview):
                    next_preview = now + 0.12
                    feedback_deadline = now + 0.35
                    last_msg = latest[-1]
                    check_fresh(last_msg)
                    pending = worker.submit(prepare_frame, last_msg, sensor, board)
            except (ValueError, cv2.error) as error:
                print(f"未保存，{error}")
                if guided and shown is not None:
                    guide.reason = str(error)
                    cv2.imshow(window, guide.preview())
                elif guide and args.preview and shown is None:
                    guide.wait(str(error))
                    cv2.imshow(window, guide.preview())
    if args.camera == "wrists" or common is not None:
        for subscription in subscriptions:
            node.destroy_subscription(subscription)
        return guide.complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "intrinsics", "extrinsics", "handeye", "verify", "cad"])
    parser.add_argument("camera", nargs="?", choices=[*IMAGES, "head_right", "wrists"],
                        help="wrists 按左右顺序自动采集，支持 intrinsics 及 handeye --guided --preview")
    parser.add_argument("--root", type=Path, help="默认 data，综合验收默认 validation")
    parser.add_argument("--split", choices=["train", "valid"], default="train", help="内参或手眼的独立留出集")
    parser.add_argument("--board", type=Path, help="头部单目内参、躯干手眼默认 GP600，其余默认 GP200")
    parser.add_argument("--topic", help="覆盖默认的 CompressedImage 话题")
    parser.add_argument("--preview", action="store_true", help="在有桌面的环境中预览画面")
    parser.add_argument("--guided", action="store_true", help="头部或腕部手眼分步引导，每侧训练至少 20 张，验证 5 张")
    parser.add_argument("--arm", choices=list(ARMS), help="cad head 要记录的手臂")
    parser.add_argument("--head-arm", choices=list(ARMS),
                        help="仅限 extrinsics head，标定板刚性固定在指定侧夹爪上，同步记录该臂关节角")
    parser.add_argument("--hdas-order", action="store_true",
                        help="确认整组反馈按 URDF 的关节顺序排列后启用，手臂 1–7，躯干 1–4")
    args = parser.parse_args()
    if args.guided and (args.stage != "handeye" or args.camera not in ("head", "left", "right", "wrists")
                        or not args.preview or args.split != "train" or args.topic):
        parser.error("引导请使用 handeye head、handeye left、handeye right 或 handeye wrists，"
                     "加 --guided --preview，自动选择话题及训练、验证分组")
    if args.camera == "wrists" and (args.stage != "intrinsics" and not args.guided
                                    or args.topic or args.split != "train" or args.board):
        parser.error("双腕自动分组用 intrinsics wrists --preview 或 handeye wrists --guided --preview，"
                     "自动选择两侧话题、训练/验证和 GP200")
    if (args.stage == "cad" and (args.camera != "head" or not args.arm)) or (args.arm and args.stage != "cad"):
        parser.error("CAD 投影样本使用 cad head --arm left 或 --arm right")
    if args.head_arm and (args.stage, args.camera) != ("extrinsics", "head"):
        parser.error("--head-arm 仅用于 extrinsics head")
    if args.stage != "check" and not args.camera:
        parser.error("请指定 head、left 或 right")
    args.root = args.root or Path("validation" if args.stage == "verify" else "data")
    args.board = args.board or board_path(args.stage, args.camera)
    if args.camera == "head_right" and args.stage != "verify":
        parser.error("头部右目只用于综合验收，双目采集请使用 capture_stereo.py")
    if args.split == "valid" and args.stage not in ("intrinsics", "handeye"):
        parser.error("--split valid 仅用于 intrinsics 或 handeye")
    if args.preview and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        parser.error("未检测到图形桌面，请去掉 --preview")
    if args.stage != "check":
        from target import load_board
        try:
            board = None if args.stage == "cad" else load_board(args.board)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        cv2.setNumThreads(min(cv2.getNumThreads(), 4))
    try:
        import rclpy
    except ImportError as error:
        parser.error(f"采集需要 ROS 2，请在已加载 ROS 2 环境的终端运行。{error}")
    rclpy.init(args=[])
    node = rclpy.create_node("r1pro_calib_capture", enable_rosout=False)
    try:
        if args.stage == "check":
            check(node, args.topic)
        else:
            capture(node, args, board)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        pass
    finally:
        if args.preview:
            cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
