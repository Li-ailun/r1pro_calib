#!/usr/bin/env python3
"""只读订阅 R1 Pro 头部双目，按图像时间戳配对并手动保存静止的 GP600 棋盘。"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import select
import sys
import tempfile
import time

import cv2 as cv
import numpy as np

from capture import HEAD_TOPICS, MS, RGB_SIZES, StreamClock, check_size, decode, stamp
import pose_guide
import target
from workflow import GP600


DEFAULT_BOARD = GP600
SIDES = ("left", "right")
SPLITS = ("train", "valid")
MIN_SHARPNESS = 30.0
WINDOW = "GP600 | left_raw / right_raw"


def _grid(uv, board):
    points = np.asarray(uv, dtype=np.float32)
    if (board["type"] != "chessboard" or points.shape != (target.min_corners(board), 2)
            or not np.isfinite(points).all()):
        raise ValueError("需要完整、有效的普通棋盘格内角点")
    return points.reshape(board["inner_rows"], board["inner_cols"], 2)


def _orders(grid):
    # 长方形保持行列，正方形还可能交换两轴。
    axes = [grid]
    if grid.shape[0] == grid.shape[1]:
        axes.append(grid.transpose(1, 0, 2))
    for g in axes:
        yield from (g, g[:, ::-1], g[::-1], g[::-1, ::-1])


def _rms(delta):
    return float(np.sqrt(np.mean(np.sum(delta ** 2, axis=-1))))


def align_pair(left_uv, right_uv, board):
    """保持左目顺序。近似平行的双目可有任意符号的水平视差，拒绝方向有歧义的原图点对。"""
    left, right = (_grid(uv, board) for uv in (left_uv, right_uv))
    # 同一平面上各小格不能出现局部反折或共线。
    for grid in (left, right):
        dx = np.diff(grid, axis=1)[:-1]
        dy = np.diff(grid, axis=0)[:, :-1]
        area = dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0]
        if not ((area > 0).all() or (area < 0).all()):
            raise ValueError("棋盘角点共线或局部错序，无法确认对应关系")
    # 先去掉整板的平移，再比较所有候选的形状。禁止逐角点就近匹配。
    offset = (left - right).mean(axis=(0, 1))
    candidates = sorted(_orders(right), key=lambda g: _rms(left - g - offset))
    best, second = candidates[:2]
    error = _rms(left - best - offset)
    spread = _rms(left - left.mean(axis=(0, 1)))
    if error >= .65 * _rms(left - second - offset) or error > .45 * spread:
        raise ValueError("左右棋盘角点顺序不明确，请减小倾角或重拍")
    if np.max(np.abs(left[..., 1] - best[..., 1])) > 100:
        raise ValueError("原图对应角点垂直差超过 100 px，请检查双目画面")
    return np.ascontiguousarray(best.reshape(-1, 2))


def _distance(uv, prev_uv, board):
    grid = _grid(uv, board)
    return min(_rms(grid - other) for other in _orders(_grid(prev_uv, board)))


def _pitches(grid):
    return np.concatenate([np.linalg.norm(np.diff(grid, axis=k), axis=2).ravel() for k in (0, 1)])


def is_duplicate(uv, prev_uv, board):
    """所有内角点的 RMS 位移不超过半格时，视为近重复姿态。"""
    pitch = np.median(_pitches(_grid(uv, board)))
    return _distance(uv, prev_uv, board) <= max(3., pitch * .5)


def sharpness(img, uv):
    """各内角点 21×21 邻域的灰度 Laplacian 方差中位数，排除背景纹理。"""
    if not len(uv):
        return 0.
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY) if img.ndim == 3 else img
    lap = cv.Laplacian(gray, cv.CV_32F)
    h, w = gray.shape
    values = [lap[y-10:y+11, x-10:x+11].var() for x, y in np.rint(uv).astype(int)
              if 10 <= x < w - 10 and 10 <= y < h - 10]
    return float(np.median(values)) if values else 0.


def check_fresh(messages, now_ns):
    for msg in messages:
        ts = stamp(msg)
        if ts <= 0 or not -100 * MS <= now_ns - ts <= 750 * MS:
            raise ValueError("同步画面已过期，请等待新的双目图像")


class Synchronizer:
    """回调只保留短队列。检测和写盘慢时，取最新完整对，每条消息最多匹配一次。"""
    def __init__(self, max_skew_ns):
        self.limit = max_skew_ns
        self.queues = {side: deque(maxlen=16) for side in SIDES}
        self.clocks = {side: StreamClock() for side in SIDES}
        self.received = dict.fromkeys(SIDES, 0)
        self.invalid_time = 0
        self.latest = None
        self.count = 0

    def summary(self):
        return (f"左目收到 {self.received['left']} 帧，右目收到 {self.received['right']} 帧，"
                f"时间戳异常 {self.invalid_time} 帧，已同步 {self.count} 对")

    def now(self, local_ns):
        # 任一路断流时，即使另一路仍在更新，也要让旧的同步对过期。
        return max(clock.now(local_ns) for clock in self.clocks.values())

    def push(self, side, msg, now_ns):
        self.received[side] += 1
        if not self.clocks[side].observe(msg, now_ns):
            self.invalid_time += 1
            return
        self.queues[side].append(msg)
        left, right = (self.queues[k] for k in SIDES)
        while left and right:
            diff = stamp(left[0]) - stamp(right[0])
            if abs(diff) <= self.limit:
                self.latest = left.popleft(), right.popleft()
                self.count += 1
            elif diff < 0:
                left.popleft()
            else:
                right.popleft()


@dataclass
class Eye:
    msg: object
    image: np.ndarray
    points: np.ndarray
    sharpness: float
    coverage: float

    def metadata(self, side):
        w, h = self.image.shape[1::-1]
        return dict(topic=HEAD_TOPICS[side], frame_id=self.msg.header.frame_id, stamp_ns=stamp(self.msg),
                    width=w, height=h, corners=len(self.points), sharpness=self.sharpness,
                    coverage=self.coverage, uv=self.points.tolist())


@dataclass
class Pair:
    left: Eye
    right: Eye
    reason: str
    order: str = "未对齐"

    @property
    def skew_ns(self):
        return abs(stamp(self.left.msg) - stamp(self.right.msg))

    @property
    def eyes(self):
        return self.left, self.right


def _detect(msg, board):
    image = decode(msg)
    check_size("head", image)
    _, uv = target.detect(image, board)
    area = cv.contourArea(cv.convexHull(uv)) if len(uv) >= 3 else 0.
    return Eye(msg, image, uv, sharpness(image, uv), area / (image.shape[0] * image.shape[1]))


def analyze(messages, board):
    left, right = (_detect(msg, board) for msg in messages)
    pair = Pair(left, right, "")
    try:
        aligned = align_pair(left.points, right.points, board)
        pair.order = "原顺序一致" if np.array_equal(right.points, aligned) else "已重排右目角点"
        right.points = aligned
        for side, eye in zip(SIDES, pair.eyes):
            if eye.sharpness < MIN_SHARPNESS:
                raise ValueError(f"{side} 棋盘模糊或对比度不足")
            if eye.coverage < .01 or np.min(_pitches(_grid(eye.points, board))) < 8:
                raise ValueError(f"{side} 棋盘过小或倾角过大")
    except ValueError as error:
        pair.reason = str(error)
    return pair


def motion_reason(pair, previous, board):
    if pair.reason:
        return pair.reason
    if previous is None or previous.reason:
        return "等待连续两次检测到清晰的棋盘"
    for eye, prev in zip(pair.eyes, previous.eyes):
        dt = stamp(eye.msg) - stamp(prev.msg)
        if not 100 * MS <= dt <= 2000 * MS:
            return "等待相邻两次检测，检查采集帧率"
        if _distance(eye.points, prev.points, board) > 2.5:
            return "棋盘仍在移动，请停稳再拍"
    return ""


def _check_history(folder, meta, board):
    # 保存前重新读取两个集合，重启采集或切换 split 后仍能发现重复。
    for split in SPLITS:
        for path in (folder / split).glob("[0-9]*/pair.json"):
            previous = json.loads(path.read_text(encoding="utf8"))
            if previous.get("board") != board:
                raise ValueError(f"{path} 标定板配置不同，请分开采集")
            duplicate = True
            for side in SIDES:
                old, new = previous[side], meta[side]
                if any(old[k] != new[k] for k in ("topic", "frame_id", "width", "height")):
                    raise ValueError(f"{path} 的 {side} 图像来源或尺寸不同")
                if old["stamp_ns"] == new["stamp_ns"]:
                    raise ValueError(f"与 {path.parent} 的 {side} 时间戳重复")
                if not duplicate:
                    continue
                uv = old.get("uv")
                if uv is None:
                    img = cv.imread(str(path.parent / f"{side}.png"))
                    if img is None:
                        raise ValueError(f"{path} 缺少 {side} 图像，无法检查重复")
                    _, uv = target.detect(img, board)
                duplicate = is_duplicate(new["uv"], uv, board)
            if duplicate:
                raise ValueError(f"与 {path.parent} 的双目姿态重复，请换姿态")


def save_pair(pair, root, split, board, saved=None):
    if pair.reason:
        raise ValueError(pair.reason)
    meta = {side: eye.metadata(side) for side, eye in zip(SIDES, pair.eyes)}
    meta.update(board=board, split=split, skew_ns=pair.skew_ns, order=pair.order)
    if saved is not None:
        # 记录拍摄时的摆放建议，和实际测得的角点分开保存。
        meta["pose_guide"] = pose_guide.current(split, saved)
    folder = root / "stereo"
    _check_history(folder, meta, board)
    dest = folder / split / str(meta["left"]["stamp_ns"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise ValueError(f"{dest} 已存在")
    # 同一文件系统内整目录重命名，编码或写入失败不会留下半对样本。
    with tempfile.TemporaryDirectory(prefix=".pair-", dir=dest.parent) as tmp:
        tmp = Path(tmp)
        for side, eye in zip(SIDES, pair.eyes):
            if not cv.imwrite(str(tmp / f"{side}.png"), eye.image):
                raise OSError(f"{side} 图像写入失败")
        (tmp / "pair.json").write_text(json.dumps(meta, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
                                       encoding="utf8")
        tmp.rename(dest)
    return dest


def _saved_count(root, split, board, limit_ns):
    """启动订阅前核对当组已提交的样本，跳过未提交目录、坏图和不匹配的记录。"""
    count = 0
    for path in (root / "stereo" / split).glob("[0-9]*/pair.json"):
        try:
            meta = json.loads(path.read_text(encoding="utf8"))
            if meta["board"] != board or meta.get("split", split) != split:
                raise ValueError("棋盘或数据集不符")
            left_ns, right_ns = (meta[k]["stamp_ns"] for k in SIDES)
            if (str(left_ns) != path.parent.name or min(left_ns, right_ns) <= 0
                    or abs(left_ns - right_ns) > limit_ns):
                raise ValueError("时间戳或同步时间差不符")
            for side in SIDES:
                eye = meta[side]
                if (eye["topic"] != HEAD_TOPICS[side]
                        or (eye["width"], eye["height"]) != RGB_SIZES["head"]):
                    raise ValueError(f"{side} 话题或尺寸不符")
                image = path.parent / f"{side}.png"
                frame = cv.imread(str(image)) if image.is_file() else None
                if frame is None:
                    raise ValueError(f"{side} 图像缺失或无法读取")
                check_size("head", frame)
            count += 1
        except (KeyError, TypeError, ValueError, OSError, cv.error) as error:
            print(f"{path.parent} 未计入有效对数，{error}")
    return count


def _preview(pair, reason, split, saved):
    panel = pose_guide.panel(split, saved, reason)
    if pair is None:
        canvas = np.full((405, 1440, 3), (39, 31, 25), np.uint8)
        for x, side in zip((0, 720), SIDES):
            cv.putText(canvas, side + "_raw   WAIT", (x+220, 212), cv.FONT_HERSHEY_SIMPLEX,
                       .95, (221, 218, 214), 2, cv.LINE_AA)
        return np.vstack([canvas, panel])
    images = []
    for side, eye in zip(SIDES, pair.eyes):
        image = cv.resize(eye.image, (720, 405), interpolation=cv.INTER_AREA)
        color = (0, 90, 255) if reason else (60, 255, 60)
        for i, p in enumerate(np.rint(eye.points * (720 / 1920)).astype(int)):
            cv.circle(image, tuple(p), 2 if i else 6, color, -1, cv.LINE_AA)
        label = (f"{side}_raw   {len(eye.points)} pts   sharp {eye.sharpness:.0f}   "
                 f"{eye.coverage:.1%}   {pair.skew_ns / MS:.2f} ms   {'WAIT' if reason else 'READY'}")
        for ink, width in [((0, 0, 0), 4), (color, 2)]:
            cv.putText(image, label, (12, 24), cv.FONT_HERSHEY_SIMPLEX, .58, ink, width, cv.LINE_AA)
        images.append(image)
    return np.vstack([np.hstack(images), panel])


def _report(pair, sync, elapsed_ms, reason):
    print(f"{sync.summary()}，本对时间差 {pair.skew_ns / MS:.2f} ms，"
          f"处理耗时 {elapsed_ms:.0f} ms")
    for side, eye in zip(SIDES, pair.eyes):
        print(f"  {side}  {eye.image.shape[1]}×{eye.image.shape[0]}  frame={eye.msg.header.frame_id!r}  "
              f"stamp_ns={stamp(eye.msg)}  {len(eye.points)} 角点  "
              f"清晰度 {eye.sharpness:.1f}  内角点覆盖 {eye.coverage:.1%}")
    print(f"角点顺序 {pair.order}，{reason or '图像质量通过'}")


def _save_result(job, split, saved):
    try:
        path = job.result()
    except (ValueError, OSError, KeyError, cv.error) as error:
        print(f"未保存，{error}")
        return saved
    print(f"已保存 {path}，{split} 累计 {saved + 1} 对")
    print(pose_guide.format_prompt(split, saved + 1), flush=True)
    return saved + 1


def capture(node, args, board):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage

    sync = Synchronizer(round(args.max_skew_ms * MS))
    saved = 0
    if args.check:
        print("只读检查，不保存图像。请让完整棋盘同时出现在左右画面中，等待同步图像对。")
    else:
        folder = args.root / "stereo" / args.split
        print(f"正在核对 {folder} 中已保存的图像对…", flush=True)
        saved = _saved_count(args.root, args.split, board, sync.limit)
        print(f"{args.split} 已保存 {saved} 对。停稳后按空格或在终端回车保存，q 退出。")
        print(pose_guide.format_prompt(args.split, saved), flush=True)
    for side in SIDES:
        print(f"{side}  {HEAD_TOPICS[side]}")
        node.create_subscription(CompressedImage, HEAD_TOPICS[side],
                                 lambda msg, k=side: sync.push(k, msg, time.monotonic_ns()),
                                 qos_profile_sensor_data)
    preview = not args.no_preview and not args.check
    reason = "正在等待左右目同步图像"
    if preview:
        cv.namedWindow(WINDOW)
        cv.imshow(WINDOW, _preview(None, reason, args.split, saved))
    print(f"每目需 {RGB_SIZES['head'][0]}×{RGB_SIZES['head'][1]} 和 {target.min_corners(board)} 个角点，"
          f"最大时间差 {args.max_skew_ms:g} ms。")

    pending = writing = shown = last = None
    read_stdin = not args.check
    start = next_input = next_report = next_analysis = time.monotonic()
    next_wait_report = start + 1
    # 主线程只接收消息并处理按键。检测最多一个在途任务，写入时不阻塞配对。
    with ThreadPoolExecutor(max_workers=2) as pool:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.01)
            now = time.monotonic()
            if now < next_input:
                continue
            next_input = now + .02
            redraw = False
            if writing and writing.done():
                saved = _save_result(writing, args.split, saved)
                writing = None
                redraw = True
            if args.check and pending is None and now - start > 8:
                raise ValueError(f"8 秒内未收到新鲜同步图像对，{sync.summary()}。"
                                 "请检查左右话题和两路原始时间戳")
            if not args.check and shown is None and now >= next_wait_report:
                reason = ("正在检测棋盘" if pending else "等待同步图像") + "，" + sync.summary()
                print(reason, flush=True)
                next_wait_report = now + 2
                redraw = True
            # 先响应当前显示帧的按键，再替换显示帧。即使有更新的已配对消息也不改变保存对象。
            key = cv.waitKey(1) if preview else -1
            if key in (27, ord("q")):
                break
            requested = key in (10, 13, ord(" "))
            if read_stdin and select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if line.strip().lower() == "q" or (not line and not preview):
                    break
                read_stdin = bool(line)
                requested |= bool(line) and not line.strip()
            if shown is not None and not reason:
                # 即使没有按键或新图像，断流也应让预览退出 READY 状态。
                try:
                    now_ns = sync.now(time.monotonic_ns())
                    check_fresh(sync.latest, now_ns)
                    if any(not -100 * MS <= now_ns - stamp(eye.msg) <= 2500 * MS for eye in shown.eyes):
                        raise ValueError("当前显示帧已过期，请等待新画面")
                except ValueError as error:
                    reason, redraw = str(error), True
                    print(reason)
            if requested:
                if writing or reason:
                    print(f"未保存，{'上一对仍在写入' if writing else reason}")
                else:
                    writing = pool.submit(save_pair, shown, args.root, args.split, board, saved)
                    redraw = True
            if pending and pending.done():
                done, pending = pending, None
                try:
                    pair = done.result()
                except (ValueError, cv.error) as error:
                    if args.check:
                        raise
                    shown, reason = None, str(error)
                    print(f"图像无效，{reason}")
                    if preview:
                        cv.imshow(WINDOW, _preview(None, reason, args.split, saved))
                    continue
                if args.check:
                    _report(pair, sync, (now - submitted) * 1000, pair.reason)
                    if pair.reason:
                        print("已收到同步图像，棋盘检查未通过。请调整棋盘位置或对焦后重试。")
                    else:
                        print("同步与单对棋盘检查通过。正式采集时请保持棋盘静止，等待连续两次检测通过。")
                    return
                status = motion_reason(pair, shown, board)
                if status != reason or now >= next_report:
                    _report(pair, sync, (now - submitted) * 1000, status)
                    if not preview:
                        print(pose_guide.format_prompt(args.split, saved))
                    next_report = now + 2
                reason, shown = status, pair
                redraw = True
            if preview and redraw:
                cv.imshow(WINDOW, _preview(shown, "正在保存图像对" if writing else reason, args.split, saved))
            if pending is None and sync.latest is not last and now >= next_analysis:
                last = sync.latest
                try:
                    check_fresh(last, sync.now(time.monotonic_ns()))
                except ValueError as error:
                    reason = str(error)
                    continue
                submitted = now
                next_analysis = now + .15
                pending = pool.submit(analyze, last, board)
        if writing:
            _save_result(writing, args.split, saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"), help="数据根目录")
    parser.add_argument("--board", type=Path, default=DEFAULT_BOARD, help="普通棋盘格配置")
    parser.add_argument("--split", choices=SPLITS, default="train", help="训练集或独立验证集")
    parser.add_argument("--no-preview", action="store_true", help="不打开窗口，终端回车保存")
    parser.add_argument("--check", action="store_true", help="只检查一对图像，无窗口且不保存")
    parser.add_argument("--max-skew-ms", type=float, default=5., help="最大时间差，默认 5 ms，范围 0–10")
    args = parser.parse_args()
    if not 0 <= args.max_skew_ms <= 10:
        parser.error("--max-skew-ms 应在 0–10 ms 内")
    preview = not args.no_preview and not args.check
    if preview and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        parser.error("未检测到图形桌面，请加 --no-preview")
    try:
        board = target.load_board(args.board)
        if board["type"] != "chessboard":
            parser.error("头部双目采集需要普通棋盘格")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    try:
        import rclpy
    except ImportError as error:
        parser.error(f"需要 ROS 2，请先加载 ROS 2 环境。{error}")
    cv.setNumThreads(min(cv.getNumThreads(), 4))
    rclpy.init(args=[])
    node = rclpy.create_node("r1pro_calib_stereo", enable_rosout=False)
    try:
        capture(node, args, board)
    except (ValueError, OSError, cv.error) as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        pass
    finally:
        if preview:
            cv.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
