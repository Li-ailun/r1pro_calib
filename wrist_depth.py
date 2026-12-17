#!/usr/bin/env python3
"""只读采集腕部 RGB 和已对齐的深度，离线用 GP200 核对光轴 Z 和外缘位置。"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
import json
import os
from pathlib import Path
import select
import sys
import time

import cv2 as cv
import numpy as np

import capture as rgb
import depth_guide
import target
from vision import View, read_sample
from workflow import GP200 as BOARD


TOPICS = {s: f"/hdas/camera_wrist_{s}/aligned_depth_to_color/image_raw" for s in ("left", "right")}
SKEW_NS = 20 * rgb.MS
DTYPES = {"16UC1": np.dtype("uint16"), "32FC1": np.dtype("float32")}


def unit(encoding, scale):
    if encoding not in DTYPES:
        raise ValueError(f"深度编码 {encoding!r} 不支持，仅支持 16UC1 和 32FC1")
    if scale is None:
        return .001 if encoding == "16UC1" else 1.
    if not np.isfinite(scale) or scale <= 0 or (encoding == "32FC1" and scale != 1.):
        raise ValueError("深度比例必须为正有限数，32FC1 的单位必须为米")
    return float(scale)


def decode_depth(msg):
    unit(msg.encoding, None)
    dtype = DTYPES[msg.encoding]
    if msg.step < msg.width*dtype.itemsize or memoryview(msg.data).nbytes != msg.step*msg.height:
        raise ValueError("深度图 step 或长度异常")
    raw = np.ndarray((msg.height, msg.width), dtype.newbyteorder(">" if msg.is_bigendian else "<"),
                     buffer=msg.data, strides=(msg.step, dtype.itemsize))
    return raw.astype(dtype)


def match(colors, depths, now):
    def fresh(msg):
        t = rgb.stamp(msg)
        return 0 <= msg.header.stamp.nanosec < 10**9 and t > 0 and -100*rgb.MS <= now-t <= 750*rgb.MS

    if not colors or not depths:
        raise ValueError("请检查两个话题是否均在发布，深度需为已对齐的 sensor_msgs/Image")
    available = [d for d in depths if fresh(d)]
    for color in reversed(colors):
        if fresh(color) and available:
            depth = min(available, key=lambda d: abs(rgb.stamp(d)-rgb.stamp(color)))
            if abs(rgb.stamp(depth)-rgb.stamp(color)) <= SKEW_NS:
                return color, depth
    raise ValueError("无新鲜同步帧，请检查两路是否停流，RGB 和深度原始时间戳之差须 ≤20 ms")


def check_topics(side, color, depth):
    other = "right" if side == "left" else "left"
    if not color or color in rgb.HEAD_TOPICS.values() or f"wrist_{other}" in color or color == depth:
        raise ValueError("请使用同侧手腕的 RGB 压缩图像话题")
    if not depth or f"wrist_{other}" in depth or depth.endswith(("/depth/image_raw", "/depth/image_rect_raw")):
        raise ValueError("请使用同侧已对齐至 RGB 的深度话题")


def check_pair(side, meta, image, depth):
    rgb.check_size(side, image)
    if depth.shape != image.shape[:2] or list(image.shape[1::-1]) != [meta["width"], meta["height"]]:
        raise ValueError("RGB 或深度尺寸不匹配，必须使用同侧 640×480 彩色像素网格")
    check_topics(side, meta["topic"], meta["depth_topic"])
    other = "right" if side == "left" else "left"
    frame = meta["frame_id"].lstrip("/")
    if not frame or frame != meta["depth_frame_id"].lstrip("/") or f"wrist_{other}" in frame:
        raise ValueError("RGB 和对齐深度的 frame_id 必须非空且指向同侧同一光学系")
    a, b = meta["stamp_ns"], meta["depth_stamp_ns"]
    if type(a) is not int or type(b) is not int or min(a, b) <= 0 or abs(a-b) > SKEW_NS:
        raise ValueError("时间戳无效或两帧相差超过 20 ms")
    scale = unit(meta["depth_encoding"], meta["depth_scale_m"])
    if depth.dtype != DTYPES[meta["depth_encoding"]] or scale != meta["depth_scale_m"]:
        raise ValueError("深度数据类型或单位与采集记录不同")


def prepare(color, depth, side, topic, scale, color_topic=None):
    if "compresseddepth" in color.format.lower():
        raise ValueError("彩色话题收到 compressedDepth，请核对图像流")
    image, raw = rgb.decode(color), decode_depth(depth)
    meta = dict(topic=color_topic or rgb.IMAGES[side], frame_id=color.header.frame_id, stamp_ns=rgb.stamp(color),
                width=image.shape[1], height=image.shape[0], depth_topic=topic,
                depth_frame_id=depth.header.frame_id, depth_stamp_ns=rgb.stamp(depth),
                depth_encoding=depth.encoding, depth_scale_m=unit(depth.encoding, scale))
    check_pair(side, meta, image, raw)
    return image, raw, meta


class Sources:
    """续拍、实时采集和离线核验使用相同的相机来源及时间戳检查。"""
    def __init__(self, side, intr):
        if intr.get("camera", side) != side:
            raise ValueError("内参相机与指定侧不匹配")
        self.side, self.color, self.depth = side, intr.get("source"), None
        self.colors = set(intr.get("sample_stamps_ns", [])).union(intr.get("validation_stamps_ns", []))
        self.depths = set()

    def check(self, meta):
        if meta.get("camera", self.side) != self.side or meta.get("stage", "depth") != "depth":
            raise ValueError("采集相机或阶段不符")
        color = dict(topic=meta["topic"], frame_id=meta["frame_id"], size=[meta["width"], meta["height"]])
        if self.color and self.color != color:
            raise ValueError("与 RGB 内参或已有采集的来源不一致，请核对话题和 frame_id")
        depth = {k: meta[k] for k in ("depth_topic", "depth_frame_id", "depth_encoding", "depth_scale_m")}
        if self.depth and self.depth != depth:
            raise ValueError("深度话题、坐标系、编码或单位发生变化，请分组验证")
        if meta["stamp_ns"] in self.colors or meta["depth_stamp_ns"] in self.depths:
            raise ValueError("混入了内参样本或重复帧，请等待新的同步图像")
        return color, depth

    def record(self, meta):
        self.color, self.depth = self.check(meta)
        self.colors.add(meta["stamp_ns"])
        self.depths.add(meta["depth_stamp_ns"])


def samples(folder, board, sources):
    files = {ext: {p.stem for p in folder.glob("*"+ext)} for ext in (".png", ".npy", ".json")}
    if not files[".png"] == files[".npy"] == files[".json"]:
        names = set.union(*files.values()) - set.intersection(*files.values())
        raise ValueError(f"{folder} 中的样本 {sorted(names)} 不完整，请检查或移出同名 PNG、NPY、JSON 后续拍")
    for stem in sorted(files[".png"], key=lambda s: (len(s), s)):
        path = folder / (stem+".png")
        try:
            image, meta = read_sample(path, board)
            raw = np.load(path.with_suffix(".npy"), allow_pickle=False)
            check_pair(sources.side, meta, image, raw)
            sources.check(meta)
            xyz, uv = target.detect(image, board)
            if len(uv) != target.min_corners(board):
                raise ValueError("未检测到完整 GP200")
        except (ValueError, KeyError, EOFError) as exc:
            raise ValueError(f"{path}  {exc}") from exc
        yield View(path.name, xyz, uv, meta), raw


def batch(args):
    return "depth_recheck" if getattr(args, "recheck", False) else "depth"


def depth_guides(args, board):
    counts = dict.fromkeys(TOPICS, 0)
    guides = {}
    for side in TOPICS:
        path = args.out / f"{side}.json"
        recheck = batch(args) == "depth_recheck"
        intr = json.loads(path.read_text(encoding="utf8")) if recheck or path.exists() else {}
        evaluator = None
        if recheck:
            import lens
            lens.validate_model(intr, [640, 480])
            evaluator = partial(measure, intr=intr, centered=True, partial_edges=True)
        sources = Sources(side, intr)
        guide = guides[side] = depth_guide.Guide(side, board, counts, sources, evaluator)
        folder = args.root / batch(args) / side
        for view, _ in samples(folder, board, sources):
            meta = view.meta
            if meta["depth_topic"] != TOPICS[side] or meta["depth_scale_m"] != unit(meta["depth_encoding"], args.depth_scale):
                raise ValueError(f"{folder} 已有数据与当前深度话题或单位不同，请核对 --root 和 --depth-scale")
            pose = meta.get("pose_guide", {})
            if recheck and (guide.complete or pose.get("number") != counts[side]+1
                            or pose.get("total") != guide.total):
                raise ValueError(f"{folder} 中的补拍记录顺序或数量异常，请核对 {view.name}")
            guide.record(meta, view.uv)
    return guides


def diagnostics(colors, depths, now, scale):
    """独立解码仍在更新的一路，仅供查看，禁止将非同步画面送入保存路径。"""
    fields, warnings = {}, []
    for label, queue in (("RGB", colors), ("对齐深度", depths)):
        if not queue:
            warnings.append(f"未收到{label}，请核对话题")
            continue
        msg = queue[-1]
        if now - rgb.stamp(msg) > 750*rgb.MS:
            warnings.append(f"{label}停流")
            continue
        try:
            if queue is colors:
                image = rgb.decode(msg)
                if image.shape[:2] != (480, 640):
                    raise ValueError("腕部 RGB 必须为 640×480")
                fields["image"] = image
            else:
                raw = decode_depth(msg)
                if raw.shape != (480, 640):
                    raise ValueError("对齐深度必须为 640×480")
                fields["z"] = raw.astype(float)*unit(msg.encoding, scale)
        except (ValueError, cv.error) as exc:
            warnings.append(str(exc))
    if not warnings:
        dt = abs(rgb.stamp(colors[-1])-rgb.stamp(depths[-1]))/rgb.MS
        fields["delta_ms"] = dt
        if dt > 20:
            warnings.append(f"最新两帧相差 {dt:.1f} ms，等待时间差 ≤20 ms 的同步对")
    return fields, "，".join(warnings)


def save(folder, board, image, raw, meta, *, guide=None):
    path = folder / f"{meta['stamp_ns']}.png"
    if any(path.with_suffix(ext).exists() for ext in (".png", ".json", ".npy")):
        raise ValueError("已保存过本帧")
    # 相邻 RGB 帧可能都满足同一深度帧的时间窗口，续采时也不能复用该深度帧。
    for item in folder.glob("*.json"):
        if json.loads(item.read_text(encoding="utf8"))["depth_stamp_ns"] == meta["depth_stamp_ns"]:
            raise ValueError(f"深度帧已用于 {item.name}，请等待下一对同步图像")
    extra = guide.metadata(meta) if guide else {}
    if not guide and len(target.detect(image, board)[1]) != target.min_corners(board):
        raise ValueError("未识别完整 GP200 内角点阵列")
    ok, png = cv.imencode(".png", image)
    if not ok:
        raise OSError(f"无法写入 {path}")
    record = json.dumps(dict(meta, board=board, **extra), ensure_ascii=False, allow_nan=False, indent=2)
    # 只清理由本次独占创建的文件。PNG 最后写入，三件套全部成功才推进进度。
    with ExitStack() as rollback:
        for ext in (".npy", ".json", ".png"):
            dest = path.with_suffix(ext)
            with dest.open("xb") as stream:
                rollback.callback(dest.unlink, missing_ok=True)
                if ext == ".npy":
                    np.save(stream, raw, allow_pickle=False)
                elif ext == ".json":
                    stream.write((record+"\n").encode("utf8"))
                else:
                    stream.write(png.tobytes())
        rollback.pop_all()
    if guide:
        guide.record(meta, guide.fields["points"])
    dt = abs(meta["stamp_ns"]-meta["depth_stamp_ns"])/rgb.MS
    print(f"已保存 {path.stem}  Δt={dt:.2f} ms  {meta['depth_encoding']}  {meta['depth_scale_m']} m/单位")


WINDOW = "GP200 | Wrist RGB + aligned depth"


def capture(node, args, board):
    if args.side != "wrists":
        return capture_side(node, args, board, args.side)
    recheck = batch(args) == "depth_recheck"
    if recheck:
        print("GP200 居中图案补拍，每腕 5 对。绿边可定位，黄边有轮廓，右图白点是远背景起点。")
    guides = depth_guides(args, board)
    for side, guide in guides.items():
        print(guide.prompt(), flush=True)
        if not guide.complete and not capture_side(node, args, board, side, guide):
            print("采集已暂停，重新执行同一命令可继续。")
            return
    if recheck:
        print("两腕各补拍 5 对，正在用本轮原图验证…", flush=True)
        return write_reports(args, board)
    print("两腕深度采集完成。离线运行 python3 wrist_depth.py verify wrists，"
          "确认 GP200 图案居中后可追加 --centered-gp200 测外缘。")


def capture_side(node, args, board, side, guide=None):
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, Image

    topic = args.depth_topic or TOPICS[side]
    color_topic = args.topic or rgb.IMAGES[side]
    check_topics(side, color_topic, topic)
    folder = args.root / batch(args) / side
    folder.mkdir(parents=True, exist_ok=True)
    colors, depths = deque(maxlen=10), deque(maxlen=10)
    clocks, subscriptions = [], []

    def subscribe(cls, name, queue):
        clock = rgb.StreamClock()
        clocks.append(clock)

        def receive(msg):
            if clock.observe(msg, time.monotonic_ns()):
                if not queue:
                    fmt = msg.encoding if hasattr(msg, "encoding") else msg.format
                    print(f"收到 {name}  frame_id={msg.header.frame_id!r}  {fmt}")
                queue.append(msg)

        subscriptions.append(node.create_subscription(cls, name, receive, qos_profile_sensor_data))

    print(f"RGB {color_topic}\n对齐深度 {topic}\n保存到 {folder}")
    print(f"16UC1 每单位 {unit('16UC1', args.depth_scale)} m，32FC1 为米。"
          "相机和板停稳后回车或预览按空格保存，Q 退出。")
    try:
        subscribe(CompressedImage, color_topic, colors)
        subscribe(Image, topic, depths)
        if guide and guide.evaluator:
            from sensor_msgs.msg import CameraInfo

            # 只记录实收的参数快照及其原始戳。没有 CameraInfo 时仍正常采图。
            def remember(channel, name, msg):
                values = [*msg.k, *msg.d, *msg.p]
                if not np.isfinite(values).all():
                    return
                record = dict(topic=name, frame_id=msg.header.frame_id, stamp_ns=rgb.stamp(msg),
                              size=[msg.width, msg.height], distortion_model=msg.distortion_model,
                              k=list(msg.k), d=list(msg.d), p=list(msg.p))
                if channel not in guide.camera_info:
                    print(f"收到 {name}  {msg.width}×{msg.height}  fx={msg.k[0]:.2f}  fy={msg.k[4]:.2f}")
                guide.camera_info[channel] = record

            for channel in ("color", "aligned_depth_to_color"):
                name = f"/hdas/camera_wrist_{side}/{channel}/camera_info"
                subscriptions.append(node.create_subscription(
                    CameraInfo, name, partial(remember, channel, name), qos_profile_sensor_data))
        if guide and args.preview:
            cv.namedWindow(WINDOW)
            cv.imshow(WINDOW, guide.preview())
        with ThreadPoolExecutor(max_workers=1) as worker:
            run_stage(node, args, board, side, folder, colors, depths, clocks, worker, guide)
    finally:
        for sub in subscriptions:
            if sub is not None:
                node.destroy_subscription(sub)
    return guide is not None and guide.complete


def run_stage(node, args, board, side, folder, colors, depths, clocks, worker, guide):
    import rclpy
    shown = pending = last_color = None
    next_preview = next_warning = next_stats = 0
    read_stdin = True
    last_reason = None

    def display():
        nonlocal last_reason
        if args.preview:
            cv.imshow(WINDOW, guide.preview())
        status = "WAIT  " + guide.reason if guide.reason else "READY  停稳后按空格或回车保存"
        if not guide.reason and "edge" in guide.fields:
            edge = guide.fields["edge"]
            status += (f"  轮廓 {len(edge.get('visible_edges', []))}/4，可定位 {len(edge['used_edges'])}/4，"
                       + ("可估算二维偏移" if edge["status"] != "indeterminate" else edge["reason"]))
        if status != last_reason:
            print(status, flush=True)
            last_reason = status

    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=.01)
        key = cv.waitKey(1) if args.preview else -1
        if key in (27, ord("q"), ord("Q")):
            break
        requested = key in (10, 13, ord(" "))
        if read_stdin and select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline()
            if line.strip().lower() == "q" or (not line and not args.preview):
                break
            read_stdin = bool(line)
            requested |= bool(line) and not line.strip()
        now = time.monotonic()
        # 用接收时间检测停流，始终用两个原始消息戳配对，不依赖 Orin 和 PC 时钟同步。
        local_ns = time.monotonic_ns()
        ns = max(clock.now(local_ns) for clock in clocks)
        if guide and now >= next_stats and len(colors) > 1 and len(depths) > 1:
            rates = [(len(q)-1)*1e9/(rgb.stamp(q[-1])-rgb.stamp(q[0])) for q in (colors, depths)]
            rates = [rate if local_ns - clock.received_ns <= 750*rgb.MS else 0.
                     for rate, clock in zip(rates, clocks)]
            print(f"最近消息戳估算帧率   RGB {rates[0]:.1f} Hz    深度 {rates[1]:.1f} Hz")
            next_stats = now + 10
        try:
            if requested and (args.preview or guide):
                if shown is None or (guide and guide.reason):
                    raise ValueError(guide.reason if guide else "尚无同步预览帧")
                match([shown[0]], [shown[1]], ns)
                save(folder, board, *shown[2], guide=guide)
                shown = None
                if guide:
                    print(guide.prompt(), flush=True)
                    if guide.complete:
                        break
                    display()
                continue
            # 耗时的角点检测最多保留一个任务。结果返回时再次检查图像是否已过期。
            if pending is not None:
                if not pending[0].done():
                    continue
                (job, a, b, pair), pending = pending, None
                fields = job.result()
                match([a], [b], ns)
                guide.observe(pair, fields)
                display()
                shown = a, b, pair
            if not requested and (not (args.preview or guide) or now < next_preview):
                continue
            next_preview = now + .13
            a, b = match(colors, depths, ns)
            if guide and a is last_color:
                continue
            pair = prepare(a, b, side, args.depth_topic or TOPICS[side], args.depth_scale, args.topic)
            if guide:
                if guide.camera_info:
                    pair[2]["observed_camera_info"] = guide.camera_info.copy()
                last_color = a
                pending = worker.submit(depth_guide.analyze, pair, board, guide.evaluator), a, b, pair
            elif requested:
                save(folder, board, *pair)
            else:
                image, raw, meta = pair
                z = np.nan_to_num(raw.astype(float)*meta["depth_scale_m"])
                preview = cv.applyColorMap((np.clip(z, 0, 2)*127).astype(np.uint8), cv.COLORMAP_TURBO)
                cv.imshow(side, np.hstack([image, preview]))
                shown = a, b, pair
        except (ValueError, cv.error) as exc:
            if requested or now >= next_warning:
                print(f"未保存，{exc}")
                next_warning = now + 2
            if guide and not requested:
                shown = None
                fields, problem = diagnostics(colors, depths, ns, args.depth_scale)
                guide.wait(problem or str(exc), fields)
                display()


def plane_z(uv, T, intr):
    """像素射线 (x, y, 1) 与 RGB 棋盘平面的交点 Z，单位米。"""
    import lens
    xy = lens._normalized(uv, np.asarray(intr["K"], float), np.asarray(intr["D"], float).ravel(), intr["model"])
    n = T[:3, 2]
    return (n @ T[:3, 3]) / (xy @ n[:2] + n[2])


def _transition(line, tolerance, max_gap):
    """从板内走向板外。两侧至少两个连续点，出现多个相互冲突的分界时放弃。"""
    fg = np.abs(line) <= tolerance
    bg = np.isfinite(line) & (line >= .050)
    starts = np.flatnonzero(fg[:-1] & fg[1:]) + 1
    ends = np.flatnonzero(bg[:-1] & bg[1:])
    if not starts.size or not ends.size:
        return None
    a, b = int(starts[-1]), int(ends[0])
    if not 1 <= b-a <= max_gap+1 or np.any(line[a+1:b] <= -tolerance):
        return None
    return a, b


def _cluster(hits, radius):
    if not hits:
        return []
    median = np.median([hit[1] for hit in hits])
    return [hit for hit in hits if abs(hit[1]-median) <= radius]


def _spread(hits):
    return len(hits) >= 8 and hits[-1][0]-hits[0][0] >= 10


def _visible_edges(profile, scan, p, normal):
    """区分深度轮廓、单边法向定位和同一平移能否解释多条边。"""
    result = dict(status="indeterminate", visible_edges=[], used_edges=[], support_by_edge=[],
                  strict_support_by_edge=[], contour_support_by_edge=[], depth_traces=[],
                  median_gap_by_edge_px=[], offset_by_edge_px=[], search_radius_px=profile.shape[-1]//2)
    offsets, axes, gaps = [], [], []
    for side, lines in enumerate(profile):
        contours, hits = [], []
        for i, line in enumerate(lines):
            # 可见性只要求在板面外能找到稳定远景。空洞内不虚构深度边界。
            broad = _transition(line, .030, 24)
            narrow = _transition(line, .015, 3)
            if narrow is None and broad is None:
                continue
            a, b = narrow or broad
            outward = normal[side, i]
            pixels = scan[side, i]
            far = pixels[b]
            contours.append((i, (far-p[side, i]) @ outward, b-a-1, far))
            if narrow is not None:
                midpoint = (pixels[a]+far)*.5
                strict = (b == a+1 and a >= 2 and b+2 < len(line)
                          and abs(line[a-2]) <= .015 and line[b+2] >= .050)
                hits.append((i, (midpoint-p[side, i]) @ outward, b-a-1, strict))
        # 宽过渡带只作轮廓提示。定位仍要求跳变集中，且覆盖扫描区的至少三分之一。
        contours = _cluster(contours, 8.)
        hits = _cluster(hits, 2.)
        localized = _spread(hits)
        visible = localized or _spread(contours)
        result["support_by_edge"].append(len(hits))
        result["strict_support_by_edge"].append(sum(int(h[3]) for h in hits))
        result["contour_support_by_edge"].append(len(contours))
        result["depth_traces"].append([h[3].tolist() for h in contours] if visible else [])
        result["median_gap_by_edge_px"].append(float(np.median([h[2] for h in contours])) if contours else None)
        result["offset_by_edge_px"].append(float(np.median([h[1] for h in hits])) if localized else None)
        if visible:
            result["visible_edges"].append(side)
        if localized:
            result["used_edges"].append(side)
            for i, offset, gap, _ in hits:
                axes.append(normal[side, i])
                offsets.append(offset)
                gaps.append(gap)
    used = result["used_edges"]
    if len({k % 2 for k in used}) < 2 or np.linalg.cond(axes) > 4:
        return dict(result, reason="缺少相邻的定位边，试着转动板或调整背景")
    shift = np.linalg.lstsq(axes, offsets, rcond=None)[0]
    residual = np.abs(np.asarray(axes) @ shift - offsets)
    result["residual_p90_px"] = float(np.percentile(residual, 90))
    if result["residual_p90_px"] > 2.5:
        return dict(result, reason="各边偏移无法用同一平移解释，已保留单边结果")
    full = min(result["strict_support_by_edge"]) >= 16
    return dict(result, status="measured" if full else "partial", shift_xy_px=shift.tolist(),
                max_gap_px=max(gaps), median_abs_px=float(np.median(np.abs(offsets))),
                p95_abs_px=float(np.percentile(np.abs(offsets), 95)))


def edge_alignment(z, T, intr, center, bias, *, partial_edges=False):
    """沿投影外缘的局部法线找板到远背景的跳变。空洞、多个跳变和弱边缘不计。"""
    import lens
    corners = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])*.100 + center
    result = dict(status="indeterminate", support_by_edge=[])
    if np.min(corners @ T[2, :3] + T[2, 3]) <= 0:
        return dict(result, reason="板边不在相机前方")
    # 每条边取中间 70%，避开四个角。相邻投影点给出局部切线，兼容非线性畸变。
    s = np.linspace(.15, .85, 33)
    lines = corners[:, None] + (np.roll(corners, -1, axis=0)-corners)[:, None]*s[None, :, None]
    uv = lens.project(lines.reshape(-1, 3), T, intr).reshape(4, -1, 2)
    tangent = uv[:, 2:] - uv[:, :-2]
    p = uv[:, 1:-1]
    normal = tangent[:, :, ::-1]*[1, -1]
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    normal *= np.sign(((p-uv.mean(axis=(0, 1)))*normal).sum(axis=2, keepdims=True))
    radius = 40 if partial_edges else 12
    scan = np.rint(p[:, :, None] + normal[:, :, None]*np.arange(-radius, radius+1)[:, None]).astype(int)
    h, w = z.shape
    # 扩大搜索时只截去越界点，避免整条靠近画面边缘的扫描线被丢弃。
    inside = ((scan >= 0) & (scan < [w, h])).all(axis=-1 if partial_edges else (2, 3))
    valid = scan[inside]
    profile = np.full(scan.shape[:-1], np.nan)
    if valid.size:
        expected = plane_z(valid.reshape(-1, 2), T, intr).reshape(valid.shape[:-1])
        profile[inside] = z[valid[..., 1], valid[..., 0]] - expected - bias
    if partial_edges:
        return _visible_edges(profile, scan, p, normal)
    # 要求跳变前后各三个连续有效像素。有限搜索范围不能证明全图配准。
    offsets, axes = [], []
    for side in range(4):
        before = len(offsets)
        for i, values in enumerate(profile[side]):
            fg = np.convolve((abs(values) <= .015).astype(int), np.ones(3), "valid") == 3
            bg = np.convolve((values >= .050).astype(int), np.ones(3), "valid") == 3
            hits = np.flatnonzero(fg[:-3] & bg[3:])
            if len(hits) == 1:
                j = hits[0] + 2
                midpoint = scan[side, i, j:j+2].mean(axis=0)
                axes.append(normal[side, i])
                offsets.append((midpoint - p[side, i]) @ axes[-1])
        result["support_by_edge"].append(len(offsets)-before)
    if min(result["support_by_edge"]) < 16 or np.linalg.cond(axes) > 5:
        return dict(result, reason="四边跳变支持不足或方向退化，请让板边完整入镜并与远背景分离")
    shift = np.linalg.lstsq(axes, offsets, rcond=None)[0]
    return dict(result, status="measured", shift_xy_px=shift.tolist(),
                median_abs_px=float(np.median(np.abs(offsets))), p95_abs_px=float(np.percentile(np.abs(offsets), 95)))


def measure(view, z, intr, centered, *, partial_edges=False):
    import lens
    T = lens.pose(view, intr)
    rms = lens.rms(lens.project(view.xyz, T, intr) - view.uv)
    y, x = depth_guide.roi(view.uv, z.shape)
    valid = np.isfinite(z) & (z > 0)
    z = np.where(valid, z, np.nan)
    ok = valid[y, x]
    result = dict(image=view.name, stamp_ns=view.meta["stamp_ns"], depth_stamp_ns=view.meta["depth_stamp_ns"],
                  pnp_rms_px=rms, roi_pixels=len(x), valid_pixels=int(ok.sum()),
                  valid_fraction=float(ok.mean()) if len(ok) else 0.,
                  median_bias_mm=None, median_abs_mm=None, p95_abs_mm=None,
                  alignment=dict(status="indeterminate", reason="未确认棋盘在 200×200 mm 外框中居中"))
    if ok.sum() < 64 or result["valid_fraction"] < .1:
        result["alignment"]["reason"] = "有效深度过少"
        return result
    expected = plane_z(np.column_stack([x[ok], y[ok]]), T, intr)
    delta = (z[y[ok], x[ok]] - expected)*1000
    result.update(median_expected_z_mm=float(np.median(expected)*1000), median_bias_mm=float(np.median(delta)),
                  median_abs_mm=float(np.median(abs(delta))), p95_abs_mm=float(np.percentile(abs(delta), 95)))
    if centered and rms > 1:
        result["alignment"]["reason"] = "RGB 重投影 RMS 超过 1 px，外缘位置不可靠"
    elif centered:
        result["alignment"] = edge_alignment(z, T, intr, view.xyz.mean(axis=0), result["median_bias_mm"]/1000,
                                             partial_edges=partial_edges)
    return result


def verify(folder, side, board, intr, centered, *, partial_edges=False):
    import lens
    sources = Sources(side, intr)
    lens.validate_model(intr, intr["source"]["size"])
    records = []
    for view, raw in samples(folder, board, sources):
        meta = view.meta
        sources.record(meta)
        sample = measure(view, raw.astype(float)*meta["depth_scale_m"], intr, centered, partial_edges=partial_edges)
        if partial_edges and "observed_camera_info" in meta:
            sample["observed_camera_info"] = meta["observed_camera_info"]
        records.append(sample)
        edge = sample["alignment"]
        shift = edge.get("shift_xy_px")
        alignment = f"偏移 ({shift[0]:+.2f}, {shift[1]:+.2f}) px" if shift else "不可判定，" + edge["reason"]
        if edge["status"] == "partial":
            alignment = f"按 {len(edge['used_edges'])} 条可见边粗估" + alignment
        if partial_edges and "visible_edges" in edge:
            offsets = " ".join("—" if v is None else f"{v:+.1f}" for v in edge["offset_by_edge_px"])
            alignment += (f"  轮廓 {len(edge['visible_edges'])}/4，可定位 {len(edge['used_edges'])}/4"
                          f"  各边法向偏移 [{offsets}] px")
        bias = sample["median_bias_mm"]
        plane = f"Z 中位偏差 {bias:+.2f} mm，绝对差 P95 {sample['p95_abs_mm']:.2f} mm" if bias is not None else "Z 不可判定"
        print(f"{view.name}  有效率 {sample['valid_fraction']:.1%}  {plane}  边缘{alignment}")
    if not records:
        raise ValueError(f"{folder} 中没有同步样本")
    biases = [s["median_bias_mm"] for s in records if s["median_bias_mm"] is not None]
    summary = dict(images=len(records), measured_z=len(biases),
                   measured_edges=sum(s["alignment"]["status"] == "measured" for s in records),
                   median_image_bias_mm=float(np.median(biases)) if biases else None)
    if partial_edges:
        summary["visible_sides"] = sum(len(s["alignment"].get("visible_edges", [])) for s in records)
        summary["localized_sides"] = sum(len(s["alignment"].get("used_edges", [])) for s in records)
        summary["partial_edges"] = sum(s["alignment"]["status"] == "partial" for s in records)
        summary["indeterminate_edges"] = len(records) - summary["measured_edges"] - summary["partial_edges"]
    return dict(camera=side, board=board, rgb={k: intr[k] for k in ("source", "K", "D", "model")},
                depth=sources.depth, centered_gp200=centered, summary=summary, samples=records,
                note="Z 偏差为实测减 RGB 板面预期，不能单独证明配准。边缘平移为深度相对 RGB，右下为正。")


def write_reports(args, board):
    name = batch(args)
    recheck = name == "depth_recheck"
    for side in TOPICS if args.side == "wrists" else [args.side]:
        intr = json.loads((args.out / f"{side}.json").read_text(encoding="utf8"))
        print(f"正在核验{depth_guide.NAMES[side]}…")
        result = verify(args.root/name/side, side, board, intr, recheck or args.centered_gp200,
                        partial_edges=recheck)
        path = args.out / f"{name}_{side}.json"
        if recheck:
            result["note"] += (" partial 是相邻边粗估。单边偏移沿外法线，正值向外，空值表示该边无法定位。"
                               "白点为远背景起点。CameraInfo 仅为实收快照，未替换内参。")
        path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf8")
        stats = result["summary"]
        line = f"共 {stats['images']} 对，Z 可测 {stats['measured_z']} 对，四边可测 {stats['measured_edges']} 对"
        if recheck:
            line += f"，可见边粗估 {stats['partial_edges']} 对，偏移不可判定 {stats['indeterminate_edges']} 对"
            line += f"。共看到 {stats['visible_sides']} 条轮廓，能定位 {stats['localized_sides']} 条"
        if stats["median_image_bias_mm"] is not None:
            line += f"，各图 Z 偏差中位数 {stats['median_image_bias_mm']:+.2f} mm"
        print(f"{line}。已写入 {path}。{result['note']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage in ("capture", "verify"):
        p = stages.add_parser(stage)
        p.add_argument("side", choices=[*TOPICS, "wrists"], help="wrists 先左腕后右腕，默认每腕 10 对，--recheck 每腕 5 对")
        p.add_argument("--root", type=Path, default=Path("data"))
        p.add_argument("--recheck", action="store_true",
                       help="使用独立补拍数据和居中 GP200，双腕各 5 对后自动验证，允许遮挡部分板边")
        p.add_argument("--out", type=Path, default=Path("results"), help="RGB 内参与深度验证报告目录")
        if stage == "capture":
            p.add_argument("--preview", action="store_true")
            p.add_argument("--topic", help="与同侧 RGB 内参采集一致的 CompressedImage 话题")
            p.add_argument("--depth-topic", help="仅限已对齐到同侧 RGB 的 sensor_msgs/Image")
            p.add_argument("--depth-scale", type=float, help="每单位米数，16UC1 默认 0.001，32FC1 固定 1")
        else:
            p.add_argument("--centered-gp200", action="store_true", help="确认棋盘在 200×200 mm 板上居中后测外缘")
    args = parser.parse_args()
    cv.setNumThreads(2)
    try:
        board = target.load_board(BOARD)
        if args.stage == "verify":
            return write_reports(args, board)
        if args.recheck and args.side != "wrists":
            parser.error("补拍请指定 capture wrists --recheck，程序按左、右顺序各采 5 对")
        if args.side == "wrists" and (args.topic or args.depth_topic):
            parser.error("双腕引导使用各自的默认话题，自定义话题请指定 left 或 right")
        if args.preview and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
            parser.error("未检测到图形桌面，请去掉 --preview")
        unit("16UC1", args.depth_scale)
        import rclpy
        rclpy.init(args=[])
        node = rclpy.create_node("r1pro_wrist_depth", enable_rosout=False)
        try:
            capture(node, args, board)
        except KeyboardInterrupt:
            pass
        finally:
            if args.preview:
                cv.destroyAllWindows()
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
    except (ImportError, OSError, ValueError, KeyError, TypeError, cv.error, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
