"""GP200 四路外参验收引导。只绘制当前相机，保留完整视野和原图点击坐标。"""
import cv2 as cv
import numpy as np

import pose_guide
from target import min_corners, origin_choices


WINDOW = "GP200 | R1 Pro | Rigid + Joint"
SITES = {"left": "左侧", "center": "中央", "right": "右侧"}
CAMERAS = {"head": "头部左目", "head_right": "头部右目", "left": "左腕 RGB", "right": "右腕 RGB"}
LIMIT = {"head": 3, "head_right": 3, "left": 5, "right": 5}
WIDTH, HEIGHT = 1280, 760
TOP, VIEW_WIDTH, VIEW_HEIGHT = 60, 960, 540


def progress(site, counts):
    """已走过的每个板位都已采满，当前板位按落盘数量累计。"""
    quota = sum(LIMIT.values())
    saved = sum(counts.get(key, 0) for key in LIMIT)
    return tuple(SITES).index(site) * quota + saved, len(SITES) * quota


def _viewport(frame):
    h, w = frame.image.shape[:2]
    scale = min(VIEW_WIDTH/w, VIEW_HEIGHT/h)
    width, height = round(w*scale), round(h*scale)
    return (VIEW_WIDTH-width)//2, TOP+(VIEW_HEIGHT-height)//2, width, height, scale


def point(frame, x, y):
    """恢复原始像素中心坐标。点击状态栏、留白或未收到图像时返回 None。"""
    if frame is None:
        return None
    x0, y0, w, h, scale = _viewport(frame)
    if x0 <= x < x0+w and y0 <= y < y0+h:
        uv = [(x-x0+.5)/scale-.5, (y-y0+.5)/scale-.5]
        return np.clip(uv, 0, np.array(frame.image.shape[1::-1])-1).tolist()
    return None


def _count(frame):
    if frame is None or not np.isfinite(frame.points).all():
        return 0
    return len(frame.points)


def _pixels(uv, scale):
    return np.rint((uv+.5)*scale-.5).astype(int)


def _rings(frame, board, scale):
    """显示和命中测试必须共用同一个取整结果，特别是头部小格子的边界。"""
    uv = origin_choices(frame.points, board)
    return uv, _pixels(uv, scale), 6 if scale < 1 else 8


def origin_point(frame, board, x, y):
    """仅点击黄圈内时返回该候选角点的原图亚像素坐标。"""
    if point(frame, x, y) is None or _count(frame) != min_corners(board):
        return None
    x0, y0, _, _, scale = _viewport(frame)
    uv, centers, radius = _rings(frame, board, scale)
    distances = np.linalg.norm(centers-[x-x0, y-y0], axis=1)
    i = int(np.argmin(distances))
    return uv[i].tolist() if distances[i] <= radius else None


def _overlay(view, frame, board):
    x, y, w, h, scale = _viewport(frame)
    image = view[y:y+h, x:x+w]
    mode = cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR
    cv.resize(frame.image, (w, h), dst=image, interpolation=mode)
    if not _count(frame):
        return
    pixels = _pixels(frame.points, scale)
    radius = 1 if scale < 1 else 2
    for p in pixels:
        cv.circle(image, tuple(p), radius+1, (25, 33, 20), -1, cv.LINE_AA)
        cv.circle(image, tuple(p), radius, (119, 244, 70), -1, cv.LINE_AA)
    if len(pixels) == min_corners(board):
        _, centers, ring = _rings(frame, board, scale)
        for p in centers:
            cv.circle(image, tuple(p), ring, (0, 0, 0), 4, cv.LINE_AA)
            cv.circle(image, tuple(p), ring, (29, 242, 255), 2, cv.LINE_AA)


def _value(number, fmt=".2f", suffix=" ms"):
    return "--" if number is None else format(number, fmt)+suffix


def _chinese(s, saved, total, reason):
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", (WIDTH, HEIGHT), "#101B29")
    draw = ImageDraw.Draw(canvas)
    white, muted, blue = "#F5F9FF", "#B9CCDF", "#88D0FF"
    green, gold, line = "#73E8BE", "#FFCA71", "#384F67"
    frame, camera, site = s["frame"], s["camera"], s["site"]
    counts, confirm = s["counts"], s["confirm"]

    def text(x, y, msg, size=18, ink=white, anchor="lm"):
        draw.text((x, y), msg, font=pose_guide._font(pose_guide.FONT_PATH, size),
                  fill=ink, anchor=anchor)

    def wrap(x, y, msg, width, rows, size, ink):
        # 诊断可能包含完整话题或异常信息，限制行数并保留按键提示区。
        msg = " ".join(msg.split())
        font = pose_guide._font(pose_guide.FONT_PATH, size)
        for i in range(rows):
            if not msg:
                break
            n = min(len(msg), width//size)
            while n < len(msg) and font.getlength(msg[:n+1]) <= width:
                n += 1
            if n < len(msg) and i < rows-1:
                if len(msg)-n < 4:
                    n = len(msg)-4
                if msg[n] in "，。；、！？）":
                    n -= 1
            row = msg[:n-1]+"…" if i == rows-1 and n < len(msg) else msg[:n]
            text(x, y+i*(size+7), row, size, ink)
            msg = msg[n:].lstrip()

    # 顶栏为总进度，右侧为当前板位内的四路采集顺序。
    text(22, 29, "GP200", 23, blue)
    text(118, 29, "四路外参验收", 23)
    draw.line((438, 30, 780, 30), fill=line, width=2)
    for i, (key, name) in enumerate(SITES.items()):
        x = 363+i*187
        completed = i < tuple(SITES).index(site)
        ink = blue if key == site else green if completed else muted
        bg = "#223F58" if key == site else "#182D3C" if completed else "#192838"
        draw.rounded_rectangle((x, 12, x+137, 48), radius=18, fill=bg,
                               outline=ink if key == site else None)
        text(x+68, 29, f"{i+1}   {name}板位", 17, ink, "mm")
    text(983, 29, "累计已存", 17, muted)
    text(1255, 29, f"{saved} / {total} 张", 23, white, "rm")
    draw.rectangle((0, 57, WIDTH-1, 59), fill=line)
    if saved:
        draw.rectangle((0, 57, round(WIDTH*saved/total)-1, 59), fill=green)
    draw.rectangle((0, TOP, VIEW_WIDTH-1, 599), fill="#08131F")
    draw.rectangle((960, TOP, WIDTH-1, 599), fill="#162638")
    text(984, 93, "当前板位", 20)
    text(1255, 93, f"{sum(counts.values())} / {sum(LIMIT.values())} 张", 18, blue, "rm")
    for i, (key, name) in enumerate(CAMERAS.items()):
        n, limit, y = counts.get(key, 0), LIMIT[key], 147+i*52
        ink = green if n == limit else blue if key == camera else muted
        if key == camera:
            draw.rounded_rectangle((972, y-23, 1267, y+23), radius=6, fill="#25435B")
            draw.rounded_rectangle((972, y-18, 975, y+18), radius=1, fill=blue)
        text(985, y-1, name, 18, ink)
        for j in range(limit):
            x = 1090+j*20
            draw.ellipse((x, y-5, x+10, y+5), fill=ink if j < n else None, outline=ink)
        text(1255, y-1, f"{n} / {limit}", 18, ink, "rm")

    draw.line((984, 342, 1255, 342), fill=line)
    text(984, 375, "实时检测", 20)
    if frame is not None:
        h, w = frame.image.shape[:2]
        text(1255, 375, f"{w} × {h}", 17, muted, "rm")
    count = _count(frame)
    needed = min_corners(s["board"])
    metrics = [
        ("内角点", f"{count} / {needed}", green if count == needed else gold),
        ("清晰度", _value(s["sharpness"], ".0f", ""), white),
        ("图像与躯干时差", _value(s["torso_ms"]), white),
        ("图像与手臂时差", _value(s["arm_ms"]) if camera in ("left", "right") else "无需手臂", white),
    ]
    for i, (name, value, ink) in enumerate(metrics):
        text(984, 425+i*43, name, 17, muted)
        text(1255, 425+i*43, value, 19, ink, "rm")
    if frame is None:
        text(480, 266, "等待" + CAMERAS[camera] + "图像", 28, white, "mm")
        text(480, 326, s["topic"], 19, blue, "mm")
        text(480, 381, "请检查相机话题、ROS 2 环境和网络连接", 18, muted, "mm")

    # 把摆放动作、当前状态、操作键分开，确保反馈跳动时引导始终留在原位。
    draw.line((0, 600, WIDTH-1, 600), fill=line)
    draw.line((824, 618, 824, 742), fill=line)
    limit = LIMIT[camera]
    number = min(counts.get(camera, 0)+1, limit)
    text(22, 628, f"{SITES[site]}板位    /    {CAMERAS[camera]}    /    第 {number} 张，共 {limit} 张", 18, blue)
    instruction_size = max(17, min(25, 781//max(1, len(s["instruction"]))))
    wrap(22, 671, s["instruction"], 781, 1, instruction_size, white)
    wrap(22, 711, s["tip"], 781, 2, 17, muted)
    if confirm:
        status, accent = "确认板位", blue
    elif reason:
        status, accent = "WAIT   暂不可保存", gold
    else:
        status, accent = "READY   可保存", green
    draw.ellipse((848, 622, 860, 634), fill=accent)
    text(874, 627, status, 21, accent)
    hint = "确认板位、底盘和躯干已固定。" if confirm else "四路都选白边标记旁的同一个内角点。"
    wrap(848, 666, reason or hint, 408, 2, 17, muted)
    if confirm:
        draw.rounded_rectangle((848, 716, 917, 746), radius=5, fill="#2A4057")
        text(882, 730, "Enter", 17, white, "mm")
        text(930, 730, "确认板位并继续", 17)
    else:
        draw.ellipse((848, 724, 862, 738), outline="#FFEE42", width=3)
        text(876, 730, "就绪后点击黄圈中心保存", 17)
    draw.rounded_rectangle((1156, 716, 1196, 746), radius=5, fill="#2A4057")
    text(1176, 730, "Q", 17, white, "mm")
    text(1208, 730, "暂停", 17, muted)
    return cv.cvtColor(np.asarray(canvas), cv.COLOR_RGB2BGR)


def _english(s, saved, total, reason):
    """系统缺 Pillow 或中文字体时仍可看画面并点击原点。"""
    view = np.full((HEIGHT, WIDTH, 3), (41, 27, 16), np.uint8)

    def text(x, y, value):
        cv.putText(view, value, (x, y), cv.FONT_HERSHEY_SIMPLEX, .62, (255, 232, 198), 1, cv.LINE_AA)

    frame = s["frame"]
    text(22, 39, f"GP200   {s['site'].upper()}   {s['camera'].upper()}   {saved}/{total} saved")
    if frame is None:
        text(100, 311, "Waiting for image")
        text(100, 347, s["topic"])
    for i, (key, limit) in enumerate(LIMIT.items()):
        text(983, 107+i*52, f"{key.upper()}   {s['counts'].get(key, 0)} / {limit}")
    text(983, 363, f"Corners   {_count(frame)} / 88")
    text(983, 415, "Sharpness   "+_value(s["sharpness"], ".0f", ""))
    text(983, 467, "Torso gap   "+_value(s["torso_ms"]))
    text(983, 519, "Arm gap   "+_value(s["arm_ms"]))
    status = "ENTER to confirm board position" if s["confirm"] else "WAIT" if reason else "READY"
    text(22, 641, status+"      Q to pause")
    text(22, 685, "Keep the board, base and torso fixed. Click the same marked corner when ready.")
    text(22, 730, "Check the terminal for instructions.")
    return view


def render(state):
    """返回 1280×760 BGR 预览，不修改原图或角点。"""
    frame = state["frame"]
    saved, total = progress(state["site"], state["counts"])
    reason = state["reason"]
    if frame is None and not reason:
        reason = "等待图像"
    elif _count(frame) != min_corners(state["board"]) and not reason:
        reason = "请让 GP200 棋盘完整入镜。"
    try:
        view = _chinese(state, saved, total, reason)
    except (ImportError, OSError):
        view = _english(state, saved, total, reason)
    if frame is not None:
        _overlay(view, frame, state["board"])
    return view
