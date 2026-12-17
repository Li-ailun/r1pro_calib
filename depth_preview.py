"""GP200 彩色与对齐深度的并排预览。输入为原尺寸图像和以米为单位的 Z。"""
import cv2 as cv
import numpy as np

import pose_guide


def _depth(z):
    # 固定色标，不因背景或深度空洞变化而跳色。较近为暖色，较远为冷色。
    valid = np.isfinite(z) & (z > 0)
    index = (np.clip(1.2 - np.where(valid, z, 0.), 0., 1.) * 255).astype(np.uint8)
    colors = cv.applyColorMap(index, cv.COLORMAP_TURBO)
    colors[~valid] = 0
    return colors


def _outline(view, outline, edge):
    corners = np.rint(outline).astype(np.int32)
    if edge is None:
        cv.polylines(view, [corners], True, (15, 17, 19), 3, cv.LINE_AA)
        cv.polylines(view, [corners], True, (255, 255, 255), 1, cv.LINE_AA)
        return
    # 按投影四角的环序着色。板旋转时角点编号与画面的上下左右可能不同。
    for i, start in enumerate(corners):
        end = corners[(i + 1) % len(corners)]
        localized = i in edge["used_edges"]
        if localized or i in edge.get("visible_edges", ()):
            lines = [np.array([start, end])]
            color = (118, 249, 56) if localized else (49, 185, 255)
        else:
            # 只在画面内分段，避免板边投影越界时构造过多线段。
            visible, a, b = cv.clipLine((0, 0, view.shape[1], view.shape[0]), start, end)
            if not visible:
                continue
            segments = max(1, round(np.linalg.norm(np.subtract(a, b)) / 16))
            lines = np.rint(np.linspace(a, b, 2*segments+1)[:-1]).astype(np.int32).reshape(-1, 2, 2)
            color = (206, 195, 177)
        cv.polylines(view, lines, False, (15, 17, 19), 4, cv.LINE_AA)
        cv.polylines(view, lines, False, color, 2, cv.LINE_AA)


def _images(frame, image, z, points, outline, waiting, edge):
    corners = np.rint(points).astype(np.int32) if points is not None else []
    accent = (113, 202, 255) if waiting else (173, 255, 90)
    for x, label, pixels in ((0, "RGB", image), (640, "DEPTH", None if z is None else _depth(z))):
        view = frame[56:536, x:x+640]
        if pixels is None:
            view[:] = (56, 39, 24) if x else (49, 33, 20)
            cv.putText(view, f"{label}   WAIT", (187, 250), cv.FONT_HERSHEY_SIMPLEX, 1.1,
                       (200, 182, 159), 2, cv.LINE_AA)
            continue
        view[:] = pixels
        if outline is not None and len(outline) > 1 and np.isfinite(outline).all():
            _outline(view, outline, edge)
        for p in corners:
            cv.circle(view, tuple(p), 3, (15, 17, 19), 1, cv.LINE_AA)
            cv.circle(view, tuple(p), 2, accent, -1, cv.LINE_AA)
        # 白点独立来自深度扫描，不能画回 RGB 作为基准。
        if x and edge is not None:
            for trace in edge.get("depth_traces", ()):
                for sample in np.rint(trace).astype(np.int32):
                    cv.circle(view, tuple(sample), 2, (10, 12, 14), -1, cv.LINE_AA)
                    cv.circle(view, tuple(sample), 1, (255, 255, 255), -1, cv.LINE_AA)


def _chinese(side, counts, step, reason, values, edge):
    from PIL import Image, ImageDraw
    panel = Image.new("RGB", (1280, 240), "#101B29")
    draw = ImageDraw.Draw(panel)
    white, muted, blue = "#F5F9FF", "#B7C7DC", "#86CBFF"
    names = {"left": "左腕", "right": "右腕"}

    def text(x, y, line, size=18, color=white, anchor="lm"):
        draw.text((x, y), line, font=pose_guide._font(pose_guide.FONT_PATH, size), fill=color, anchor=anchor)

    text(22, 26, names[side] + " RGB", 24)
    text(154, 27, "GP200", 20, blue)
    for i, wrist in enumerate(names):
        x = 254 + 194*i
        color = blue if wrist == side else muted
        text(x, 20, names[wrist] + "已存", 16, color)
        text(x+167, 20, f"{counts[wrist]} / {step['total']} 对", 16, color, "rm")
        draw.rectangle((x, 39, x+167, 43), fill="#385069")
        if counts[wrist]:
            length = round(167 * min(1, counts[wrist] / step["total"]))
            draw.rectangle((x, 39, x+length, 43), fill=color)
    draw.line((640, 10, 640, 45), fill="#385069")
    text(663, 26, "对齐深度", 23)
    text(850, 27, "20 cm", 16, muted, "rm")
    gradient = _depth(np.linspace(.2, 1.2, 180)[None])
    panel.paste(Image.fromarray(gradient[:, :, ::-1]).resize((180, 12)), (864, 22))
    text(1058, 27, "120 cm", 16, muted)
    draw.rectangle((1160, 19, 1178, 37), fill="black", outline="#536781")
    text(1190, 27, "无深度", 16, muted)

    draw.rectangle((0, 56, 1279, 99), fill="#1B3046")
    labels = ("内角点", "清晰度", "时间差", "板内有效深度", "板内 Z 中位数")
    for x, label, value in zip((22, 231, 438, 663, 962), labels, values):
        text(x, 76, label, 17, muted)
        text(x+len(label)*17+14, 76, value, 19)

    draw.rounded_rectangle((22, 112, 170, 146), radius=6, fill=blue)
    text(96, 128, f"{names[side]}  {step['number']:02d}/{step['total']} 对", 19, "#102031", "mm")
    text(193, 128, f"第 {step['group']}/{step['groups']} 组    {step['title']}"
                   f"    组内 {step['index']}/{step['count']}", 19, blue)
    text(22, 169, step["instruction"], 27)
    text(22, 211, step["note"], 19, muted)

    draw.line((839, 113, 839, 226), fill="#385069", width=2)
    hint = "核对姿态，确认外框与背景分开后保存。"
    status = "#FFCA71" if reason else "#6AE5B4"
    if edge is not None:
        enough = edge["status"] in ("partial", "measured")
        if "visible_edges" in edge:
            text(677, 128, f"轮廓 {len(edge['visible_edges'])}/4", 19, "#FFCA71", "rm")
            text(812, 128, f"可定位 {len(edge['used_edges'])}/4", 19, "#6AE5B4", "rm")
        else:
            text(812, 128, f"可用边   {len(edge['used_edges'])} / 4", 19,
                 "#6AE5B4" if enough else "#FFCA71", "rm")
        if enough:
            hint = ("四条边均可测，停稳后保存。" if edge["status"] == "measured"
                    else "可根据绿边粗估偏移，停稳后保存。")
        else:
            status = "#FFCA71"
            saved = "可存 Z 和板边记录。" if edge.get("visible_edges") else "仅能测 Z。"
            hint = saved + (edge.get("reason") or "尽量让两条相邻边变绿。")
    draw.ellipse((864, 121, 876, 133), fill=status)
    text(888, 126, "WAIT   暂不可保存" if reason else "READY   可保存", 21, status)
    line = " ".join(reason.split()) if reason else hint
    font = pose_guide._font(pose_guide.FONT_PATH, 17)
    for row in range(2):
        if not line:
            break
        n = min(len(line), 52)
        while n > 1 and draw.textlength(line[:n], font=font) > 372:
            n -= 1
        text(864, 157+row*23, line[:n] + ("…" if row and n < len(line) else ""), 17, muted)
        line = line[n:]
    for x, width, key, label in ((864, 124, "空格 / 回车", "保存"), (1100, 40, "Q", "退出")):
        draw.rounded_rectangle((x, 201, x+width, 230), radius=6, fill="#2A3B50")
        text(x+width//2, 214, key, 17, white, "mm")
        text(x+width+12, 214, label, 17, muted)
    return cv.cvtColor(np.asarray(panel), cv.COLOR_RGB2BGR)


def _english(side, counts, step, reason, values, edge):
    panel = np.full((240, 1280, 3), (41, 27, 16), np.uint8)
    status = "WAIT" if reason else "READY"
    if edge is not None:
        if "visible_edges" in edge:
            status += f"    Visible {len(edge['visible_edges'])}/4    Located {len(edge['used_edges'])}/4"
        else:
            status += f"    Edges {len(edge['used_edges'])}/4"
        if not reason:
            weak = "Z + edge records, XY unknown" if edge.get("visible_edges") else "Z only - aim for adjacent green edges"
            status += {"measured": "   Z + full edge offset", "partial": "   Z + rough offset",
                       "indeterminate": "   " + weak}[edge["status"]]
    lines = (
        (38, f"GP200   {side.upper()} RGB     Saved   L {counts['left']}   R {counts['right']}"
             "          Depth   20 - 120 cm     Black = invalid"),
        (88, "     ".join(f"{key}  {value}" for key, value in
                         zip(("Corners", "Sharpness", "Delta", "Valid Z", "Median Z"), values))),
        (135, f"Pose {step['number']}/{step['total']}     Group {step['group']}/{step['groups']}"
              f"     Step {step['index']}/{step['count']}       {status}"),
        (181, "See terminal for pose and status details."),
        (222, "SPACE / ENTER save     Q quit"))
    for y, line in lines:
        width = cv.getTextSize(line, cv.FONT_HERSHEY_SIMPLEX, 1., 2)[0][0]
        cv.putText(panel, line, (22, y), cv.FONT_HERSHEY_SIMPLEX, min(.71, 1236/width),
                   (244, 244, 244), 2, cv.LINE_AA)
    return panel


def render(side, counts, step, reason, *, image=None, z=None, points=None, delta_ms=None,
           score=None, valid_fraction=None, median_mm=None, outline=None, edge=None):
    if edge is not None and "used_edges" not in edge:
        # 深度不足或姿态求解异常时，可能尚未执行板边扫描。
        edge = dict(edge, used_edges=[])
    values = (f"{len(points) if points is not None else 0} / 88",
              f"{score:.0f}" if score is not None else "--",
              f"{delta_ms:.1f} ms" if delta_ms is not None else "--",
              f"{valid_fraction:.1%}" if valid_fraction is not None else "--",
              f"{median_mm:.0f} mm" if median_mm is not None else "--")
    try:
        panel = _chinese(side, counts, step, reason, values, edge)
    except (ImportError, OSError):
        panel = _english(side, counts, step, reason, values, edge)
    frame = np.empty((720, 1280, 3), np.uint8)
    frame[:56], frame[536:] = panel[:56], panel[56:]
    _images(frame, image, z, points, outline, bool(reason), edge)
    return frame
