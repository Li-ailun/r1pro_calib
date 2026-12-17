"""GP600 躯干手眼引导。左上角保留整幅缩小的左目图，鼠标坐标无需平移。"""
import cv2 as cv
import numpy as np

import pose_guide


def _value(value, spec, suffix=""):
    return "--" if value is None else format(value, spec) + suffix


def _chinese(step, s, reason):
    from PIL import Image, ImageDraw
    canvas = Image.new("RGB", (1280, 720), "#101B29")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((960, 0, 1279, 539), fill="#162638")
    white, muted, blue = "#F3F8FF", "#B8C9DB", "#88D0FF"
    green, gold, line = "#76E9BE", "#FFCA71", "#3A5066"
    train = step["split"] == "train"
    accent = blue if train else green

    def text(x, y, msg, size=17, color=white, anchor="lm"):
        draw.text((x, y), msg, font=pose_guide._font(pose_guide.FONT_PATH, size),
                  fill=color, anchor=anchor)

    def lines(x, y, msg, size, width, color):
        font = pose_guide._font(pose_guide.FONT_PATH, size)
        rest = " ".join(msg.split())
        for row in range(2):
            if not rest:
                break
            n = min(len(rest), width // size)
            while n < len(rest) and font.getlength(rest[:n+1]) <= width:
                n += 1
            truncated = row == 1 and n < len(rest)
            text(x, y + row * (size+6), rest[:n-1]+"…" if truncated else rest[:n], size, color)
            rest = rest[n:].lstrip()

    def bar(x, y, width, fraction, ink):
        draw.rectangle((x, y, x+width-1, y+5), fill=line)
        pixels = round(width * np.clip(fraction, 0., 1.))
        if pixels:
            draw.rectangle((x, y, x+pixels-1, y+5), fill=ink)

    text(980, 30, "头部左目", 23)
    text(1260, 30, "GP600   ·   只读", 17, blue, "rm")
    text(980, 65, "1920 × 1080     /     45 mm 棋盘格", 16, muted)
    for x, name, count, total, ink in ((980, "训练", s["train"], 20, blue),
                                       (1130, "验证", s["valid"], 5, green)):
        text(x, 106, name, 17, ink)
        text(x+130, 106, f"{count} / {total}", 18, white, "rm")
        bar(x, 126, 130, count / total, ink)
    for y in (151, 280, 441):
        draw.line((980, y, 1259, y), fill=line)
    for y, title, val in ((179, "内角点", f"{s['corners']} / 88"),
                          (216, "清晰度", _value(s["sharpness"], ".0f")),
                          (253, "图像与关节时差", _value(s["dt_ms"], ".2f", " ms"))):
        text(980, y, title, 17, muted)
        text(1260, y, val, 20, white, "rm")
    text(980, 308, "躯干相对首张的变化", 18, blue)
    for y, label, key, unit in ((344, "俯仰  ·  低头为正", "pitch_deg", "°"),
                                (379, "偏航  ·  左转为正", "yaw_deg", "°"),
                                (414, "高度  ·  升高为正", "height_mm", " mm")):
        text(980, y, label, 16, muted)
        text(1260, y, _value(s[key], "+.1f", unit), 19, white, "rm")
    spread = s["spread_deg"]
    color = green if spread is not None and spread >= 4 else gold
    text(980, 470, "训练双轴覆盖", 18)
    text(1260, 470, _value(spread, ".2f", "°") + " / 4°", 18, color, "rm")
    bar(980, 492, 280, (spread or 0.)/4, color)
    text(980, 516, "旋转离散度第二奇异值，目标 ≥ 4°", 15, muted)

    draw.rounded_rectangle((20, 556, 178, 594), radius=6, fill=accent)
    stage = "训练" if train else "验证"
    text(99, 574, f"{stage}   {step['number']:02d} / {step['total']} 张", 19, "#102031", "mm")
    text(198, 574, f"第 {step['group']}/{step['groups']} 组    {step['title']}    "
                   f"组内 {step['index']}/{step['count']}", 20, accent)
    lines(20, 617, step["instruction"], 25, 797, white)
    lines(20, 672, step["note"], 17, 797, muted)
    draw.line((840, 556, 840, 703), fill=line)
    status = gold if reason else green
    draw.ellipse((865, 567, 877, 579), fill=status)
    text(890, 573, "WAIT   暂不可保存" if reason else "READY   可保存", 21, status)
    lines(865, 611, reason or "请核对姿态，每次选同一个实体内角点。", 18, 395, muted)
    draw.ellipse((865, 673, 879, 687), outline="#FFEF49", width=3)
    text(892, 679, "点标记侧黄圈保存", 18)
    draw.rounded_rectangle((1160, 665, 1199, 695), radius=5, fill="#2A4057")
    text(1179, 679, "Q", 17, white, "mm")
    text(1212, 679, "暂停", 17, muted)
    return cv.cvtColor(np.asarray(canvas), cv.COLOR_RGB2BGR)


def _english(step, s, reason):
    view = np.full((720, 1280, 3), (41, 27, 16), np.uint8)
    white, muted = (255, 248, 243), (217, 198, 181)
    rows = ("HEAD LEFT  GP600  READ ONLY", f"Train  {s['train']}/20    Valid  {s['valid']}/5",
            f"Corners       {s['corners']}/88", "Sharpness    " + _value(s["sharpness"], ".0f"),
            "Time gap      " + _value(s["dt_ms"], ".2f", " ms"), "Change from first pose",
            "Pitch (+down)  " + _value(s["pitch_deg"], "+.1f", " deg"),
            "Yaw (+left)     " + _value(s["yaw_deg"], "+.1f", " deg"),
            "Height          " + _value(s["height_mm"], "+.1f", " mm"),
            "2nd axis        " + _value(s["spread_deg"], ".2f", " / 4 deg"))
    for i, row in enumerate(rows):
        cv.putText(view, row, (978, 39+i*51), cv.FONT_HERSHEY_SIMPLEX, .56, white, 1, cv.LINE_AA)
    caption = (f"{step['split'].upper()} {step['number']}/{step['total']}     "
               f"Group {step['group']}/{step['groups']}     Pose {step['index']}/{step['count']}")
    state = "WAIT" if reason else "READY"
    for i, row in enumerate((caption, state + "    See terminal for pose and status.",
                             "Click the same marked yellow corner to save.    Q pause")):
        cv.putText(view, row, (25, 590 + 50*i), cv.FONT_HERSHEY_SIMPLEX, .85, muted, 2, cv.LINE_AA)
    return view


def render(image, step, stats, reason):
    """返回 1280×720 BGR，传入的 960×540 角点预览不受修改。"""
    try:
        view = _chinese(step, stats, reason)
    except (ImportError, OSError):
        view = _english(step, stats, reason)
    if image is None:
        cv.putText(view, "HEAD LEFT    WAIT", (314, 280), cv.FONT_HERSHEY_SIMPLEX,
                   1.1, (218, 197, 180), 2, cv.LINE_AA)
    else:
        view[:540, :960] = image
    return view
