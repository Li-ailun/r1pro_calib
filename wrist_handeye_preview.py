"""GP200 腕部手眼引导。左上 640×480 保留原图点击坐标。"""
import cv2 as cv
import numpy as np

import pose_guide


WINDOW = "GP200 | Wrist hand-eye"
_SIDES = {"left": "左腕", "right": "右腕"}
_GROUPS = {
    "train": (
        ("基准与左右斜看", "在一角白边做标记。左右以棋盘正面为准，调整观察位置时让镜头始终朝向板心。", (
            "正对 GP200，让整板居中，四周留出余量",
            "从棋盘左侧斜看板心，约 10°",
            "再从左侧斜看板心，约 20°",
            "换到棋盘右侧斜看板心，约 10°",
            "再从右侧斜看板心，约 20°")),
        ("上下斜看", "从不同高度看板心，改变腕部朝向。角度相对正视棋盘估计，完整入镜优先。", (
            "从棋盘上侧斜看板心，约 10°",
            "再从上侧斜看板心，约 20°",
            "从棋盘下侧斜看板心，约 10°",
            "再从下侧斜看板心，约 20°")),
        ("画面内旋转", "保持棋盘固定。调整腕部，让画面中的棋盘相对首张转动，认准同一实体标记。", (
            "接近正视，让画面中棋盘顺时针转约 12°",
            "保持居中，让画面中棋盘顺时针转约 25°",
            "接近正视，让画面中棋盘逆时针转约 12°",
            "保持居中，让画面中棋盘逆时针转约 25°")),
        ("组合角度", "同时改变水平和竖直观察角，各约 10°–15°。注意避开夹爪遮挡和板面反光。", (
            "从棋盘左上方斜看板心",
            "从棋盘右上方斜看板心",
            "从棋盘左下方斜看板心",
            "从棋盘右下方斜看板心")),
        ("距离与朝向", "保持夹爪与标定板有足够间距。选择不同于之前的视角，完整保留四周白边。", (
            "稍近一些，从左侧轻微俯视棋盘",
            "稍远一些，从右侧轻微仰视棋盘",
            "回到工作距离，斜看并略微转动画面"))),
    "valid": (
        ("独立验证", "选择训练中没拍过的新视角。保持板、底盘和躯干原位，验证图不参与求解。", (
            "较近距离，从右上方轻微斜看板心",
            "较远距离，从左下方轻微斜看板心",
            "从左侧斜看，让画面中棋盘略向顺时针转",
            "从上侧斜看，让画面中棋盘略向逆时针转")),
        ("工作姿态", "选择常用观察角度。保存后核对本侧计数，完成验证前不要移动板或底盘。", (
            "按实际抓取时的工作距离和朝向观察棋盘",))),
}
LIMIT = {part: sum(len(poses) for _, _, poses in groups) for part, groups in _GROUPS.items()}


def current(side, split, saved):
    """每侧独立按已保存数量推进。训练覆盖不足时继续补拍，验证由采集器判定结束。"""
    if side not in _SIDES or split not in LIMIT or type(saved) is not int or saved < 0:
        raise ValueError("请指定 left 或 right、train 或 valid 和非负的已保存张数")
    groups = _GROUPS[split]
    offset = saved
    for group, (title, note, poses) in enumerate(groups, 1):
        if offset < len(poses):
            instruction, count = poses[offset], len(poses)
            break
        offset -= len(poses)
    else:
        if split == "train":
            title, count = "补拍", offset+1
            instruction = "换一个旋转方向，优先选择能提高双轴覆盖的腕姿"
            note = "比较当前与预计覆盖。沿不同的轴转动腕部，达到 4° 后进入独立验证。"
        else:
            saved, offset, count = LIMIT[split]-1, len(poses)-1, len(poses)
            title, instruction, note = "完成", "本侧验证已采满", "核对本侧计数。"
    return dict(side=side, split=split, number=saved+1, total=LIMIT[split], group=group,
                groups=len(groups), title=title, index=offset+1, count=count,
                instruction=instruction, note=note)


def _value(x, spec, unit=""):
    return "--" if x is None else format(x, spec) + unit


def _chinese(step, s, reason):
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", (1280, 720), "#101B29")
    draw = ImageDraw.Draw(canvas)
    white, muted, blue = "#F5F9FF", "#BDCEE0", "#88D0FF"
    green, gold, line = "#73E8BE", "#FFCA71", "#384F67"
    train, side = step["split"] == "train", _SIDES[step["side"]]
    accent = blue if train else green

    def text(x, y, msg, size=18, ink=white, anchor="lm"):
        draw.text((x, y), msg, font=pose_guide._font(pose_guide.FONT_PATH, size),
                  fill=ink, anchor=anchor)

    def bar(x, y, width, fraction, ink):
        draw.rectangle((x, y, x+width-1, y+5), fill=line)
        length = round(width * min(1., max(0., fraction)))
        if length:
            draw.rectangle((x, y, x+length-1, y+5), fill=ink)

    # 右栏用双列对齐左右时间差、相对首张的移动和转动。
    draw.rectangle((640, 0, 1279, 479), fill="#162638")
    text(666, 31, side + " RGB   手眼外参", 25)
    text(1254, 31, "GP200   /   15 mm    ·    640 × 480    ·    只读", 16, blue, "rm")
    for x, stage, label, ink in ((666, "train", "训练已存", blue), (976, "valid", "验证已存", green)):
        n = s[stage] or 0
        text(x, 83, label, 18, ink)
        text(x+278, 83, f"{n} / {LIMIT[stage]} 张", 20, white, "rm")
        bar(x, 105, 278, n / LIMIT[stage], ink)
    for y in (207, 332):
        draw.line((666, y, 1254, y), fill=line)
    metrics = (
        (666, 143, "内角点", "corners", ".0f", " / 88"),
        (976, 143, "清晰度", "sharpness", ".0f", ""),
        (666, 181, "图像与手臂时差", "arm_dt_ms", ".2f", " ms"),
        (976, 181, "图像与躯干时差", "torso_dt_ms", ".2f", " ms"),
        (666, 274, "末端转角", "rotation_deg", ".1f", "°"),
        (976, 274, "末端位移", "displacement_mm", ".1f", " mm"),
    )
    for x, y, label, key, spec, unit in metrics:
        text(x, y, label, 17, muted)
        text(x+278, y, _value(s[key], spec, unit), 20, white, "rm")
    text(666, 236, "末端相对本侧首张的变化", 18, blue)
    text(666, 309, "躯干关节最大变化", 17, muted)
    drift = s["torso_drift_rad"]
    text(1254, 308, _value(drift, ".4f") + "  /  0.003 rad", 19,
         gold if drift is not None and drift > .003 else white, "rm")

    # 展示实际训练统计量和预估值。验证观测不参与更新覆盖率。
    spread, projected = s["spread_deg"], s["projected_deg"] if train else None
    ink = green if spread is not None and spread >= 4 else gold
    text(666, 364, "训练双轴覆盖", 19)
    text(1254, 364, "第二奇异值目标 ≥ 4°", 17, muted, "rm")
    text(666, 403, "已保存", 17, muted)
    text(944, 402, _value(spread, ".2f", "°"), 23, ink, "rm")
    if train:
        text(976, 403, "保存后预计", 17, muted)
        forecast = green if projected is not None and projected >= 4 else blue
        text(1254, 402, _value(projected, ".2f", "°"), 23, forecast, "rm")
    else:
        text(1254, 403, "验证不改变训练覆盖", 17, green, "rm")
    bar(666, 427, 588, (spread or 0.)/4, ink)
    text(666, 456, "每次按全部训练姿态重算，预计值可能下降。" if train else
         "独立验证只用于检验精度，保持板和躯干原位。", 16, muted)

    # 画面下方指引保持固定位置，不让长诊断信息挤掉保存提示。
    draw.line((0, 480, 1279, 480), fill=line)
    draw.line((824, 503, 824, 697), fill=line)
    part = "训练" if train else "验证"
    draw.rounded_rectangle((22, 505, 210, 545), radius=6, fill=accent)
    text(116, 524, f"{side}{part}  {step['number']:02d} / {step['total']} 张", 19, "#102031", "mm")
    detail = (f"第 {step['group']}/{step['groups']} 组    {step['title']}    "
              f"组内 {step['index']}/{step['count']}")
    if step["title"] == "补拍":
        detail = f"训练补拍    第 {step['index']} 张    双轴覆盖不足"
    text(232, 524, detail, 20, accent)
    text(22, 581, step["instruction"], 26)
    text(22, 628, step["note"], 17, muted)
    text(22, 679, f"固定 GP200、底盘和躯干。仅在安全范围内手动调整{side[0]}臂，停稳 1–2 秒。", 18, blue)

    status = gold if reason else green
    draw.ellipse((851, 517, 865, 531), fill=status)
    text(878, 523, "WAIT   暂不可保存" if reason else "READY   可保存", 22, status)
    msg = " ".join(reason.split()) if reason else "核对腕姿，认准棋盘白边上的标记。每张都选择同一个实体内角点。"
    font = pose_guide._font(pose_guide.FONT_PATH, 18)
    for row in range(3):
        if not msg:
            break
        n = min(22, len(msg))
        while n < len(msg) and font.getlength(msg[:n+1]) <= 400:
            n += 1
        text(852, 567+row*27, msg[:n-1]+"…" if row == 2 and n < len(msg) else msg[:n], 18, muted)
        msg = msg[n:].lstrip()
    draw.ellipse((851, 670, 867, 686), outline="#FFEE42", width=3)
    text(881, 677, "点击标记旁的黄圈保存", 18)
    draw.rounded_rectangle((1156, 662, 1196, 694), radius=5, fill="#2A4057")
    text(1176, 677, "Q", 17, white, "mm")
    text(1208, 677, "暂停", 17, muted)
    return cv.cvtColor(np.asarray(canvas), cv.COLOR_RGB2BGR)


def _english(step, s, reason):
    view = np.full((720, 1280, 3), (41, 27, 16), np.uint8)
    side = step["side"].upper()
    forecast = _value(s["projected_deg"], ".2f", " deg") if step["split"] == "train" else "fixed"
    rows = (
        f"{side} WRIST RGB    GP200    640x480    READ ONLY",
        f"Training   {s['train']}/20      Validation   {s['valid']}/5",
        "Corners   " + _value(s["corners"], ".0f", " / 88"),
        "Sharpness   " + _value(s["sharpness"], ".0f"),
        "Image / arm gap    " + _value(s["arm_dt_ms"], ".2f", " ms"),
        "Image / torso gap   " + _value(s["torso_dt_ms"], ".2f", " ms"),
        "Gripper vs first   " + _value(s["rotation_deg"], ".1f", " deg") +
        "    " + _value(s["displacement_mm"], ".1f", " mm"),
        "Torso range    " + _value(s["torso_drift_rad"], ".4f") + " / 0.003 rad",
        "2nd axis spread   " + _value(s["spread_deg"], ".2f", " / 4 deg"),
        "After saving       " + forecast)
    for i, msg in enumerate(rows):
        cv.putText(view, msg, (664, 40+i*45), cv.FONT_HERSHEY_SIMPLEX, .67, (255, 238, 221), 1, cv.LINE_AA)
    status = "WAIT" if reason else "READY"
    lines = (f"{status}     {step['split'].upper()}   {step['number']}/{step['total']}      "
             f"Group {step['group']}/{step['groups']}     Pose {step['index']}/{step['count']}",
             f"Move {side} arm only. Keep board, base and torso fixed.",
             "Check the terminal for detailed pose and status.",
             "Click the same marked yellow corner to save.   Q pause")
    for i, msg in enumerate(lines):
        cv.putText(view, msg, (26, 527+i*51), cv.FONT_HERSHEY_SIMPLEX, .78, (255, 218, 163), 2, cv.LINE_AA)
    return view


def render(image, step, stats, reason):
    """返回 1280×720 BGR，不平移、不改变上游已画好角点的 640×480 图。"""
    if image is None and not reason:
        reason = "等待腕部图像"
    try:
        view = _chinese(step, stats, reason)
    except (ImportError, OSError):
        view = _english(step, stats, reason)
    if image is None:
        cv.putText(view, step["side"].upper()+" WRIST    WAIT", (145, 249),
                   cv.FONT_HERSHEY_SIMPLEX, 1.1, (200, 181, 159), 2, cv.LINE_AA)
    else:
        view[:480, :640] = image
    return view
