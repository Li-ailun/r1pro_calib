"""GP600 双目和 GP200 单腕摆板提示，按当前相机、当前集合的有效样本数推进。"""
from functools import lru_cache

import cv2 as cv
import numpy as np


FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
_TILT_NOTE = "棋盘正对镜头时为 0°。保持棋盘中心位置，左右目都要看到完整白边。"


def _tilts(edges, angles=(15, 25, 35)):
    return tuple(f"棋盘{edge}边靠近镜头，倾斜 {angle}°" for edge in edges for angle in angles)


_CORNERS = ("左上", "右上", "左下", "右下")
_EDGE_POSES = tuple(f"{distance}距离，棋盘移到画面{edge}侧" for edge in "左右上下" for distance in "近中")
_CORNER_POSES = tuple(f"棋盘正对镜头，移到画面{corner}角" for corner in _CORNERS)
_COMBINED_POSES = (
    *(f"同时左右、上下倾斜，让棋盘{corner}角靠近镜头" for corner in _CORNERS),
    "近距离，左右倾斜并顺时针旋转棋盘",
    "远距离，左右倾斜并逆时针旋转棋盘",
)
_TRAIN = (
    ("中心距离", "最近时让棋盘占画面高度的 70%–80%，左右目都要看到完整白边。", (
        "棋盘放在画面中央，正对镜头，距离约 80 cm",
        "保持居中正对，比第 01 对靠近 10 cm",
        "保持居中正对，比第 01 对靠近 20 cm",
        "保持居中正对，比第 01 对远 15 cm",
        "保持居中正对，比第 01 对远 30 cm",
    )),
    ("四边覆盖", "棋盘正对镜头，尽量靠近画面边缘，左右目都要保留完整白边。", _EDGE_POSES),
    ("四角覆盖", "让角点尽量覆盖画面四角，检查左右目中的棋盘白边是否完整。", _CORNER_POSES),
    ("左右倾斜", _TILT_NOTE, _tilts("左右")),
    ("上下倾斜", _TILT_NOTE, _tilts("上下")),
    ("组合倾斜", "每轴约 15°–25°。保持左右目棋盘完整，停稳后再保存。", _COMBINED_POSES),
)

_WRIST_TILT = "棋盘正对腕部镜头时为 0°。保持中心位置，检查四周白边是否完整。"
_WRIST_TRAIN = (
    ("中心距离", "第 01 张从 25–35 cm 起步。移动 GP200 时保持居中正对，完整保留白边。", (
        "GP200 放在画面中央，正对腕部镜头，距离约 30 cm",
        "比第 01 张靠近一点，保持棋盘居中",
        "再靠近，让完整棋盘占画面高度的 70%–80%",
        "比第 01 张稍远，保持所有角点清晰可见",
    )),
    ("四边覆盖", "正对腕部镜头，尽量接近画面边缘。中距离约 30 cm，近拍也要留全白边。", _EDGE_POSES),
    ("四角覆盖", "让 GP200 靠近画面角落，白边不能出画，也别让手指遮住棋盘。", _CORNER_POSES),
    ("左右倾斜", _WRIST_TILT, _tilts("左右", (15, 30))),
    ("上下倾斜", _WRIST_TILT, _tilts("上下", (15, 30))),
    ("组合倾斜", "每轴约 15°–25°。保持 GP200 完整入镜，停稳后再保存。", _COMBINED_POSES),
)

_VALID = (
    ("近距离", "使用训练集没拍过的近距离姿态，两目都要看到完整白边。", (
        "近距离，棋盘偏左，右边靠近镜头",
        "近距离，棋盘偏右，左边靠近镜头",
    )),
    ("中距离", "在中距离选两个新位置，改变朝向，避免重复训练姿态。", (
        "中距离，棋盘偏上，下边靠近镜头",
        "中距离，棋盘偏下，上边靠近镜头",
    )),
    ("远距离", "选择两个新的远距离姿态，左右目都要能清楚辨认角点。", (
        "远距离，棋盘偏左，顺时针旋转",
        "远距离，棋盘偏右，逆时针旋转",
    )),
    ("边缘倾斜", "让倾斜的棋盘接近画面边缘，双目白边完整，避开训练位置。", (
        "靠近画面左边缘，让棋盘右上角靠近镜头",
        "靠近画面右边缘，让棋盘左下角靠近镜头",
    )),
    ("实际抓取区", "使用实际作业距离和朝向，选择两个未参与训练的不同姿态。", (
        "在实际抓取区选第一个常用位置放置棋盘",
        "换到抓取区另一处常用位置，改变棋盘朝向",
    )),
)

_GUIDES = {"train": _TRAIN, "valid": _VALID}
_WRIST_VALID = tuple((title, note, items) for (title, _, items), note in zip(_VALID, (
    "让 GP200 比中距离更靠近腕部镜头，保留白边，避开训练时用过的姿态。",
    "以约 30 cm 为参考距离，改变棋盘位置和朝向，避开训练姿态。",
    "把 GP200 移到中距离以外，选择训练时没拍过的位置，保持角点清晰。",
    "让 GP200 靠近画面边缘并倾斜，保持白边完整，避开训练位置。",
    "使用这只手腕实际抓取时的工作距离，选两个未参与训练的位置和朝向。",
)))
_WRIST_GUIDES = {"train": _WRIST_TRAIN, "valid": _WRIST_VALID}
_LABELS = {"train": "训练", "valid": "验证"}


def current(split, saved, *, wrist=False):
    """返回下一次采集的序号和摆板建议。补拍时保留末组完成进度。"""
    guides = _WRIST_GUIDES if wrist else _GUIDES
    if split not in guides or type(saved) is not int or saved < 0:
        raise ValueError("请选择 train 或 valid，已保存数量应为非负整数")
    groups = guides[split]
    total = sum(len(items) for _, _, items in groups)
    extra = saved >= total
    offset = min(saved, total - 1)
    for group, (title, note, items) in enumerate(groups, 1):
        if offset < len(items):
            break
        offset -= len(items)
    instruction = items[offset]
    if extra:
        title = "补拍"
        instruction = f"建议数量已完成，可补拍第 {saved - total + 1} {'张' if wrist else '对'}"
        note = f"仍在{_LABELS[split]}集。可选择覆盖不足的新姿态继续拍摄，或按 Q 退出。"
    return dict(split=split, number=saved + 1, total=total, group=group, groups=len(groups),
                title=title, index=offset + 1, count=len(items), instruction=instruction, note=note,
                extra=extra)


def _heading(step, unit="对"):
    groups = f"{step['group']}/{step['groups']}"
    if step["extra"]:
        return f"总第 {step['number']} {unit}    {groups} 组已完成    补拍"
    return (f"第 {step['number']:02d}/{step['total']} {unit}    第 {groups} 组  {step['title']}"
            f"    组内 {step['index']}/{step['count']}")


def format_prompt(split, saved, *, wrist=False):
    step = current(split, saved, wrist=wrist)
    board, unit = ("GP200 ", "张") if wrist else ("", "对")
    return (f"{board}{_LABELS[split]} {split}    {_heading(step, unit)}    已保存 {saved} {unit}\n"
            f"{step['instruction']}\n{step['note']}")


@lru_cache(maxsize=16)
def _font(path, size):
    from PIL import ImageFont
    return ImageFont.truetype(path, size, index=2)


def _chinese(step, reason, path, wrist):
    from PIL import Image, ImageDraw

    split, saved = step["split"], step["number"] - 1
    image = Image.new("RGB", (1440, 192), "#101B29")
    draw = ImageDraw.Draw(image)
    accent = "#86CBFF" if split == "train" else "#A9DFA6"
    white, muted = "#F5F9FF", "#BFCDDC"
    status = "#FFCA71" if reason else "#6AE5B4"

    def text(x, y, line, size, color=white, anchor="lm"):
        draw.text((x, y), line, font=_font(path, size), fill=color, anchor=anchor)

    draw.rounded_rectangle((26, 15, 172, 53), radius=7, fill=accent)
    text(99, 32, f"{_LABELS[split]}  {split.upper()}", 21, "#102031", "mm")
    unit = "张" if wrist else "对"
    text(194, 32, _heading(step, unit), 23)
    text(958, 32, f"已保存 {saved} / {step['total']} {unit}", 21, accent, "rm")
    text(26, 84, step["instruction"], 34)
    text(26, 134, step["note"], 22, muted)
    draw.line((986, 15, 986, 151), fill="#3B4E60", width=2)
    draw.ellipse((1014, 26, 1028, 40), fill=status)
    text(1042, 30, "WAIT   暂不可保存" if reason else "READY   可保存", 23, status)
    # 原因可能来自解码器或同步诊断。按钮行固定，较长的详情保留在终端。
    hint = "请核对 GP200 姿态，停稳后保存。" if wrist else "棋盘已停稳，请核对姿态后保存。"
    line = " ".join(reason.split()) if reason else hint
    font = _font(path, 19)
    for row in range(2):
        if not line:
            break
        n = min(len(line), 60)
        while n > 1 and draw.textlength(line[:n], font=font) > 390:
            n -= 1
        text(1014, 69 + row * 26, line[:n] + ("…" if row and n < len(line) else ""), 19, muted)
        line = line[n:]
    for x, width, key, label in ((1014, 142, "空格 / 回车", "保存"), (1260, 46, "Q", "退出")):
        draw.rounded_rectangle((x, 122, x+width, 155), radius=6, fill="#2A3B50")
        text(x+width//2, 137, key, 19, white, "mm")
        text(x+width+12, 137, label, 19, muted)
    return cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR)


def _english(step, reason, wrist):
    image = np.full((192, 1440, 3), (41, 27, 16), np.uint8)
    saved = step["number"] - 1
    pose = ("Extra" if step["extra"] else "Pose") + f" {step['number']:02d}"
    label = (f"{step['split'].upper()}    {pose}    Group {step['group']}/{step['groups']}"
             f"    Step {step['index']}/{step['count']}    Saved {saved}/{step['total']}")
    if wrist:
        label = "GP200    " + label
    status = "WAIT" if reason else "READY"
    for y, line in ((42, label), (92, f"{status}    See terminal for pose and status details."),
                    (141, "SPACE / ENTER save     Q quit")):
        cv.putText(image, line, (26, y), cv.FONT_HERSHEY_SIMPLEX, .88, (244, 244, 244), 2, cv.LINE_AA)
    return image


@lru_cache(maxsize=4)
def _render(split, saved, reason, path, wrist):
    step = current(split, saved, wrist=wrist)
    try:
        image = _chinese(step, reason, path, wrist)
    except (ImportError, OSError):
        image = _english(step, reason, wrist)
    image[171:178, 26:1414] = (83, 62, 46)
    end = 26 + round(1388 * min(1, saved / step["total"]))
    image[171:178, 26:end] = (255, 203, 134) if split == "train" else (166, 223, 169)
    return image


def panel(split, saved, reason, width=1440, *, wrist=False):
    """生成预览下方的 BGR 提示栏，不在采集原图上绘制。"""
    image = _render(split, saved, reason or "", FONT_PATH, wrist)
    if width == image.shape[1]:
        return image.copy()
    return cv.resize(image, (width, round(width * 192 / 1440)), interpolation=cv.INTER_AREA)
