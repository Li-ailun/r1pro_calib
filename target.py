"""普通棋盘格以所选内角点为原点，示例 ChArUco 以图案左上角为原点，坐标单位为米。"""
from functools import lru_cache
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def _dictionary(name):
    if not hasattr(cv, "aruco"):
        raise ValueError("ChArUco 需要带 aruco 模块的 OpenCV，普通棋盘格不需要此模块")
    if not isinstance(name, str) or not name.startswith("DICT_") or not hasattr(cv.aruco, name):
        raise ValueError(f"不支持的 ChArUco 字典 dictionary={name!r}")
    return cv.aruco.getPredefinedDictionary(getattr(cv.aruco, name))


def validate_board(board):
    """对配置文件和样本中的标定板使用相同的检查，返回可直接写入 JSON 的参数。"""
    if not isinstance(board, dict) or board.get("type") not in ("chessboard", "charuco"):
        raise ValueError("标定板 type 应为 chessboard 或 charuco")
    plain = board["type"] == "chessboard"
    cols, rows = ("inner_cols", "inner_rows") if plain else ("cols", "rows")
    fields = {"type", cols, rows, "square_mm"}
    if not plain:
        fields.update(("marker_mm", "dictionary"))
    if any(board.get(k) is None for k in fields):
        if plain:
            raise ValueError("请填写 inner_cols 和 inner_rows（内角点列数和行数，分别比方格数少 1）"
                             "以及 square_mm（实测单格边长，毫米）")
        raise ValueError("请填写 ChArUco 的 cols、rows、square_mm、marker_mm 和 dictionary")
    if board.keys() != fields:
        raise ValueError(f"未知标定板字段 {sorted(board.keys() - fields)}")
    for key in (cols, rows):
        if type(board[key]) is not int or board[key] < 3:
            raise ValueError(f"{key} 必须是至少为 3 的整数")
    square = board["square_mm"]
    if type(square) not in (int, float) or not 0 < square < 1000:
        raise ValueError("square_mm 应为大于 0 小于 1000 的实测单格边长，单位毫米")
    result = dict(board, square_mm=float(square))
    if not plain:
        marker = board["marker_mm"]
        if type(marker) not in (int, float) or not 0 < marker < square:
            raise ValueError("marker_mm 必须大于 0 且小于 square_mm")
        result["marker_mm"] = float(marker)
        if board[cols] * board[rows] // 2 > len(_dictionary(board["dictionary"]).bytesList):
            raise ValueError("ChArUco 标记数超过字典容量")
    return result


def load_board(path):
    path = Path(path)
    try:
        return validate_board(json.loads(path.read_text(encoding="utf-8")))
    except ValueError as exc:
        raise ValueError(f"{path} 中的标定板配置无效，{exc}") from exc


def min_corners(board):
    if board["type"] == "chessboard":
        return board["inner_cols"] * board["inner_rows"]
    return min(12, (board["cols"] - 1) * (board["rows"] - 1))


def _grid(uv, board):
    if board["type"] != "chessboard" or np.shape(uv) != (min_corners(board), 2):
        raise ValueError("选择原点需要完整的普通棋盘格内角点")
    return np.asarray(uv, dtype=np.float32).reshape(board["inner_rows"], board["inner_cols"], 2)


def origin_choices(uv, board):
    """返回内角点阵列四角的像素坐标，沿阵列边界依次排列。"""
    grid = _grid(uv, board)
    return grid[[0, 0, -1, -1], [0, -1, -1, 0]]


def _mirrored(grid):
    dx = grid[0, -1] - grid[0, 0]
    dy = grid[-1, 0] - grid[0, 0]
    return dx[0] * dy[1] < dx[1] * dy[0]


def orient_corners(uv, board, origin):
    """把点击的内角点放到首位。长方形保持行列，正方形按图像中 x 到 y 顺时针定向。"""
    pixel = np.asarray(origin)
    if pixel.shape != (2,) or pixel.dtype.kind not in "iuf" or not np.isfinite(pixel).all():
        raise ValueError("原点应为两个有效的像素坐标")
    distances = np.linalg.norm(origin_choices(uv, board) - pixel, axis=1)
    i = int(np.argmin(distances))
    grid = _grid(uv, board)
    if i in (1, 2):
        grid = grid[:, ::-1]
    if i in (2, 3):
        grid = grid[::-1]
    spacing = min(np.linalg.norm(grid[0, 1] - grid[0, 0]), np.linalg.norm(grid[1, 0] - grid[0, 0]))
    if distances[i] >= spacing / 2:
        raise ValueError("请点中内角点阵列的四个角之一，不能选棋盘的外边框")
    if grid.shape[0] == grid.shape[1] and _mirrored(grid):
        grid = grid.transpose(1, 0, 2)
    return np.ascontiguousarray(grid.reshape(-1, 2))


def _empty():
    return np.empty((0, 3), np.float32), np.empty((0, 2), np.float32)


def _chessboard(gray, board):
    size = board["inner_cols"], board["inner_rows"]
    if min_corners(board) > gray.size:
        return _empty()
    found = False
    detect_sb = getattr(cv, "findChessboardCornersSB", None)
    if detect_sb is not None:
        flags = cv.CALIB_CB_NORMALIZE_IMAGE | cv.CALIB_CB_EXHAUSTIVE | cv.CALIB_CB_ACCURACY
        # 允许检测器报告更大的阵列，再核对总数，以免把大板的一小部分误当成整板。
        flags |= getattr(cv, "CALIB_CB_LARGER", 0)
        found, corners = detect_sb(gray, size, flags=flags)
        if found and len(corners) != min_corners(board):
            return _empty()
    if not found:
        classic = cv.CALIB_CB_ADAPTIVE_THRESH | cv.CALIB_CB_NORMALIZE_IMAGE
        found, corners = cv.findChessboardCorners(gray, size, flags=classic)
        if not found and max(gray.shape) <= 640:
            # 腕部小格子容易漏检。只放大作定位，按像素中心反算后在原图精修。
            enlarged = cv.resize(gray, None, fx=2, fy=2, interpolation=cv.INTER_CUBIC)
            found, corners = cv.findChessboardCorners(enlarged, size, flags=classic)
            if found:
                if len(corners) != min_corners(board):
                    return _empty()
                corners = (corners + .5) * .5 - .5
        if not found:
            return _empty()
    # 低分辨率腕图尤其容易受模糊和透视缩短影响。按最小格距限制搜索窗口，
    # 避免窗口越过相邻交点。大幅跳动时保留检测器原来的结果。
    grid = _grid(corners.reshape(-1, 2), board)
    pitch = min(np.linalg.norm(np.diff(grid, axis=k), axis=2).min() for k in (0, 1))
    radius = min(10, int(0.35 * pitch))
    if radius >= 2:
        criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 50, 0.0001)
        refined = cv.cornerSubPix(gray, corners.copy(), (radius, radius), (-1, -1), criteria)
        if np.max(np.linalg.norm(refined - corners, axis=-1)) < 0.5 * radius:
            grid = _grid(refined.reshape(-1, 2), board)
    # 检测器可能从另一端编号。这里仅统一图像内的顺序，跨视图仍需选择同一物理原点。
    if _mirrored(grid):
        grid = grid[:, ::-1]
    rotations = range(4) if size[0] == size[1] else (0, 2)
    grid = min((np.rot90(grid, k) for k in rotations), key=lambda g: g[0, 0].sum())
    xyz = np.zeros((min_corners(board), 3), np.float32)
    xy = np.mgrid[:size[0], :size[1]].T.reshape(-1, 2)
    xyz[:, :2] = xy * (board["square_mm"] / 1000)
    return xyz, np.ascontiguousarray(grid.reshape(-1, 2))


@lru_cache(maxsize=4)
def _charuco_board(cols, rows, square_mm, marker_mm, dictionary):
    codes = _dictionary(dictionary)
    square, marker = square_mm / 1000, marker_mm / 1000
    if hasattr(cv.aruco, "CharucoBoard_create"):
        target = cv.aruco.CharucoBoard_create(cols, rows, square, marker, codes)
        detector = None
        points = target.chessboardCorners.copy()
        first_marker = target.objPoints[0]
    else:
        target = cv.aruco.CharucoBoard((cols, rows), square, marker, codes)
        detector = cv.aruco.CharucoDetector(target)
        points = target.getChessboardCorners().copy()
        first_marker = target.getObjPoints()[0]
    # OpenCV 4.5 原点在左下，较新版本在左上。以最上排的 0 号标记判断。
    if np.mean(first_marker[:, 1]) > rows * square / 2:
        points[:, 1] = rows * square - points[:, 1]
    return target, codes, detector, points


def detect(image, board):
    """返回对应的板坐标 (N,3) 米和原图像素 (N,2)，均为 float32。"""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if board["type"] == "chessboard":
        return _chessboard(gray, board)
    target, codes, detector, points = _charuco_board(
        board["cols"], board["rows"], board["square_mm"], board["marker_mm"], board["dictionary"])
    if detector is None:
        markers, ids, _ = cv.aruco.detectMarkers(gray, codes)
        pixels = indices = None
        if ids is not None:
            _, pixels, indices = cv.aruco.interpolateCornersCharuco(markers, ids, gray, target)
    else:
        pixels, indices, _, _ = detector.detectBoard(gray)
    if indices is None:
        return _empty()
    xyz = points[indices.ravel()]
    order = np.lexsort((xyz[:, 0], xyz[:, 1]))
    return xyz[order], pixels.reshape(-1, 2)[order]


def print_pdf(path):
    """矢量输出，黑格和每个标记都用毫米坐标绘制。"""
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.units import mm
    from reportlab.pdfgen.canvas import Canvas

    COLS, ROWS = 9, 7
    SQUARE_MM, MARKER_MM = 27, 20
    DICTIONARY = _dictionary("DICT_5X5_100")
    pdf = Canvas(str(path), pagesize=landscape(A4))
    pdf.setTitle("R1 Pro / ChArUco / 9 x 7 / 27 mm / A4")
    pdf.scale(mm, mm)
    x0 = (297 - COLS * SQUARE_MM) / 2
    y0 = (210 - ROWS * SQUARE_MM) / 2
    idx = 0
    for row in range(ROWS):
        for col in range(COLS):
            x, y = x0 + col * SQUARE_MM, y0 + (ROWS - 1 - row) * SQUARE_MM
            if (row + col) % 2 == 0:
                pdf.rect(x, y, SQUARE_MM, SQUARE_MM, stroke=0, fill=1)
                continue
            draw = getattr(cv.aruco, "generateImageMarker", None) or cv.aruco.drawMarker
            bits = draw(DICTIONARY, idx, 7)
            pad, pitch = (SQUARE_MM - MARKER_MM) / 2, MARKER_MM / 7
            pdf.rect(x + pad, y + pad, MARKER_MM, MARKER_MM, stroke=0, fill=1)
            pdf.setFillGray(1)
            for i, j in np.argwhere(bits > 0):
                pdf.rect(x + pad + j * pitch, y + pad + (6 - i) * pitch, pitch, pitch, stroke=0, fill=1)
            pdf.setFillGray(0)
            idx += 1
    pdf.saveState()
    pdf.translate(12, 105)
    pdf.rotate(90)
    pdf.setFont("Helvetica-Bold", 3.3)
    pdf.drawCentredString(0, 0, "R1 PRO    /    ChArUco   9 x 7    /    DICT_5X5_100    /    SQUARE  27 mm    /    MARKER  20 mm")
    pdf.restoreState()
    pdf.setLineWidth(0.2)
    pdf.line(282, 55, 282, 155)
    for y in (55, 155):
        pdf.line(280, y, 284, y)
    pdf.translate(288, 105)
    pdf.rotate(90)
    pdf.setFont("Helvetica", 3.1)
    pdf.drawCentredString(0, 0, "100 mm     /     PRINT A4 AT 100%     /     NO SCALING")
    pdf.save()


if __name__ == "__main__":
    print_pdf(Path(__file__).with_name("charuco_A4.pdf"))
