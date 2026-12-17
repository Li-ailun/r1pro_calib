"""在同一批独立原图上比较重新拟合的腕部参数和保存的彩色 CameraInfo。"""
import json
from pathlib import Path

import numpy as np

import lens
from vision import load_views
from workflow import check_intrinsic_split, stamps

REFERENCE = Path(__file__).resolve().parent / "reference" / "rgb_intrinsics.json"


def evaluate(views, intr):
    size = intr["source"]["size"]
    errors, masks = [], []
    for v in views:
        errors.append(lens.project(v.xyz, lens.pose(v, intr), intr) - v.uv)
        masks.append((abs(v.uv / size - .5) >= .35).any(axis=1))
    delta = np.vstack(errors)
    edge = delta[np.concatenate(masks)]
    radial = np.linalg.norm(delta, axis=1)
    return dict(rms_px=lens.rms(delta), p95_px=float(np.percentile(radial, 95)),
                max_px=float(radial.max()), edge_points=len(edge),
                edge_rms_px=lens.rms(edge) if len(edge) else None,
                rms_by_image={v.name: lens.rms(e) for v, e in zip(views, errors)})


def compare(cam, folder, candidate, ref_file, choose):
    views, _ = load_views(folder, candidate["board"], candidate, require_origin=False)
    check_intrinsic_split(views, cam, "valid")
    if len(views) < 5:
        raise ValueError(f"{cam} 留出图仅 {len(views)} 张，至少 5 张，建议 10 张")
    ids = stamps(views, candidate["sample_stamps_ns"])
    scored = {"calibrated": evaluate(views, candidate)}
    ref = None
    warning = None
    if ref_file is not None:
        try:
            ref = json.loads(ref_file.read_text(encoding="utf8"))["cameras"][cam]
            if ref["source"] != candidate["source"]:
                raise ValueError("分辨率、话题或 frame_id 与参考值不符")
            lens.validate_model(ref, candidate["source"]["size"])
            scored["camera-info"] = evaluate(views, ref)
        except (KeyError, OSError, ValueError) as exc:
            warning = f"未使用参考内参，{exc}"
            print(warning)
    if choose == "auto":
        # 误差接近时保留已有内参。无足够边缘点时不将空值算作零误差。
        def score(metrics):
            if metrics["edge_points"] < 12:
                return metrics["rms_px"]
            return (metrics["rms_px"] + metrics["edge_rms_px"]) / 2
        choose = "calibrated"
        if "camera-info" in scored and score(scored["camera-info"]) <= score(scored["calibrated"]) + .005:
            choose = "camera-info"
    if choose not in scored:
        raise ValueError("指定的 CameraInfo 与这一路图像不匹配或参数无效")
    if choose == "camera-info":
        # 不把新模型的训练误差、模型选择记录误标为原相机的指标。
        selected = dict(ref, **{k: candidate[k] for k in ("board", "camera", "square_mm", "sample_stamps_ns")})
    else:
        selected = dict(candidate)
    selected.update(selected=choose, validation_stamps_ns=ids, evaluation=scored[choose])
    report = dict(camera=cam, selected=choose, reference_path=str(ref_file), warning=warning,
                  scores=scored, validation_stamps_ns=ids, calibrated=candidate,
                  camera_info=ref if "camera-info" in scored else None)
    for key, metrics in scored.items():
        print(f"{cam} {key}  独立图 RMS {metrics['rms_px']:.3f} px，P95 {metrics['p95_px']:.3f} px")
    print(f"{cam} 选用 {choose}，完整对比已保留。")
    if selected["evaluation"]["rms_px"] > .5:
        print(f"注意，{cam} 留出图 RMS 超过 0.5 px。请复核清晰度、倾斜和覆盖后再进行手眼标定。")
    return selected, report
