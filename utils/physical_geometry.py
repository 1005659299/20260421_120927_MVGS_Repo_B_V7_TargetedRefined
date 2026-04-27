from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, Iterable, List, Tuple

import numpy as np



EPS = 1e-8


def qvec2rotmat(qvec):
    q = np.asarray(qvec, dtype=np.float64)
    return np.array([
        [1 - 2 * q[2]**2 - 2 * q[3]**2,
         2 * q[1] * q[2] - 2 * q[0] * q[3],
         2 * q[3] * q[1] + 2 * q[0] * q[2]],
        [2 * q[1] * q[2] + 2 * q[0] * q[3],
         1 - 2 * q[1]**2 - 2 * q[3]**2,
         2 * q[2] * q[3] - 2 * q[0] * q[1]],
        [2 * q[3] * q[1] - 2 * q[0] * q[2],
         2 * q[2] * q[3] + 2 * q[0] * q[1],
         1 - 2 * q[1]**2 - 2 * q[2]**2]],
        dtype=np.float64,
    )


@dataclass
class CameraPhysicalMetadata:
    fx_px: float
    fy_px: float
    cx_px: float | None = None
    cy_px: float | None = None
    width: int = 0
    height: int = 0
    model: str = ""
    pixel_pitch_mm_x: float | None = None
    pixel_pitch_mm_y: float | None = None
    focal_mm_x: float | None = None
    focal_mm_y: float | None = None

    @property
    def f_eff_px(self) -> float:
        return float(math.sqrt(max(self.fx_px * self.fy_px, EPS)))

    def pixel_angular_resolution_rad(self) -> float:
        return float(math.atan2(1.0, max(self.f_eff_px, EPS)))


@dataclass
class PairResolutionMetrics:
    disparity_px: float
    min_depth_step: float
    lateral_step: float
    diag_3d: float
    full_angle_rad: float
    baseline_m: float
    baseline_perp_m: float
    z_ref: float
    f_eff_px: float


def _float_or_none(value):
    if value is None:
        return None
    return float(value)


def camera_physical_from_colmap(
    intr,
    *,
    sensor_width_mm: float | None = None,
    sensor_height_mm: float | None = None,
) -> CameraPhysicalMetadata:
    model = str(getattr(intr, "model", ""))
    params = np.asarray(getattr(intr, "params", []), dtype=np.float64)
    width = int(getattr(intr, "width", 0))
    height = int(getattr(intr, "height", 0))
    if model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"}:
        fx = fy = float(params[0])
        cx = float(params[1]) if params.size > 1 else width * 0.5
        cy = float(params[2]) if params.size > 2 else height * 0.5
    elif model in {"PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "THIN_PRISM_FISHEYE"}:
        fx = float(params[0])
        fy = float(params[1])
        cx = float(params[2]) if params.size > 2 else width * 0.5
        cy = float(params[3]) if params.size > 3 else height * 0.5
    elif model == "FOV":
        fx = fy = float(params[0])
        cx = float(params[1]) if params.size > 1 else width * 0.5
        cy = float(params[2]) if params.size > 2 else height * 0.5
    else:
        raise NotImplementedError(f"Unsupported COLMAP camera model for physical extraction: {model}")

    pixel_pitch_mm_x = None
    pixel_pitch_mm_y = None
    focal_mm_x = None
    focal_mm_y = None
    if sensor_width_mm is not None and width > 0:
        pixel_pitch_mm_x = float(sensor_width_mm) / float(width)
        focal_mm_x = fx * pixel_pitch_mm_x
    if sensor_height_mm is not None and height > 0:
        pixel_pitch_mm_y = float(sensor_height_mm) / float(height)
        focal_mm_y = fy * pixel_pitch_mm_y

    return CameraPhysicalMetadata(
        fx_px=fx,
        fy_px=fy,
        cx_px=cx,
        cy_px=cy,
        width=width,
        height=height,
        model=model,
        pixel_pitch_mm_x=_float_or_none(pixel_pitch_mm_x),
        pixel_pitch_mm_y=_float_or_none(pixel_pitch_mm_y),
        focal_mm_x=_float_or_none(focal_mm_x),
        focal_mm_y=_float_or_none(focal_mm_y),
    )


def camera_center_from_extrinsic(extr) -> np.ndarray:
    R = qvec2rotmat(extr.qvec)
    return (-R.T @ np.asarray(extr.tvec, dtype=np.float64)).astype(np.float64)


def pixel_pitch_from_sensor(sensor_size_mm: float, image_size_px: int) -> float:
    return float(sensor_size_mm) / max(float(image_size_px), EPS)


def focal_px_from_physical(focal_mm: float, pixel_pitch_mm: float) -> float:
    return float(focal_mm) / max(float(pixel_pitch_mm), EPS)


def focal_mm_from_pixel(focal_px: float, pixel_pitch_mm: float) -> float:
    return float(focal_px) * float(pixel_pitch_mm)


def pixel_angular_resolution_rad(focal_px: float) -> float:
    return float(math.atan2(1.0, max(float(focal_px), EPS)))


def required_baseline_for_depth_resolution(
    z_ref: float,
    focal_px: float,
    target_depth_step: float,
    *,
    disparity_threshold_px: float = 1.0,
) -> float:
    z_ref = float(z_ref)
    focal_px = float(focal_px)
    target_depth_step = float(target_depth_step)
    return float(disparity_threshold_px * z_ref * z_ref / max(focal_px * target_depth_step, EPS))


def required_opening_angle_for_depth_resolution(
    z_ref: float,
    focal_px: float,
    target_depth_step: float,
    *,
    disparity_threshold_px: float = 1.0,
) -> float:
    baseline = required_baseline_for_depth_resolution(
        z_ref=z_ref,
        focal_px=focal_px,
        target_depth_step=target_depth_step,
        disparity_threshold_px=disparity_threshold_px,
    )
    return float(2.0 * math.atan2(0.5 * baseline, max(float(z_ref), EPS)))


def depth_step_from_baseline(
    z_ref: float,
    focal_px: float,
    baseline_perp_m: float,
    *,
    disparity_threshold_px: float = 1.0,
) -> float:
    z_ref = float(z_ref)
    focal_px = float(focal_px)
    baseline_perp_m = float(baseline_perp_m)
    return float(disparity_threshold_px * z_ref * z_ref / max(focal_px * baseline_perp_m, EPS))


def lateral_step_from_depth(
    z_ref: float,
    focal_px: float,
    *,
    disparity_threshold_px: float = 1.0,
) -> float:
    z_ref = float(z_ref)
    focal_px = float(focal_px)
    return float(disparity_threshold_px * z_ref / max(focal_px, EPS))


def global_diagonal_from_steps(lateral_step: float, depth_step: float) -> float:
    lateral_step = float(lateral_step)
    depth_step = float(depth_step)
    return float(math.sqrt(2.0 * lateral_step * lateral_step + depth_step * depth_step))


def pair_resolution_metrics(
    point_xyz: np.ndarray,
    center_i: np.ndarray,
    center_j: np.ndarray,
    depth_i: float,
    depth_j: float,
    focal_i_px: float,
    focal_j_px: float,
    *,
    disparity_threshold_px: float = 1.0,
) -> PairResolutionMetrics:
    point_xyz = np.asarray(point_xyz, dtype=np.float64)
    center_i = np.asarray(center_i, dtype=np.float64)
    center_j = np.asarray(center_j, dtype=np.float64)
    depth_i = float(depth_i)
    depth_j = float(depth_j)
    ray_i = point_xyz - center_i
    ray_j = point_xyz - center_j
    norm_i = np.linalg.norm(ray_i)
    norm_j = np.linalg.norm(ray_j)
    if norm_i <= EPS or norm_j <= EPS:
        return PairResolutionMetrics(0.0, float("inf"), float("inf"), float("inf"), 0.0, 0.0, 0.0, 0.0, 0.0)
    dir_i = ray_i / norm_i
    dir_j = ray_j / norm_j
    cos_phi = float(np.clip(np.dot(dir_i, dir_j), -1.0, 1.0))
    full_angle_rad = float(math.acos(cos_phi))
    baseline_vec = center_j - center_i
    baseline_m = float(np.linalg.norm(baseline_vec))
    ray_mid = dir_i + dir_j
    ray_mid_norm = np.linalg.norm(ray_mid)
    if ray_mid_norm <= EPS:
        ray_mid = dir_i
        ray_mid_norm = np.linalg.norm(ray_mid)
    ray_mid = ray_mid / max(ray_mid_norm, EPS)
    baseline_perp = baseline_vec - float(np.dot(baseline_vec, ray_mid)) * ray_mid
    baseline_perp_m = float(np.linalg.norm(baseline_perp))
    z_ref = float(0.5 * (depth_i + depth_j))
    f_eff_px = float(math.sqrt(max(float(focal_i_px) * float(focal_j_px), EPS)))
    disparity_px = float(f_eff_px * baseline_perp_m / max(z_ref, EPS))
    depth_step = depth_step_from_baseline(
        z_ref=z_ref,
        focal_px=f_eff_px,
        baseline_perp_m=baseline_perp_m,
        disparity_threshold_px=disparity_threshold_px,
    )
    lateral_step = lateral_step_from_depth(
        z_ref=z_ref,
        focal_px=f_eff_px,
        disparity_threshold_px=disparity_threshold_px,
    )
    diag_3d = global_diagonal_from_steps(lateral_step, depth_step)
    return PairResolutionMetrics(
        disparity_px=disparity_px,
        min_depth_step=depth_step,
        lateral_step=lateral_step,
        diag_3d=diag_3d,
        full_angle_rad=full_angle_rad,
        baseline_m=baseline_m,
        baseline_perp_m=baseline_perp_m,
        z_ref=z_ref,
        f_eff_px=f_eff_px,
    )


def depth_clusters_1d(
    z_values: Iterable[float],
    depth_resolution: float,
    *,
    gap_multiplier: float = 1.5,
    min_cluster_size: int = 4,
) -> List[np.ndarray]:
    z = np.asarray(list(z_values), dtype=np.float64)
    z = z[np.isfinite(z)]
    if z.size == 0:
        return []
    z.sort()
    gap_threshold = max(float(depth_resolution) * float(gap_multiplier), EPS)
    clusters: List[List[float]] = [[float(z[0])]]
    for value in z[1:]:
        if float(value) - clusters[-1][-1] > gap_threshold:
            clusters.append([float(value)])
        else:
            clusters[-1].append(float(value))
    merged: List[np.ndarray] = []
    for cluster in clusters:
        arr = np.asarray(cluster, dtype=np.float64)
        if arr.size < min_cluster_size and merged:
            merged[-1] = np.concatenate([merged[-1], arr])
        else:
            merged.append(arr)
    return merged


def _build_point_observations(point_pack: dict) -> List[List[Tuple[int, float]]]:
    n_points = int(np.asarray(point_pack["pt_xyz"]).shape[0])
    vis_pts_ptr = np.asarray(point_pack["vis_pts_ptr"], dtype=np.int64)
    vis_pts_idx = np.asarray(point_pack["vis_pts_idx"], dtype=np.int64)
    vis_z_ptr = np.asarray(point_pack["vis_z_ptr"], dtype=np.int64)
    vis_z_val = np.asarray(point_pack["vis_z_val"], dtype=np.float64)
    observations: List[List[Tuple[int, float]]] = [[] for _ in range(n_points)]
    for view_idx in range(len(vis_pts_ptr) - 1):
        p_start = int(vis_pts_ptr[view_idx])
        p_end = int(vis_pts_ptr[view_idx + 1])
        z_start = int(vis_z_ptr[view_idx])
        z_end = int(vis_z_ptr[view_idx + 1])
        pts = vis_pts_idx[p_start:p_end]
        depths = vis_z_val[z_start:z_end]
        for pt_idx, depth in zip(pts.tolist(), depths.tolist()):
            observations[int(pt_idx)].append((view_idx, float(depth)))
    return observations


def build_physical_point_metrics(
    *,
    image_ids: List[int],
    cam_extrinsics,
    cam_intrinsics,
    point_pack: dict,
    disparity_threshold_px: float = 1.0,
    max_pairs_per_point: int = 16,
    rng: np.random.RandomState | None = None,
) -> dict:
    if cam_intrinsics is None:
        return {
            "pt_depth_res": np.zeros(point_pack["pt_xyz"].shape[0], dtype=np.float32),
            "pt_lateral_res": np.zeros(point_pack["pt_xyz"].shape[0], dtype=np.float32),
            "pt_res_diag": np.zeros(point_pack["pt_xyz"].shape[0], dtype=np.float32),
            "pt_best_disp_px": np.zeros(point_pack["pt_xyz"].shape[0], dtype=np.float32),
            "pt_best_parallax_deg": np.zeros(point_pack["pt_xyz"].shape[0], dtype=np.float32),
            "physical_summary": {"enabled": False, "reason": "cam_intrinsics_missing"},
        }

    centers = {
        iid: camera_center_from_extrinsic(cam_extrinsics[iid])
        for iid in image_ids
    }
    intr_meta = {
        iid: _resolve_intrinsic_meta(cam_intrinsics, cam_extrinsics[iid], iid)
        for iid in image_ids
    }
    observations = _build_point_observations(point_pack)
    n_points = int(point_pack["pt_xyz"].shape[0])
    pt_depth_res = np.full(n_points, np.inf, dtype=np.float64)
    pt_lateral_res = np.full(n_points, np.inf, dtype=np.float64)
    pt_res_diag = np.full(n_points, np.inf, dtype=np.float64)
    pt_best_disp = np.zeros(n_points, dtype=np.float64)
    pt_best_parallax = np.zeros(n_points, dtype=np.float64)
    all_disp = []
    all_depth_step = []
    all_diag = []

    point_xyz = np.asarray(point_pack["pt_xyz"], dtype=np.float64)
    for pt_idx, obs in enumerate(observations):
        if len(obs) < 2:
            continue
        pair_indices = list(combinations(range(len(obs)), 2))
        if len(pair_indices) > max_pairs_per_point:
            if rng is None:
                pair_indices = pair_indices[:max_pairs_per_point]
            else:
                pick = rng.choice(len(pair_indices), max_pairs_per_point, replace=False)
                pair_indices = [pair_indices[int(i)] for i in pick.tolist()]
        best_pair = None
        for oi, oj in pair_indices:
            view_i, depth_i = obs[oi]
            view_j, depth_j = obs[oj]
            iid_i = image_ids[view_i]
            iid_j = image_ids[view_j]
            metrics = pair_resolution_metrics(
                point_xyz[pt_idx],
                centers[iid_i],
                centers[iid_j],
                depth_i,
                depth_j,
                intr_meta[iid_i].f_eff_px,
                intr_meta[iid_j].f_eff_px,
                disparity_threshold_px=disparity_threshold_px,
            )
            if not np.isfinite(metrics.min_depth_step):
                continue
            all_disp.append(metrics.disparity_px)
            all_depth_step.append(metrics.min_depth_step)
            all_diag.append(metrics.diag_3d)
            if best_pair is None or metrics.min_depth_step < best_pair.min_depth_step:
                best_pair = metrics
        if best_pair is None:
            continue
        pt_depth_res[pt_idx] = best_pair.min_depth_step
        pt_lateral_res[pt_idx] = best_pair.lateral_step
        pt_res_diag[pt_idx] = best_pair.diag_3d
        pt_best_disp[pt_idx] = best_pair.disparity_px
        pt_best_parallax[pt_idx] = math.degrees(best_pair.full_angle_rad)

    def _finite_summary(values: np.ndarray, label: str) -> dict:
        vals = np.asarray(values, dtype=np.float64)
        vals = vals[np.isfinite(vals) & (vals > 0)]
        if vals.size == 0:
            return {f"{label}_p50": None, f"{label}_p90": None, f"{label}_p95": None}
        return {
            f"{label}_p50": float(np.percentile(vals, 50)),
            f"{label}_p90": float(np.percentile(vals, 90)),
            f"{label}_p95": float(np.percentile(vals, 95)),
        }

    z_median = np.array([
        float(np.median(v)) if len(v) else np.nan
        for v in point_pack.get("point_depth_lists", [])
    ], dtype=np.float64)
    z_valid = z_median[np.isfinite(z_median) & (z_median > 0)]
    physical_summary = {
        "enabled": True,
        "disparity_threshold_px": float(disparity_threshold_px),
        "num_points": int(n_points),
        "num_points_with_pairs": int(np.count_nonzero(np.isfinite(pt_depth_res))),
        "depth_range_m_p05": float(np.percentile(z_valid, 5)) if z_valid.size else None,
        "depth_range_m_p95": float(np.percentile(z_valid, 95)) if z_valid.size else None,
    }
    physical_summary.update(_finite_summary(np.asarray(all_disp, dtype=np.float64), "disparity_px"))
    physical_summary.update(_finite_summary(pt_depth_res, "depth_res_m"))
    physical_summary.update(_finite_summary(pt_res_diag, "diag_res_m"))
    physical_summary.update(_finite_summary(pt_best_parallax, "parallax_deg"))

    return {
        "pt_depth_res": np.asarray(np.nan_to_num(pt_depth_res, nan=0.0, posinf=0.0), dtype=np.float32),
        "pt_lateral_res": np.asarray(np.nan_to_num(pt_lateral_res, nan=0.0, posinf=0.0), dtype=np.float32),
        "pt_res_diag": np.asarray(np.nan_to_num(pt_res_diag, nan=0.0, posinf=0.0), dtype=np.float32),
        "pt_best_disp_px": np.asarray(np.nan_to_num(pt_best_disp, nan=0.0, posinf=0.0), dtype=np.float32),
        "pt_best_parallax_deg": np.asarray(np.nan_to_num(pt_best_parallax, nan=0.0, posinf=0.0), dtype=np.float32),
        "physical_summary": physical_summary,
    }



def camera_physical_from_fov(
    *,
    width: int,
    height: int,
    camera_angle_x_rad: float | None = None,
    camera_angle_y_rad: float | None = None,
) -> CameraPhysicalMetadata:
    width = int(width)
    height = int(height)
    if camera_angle_x_rad is None and camera_angle_y_rad is None:
        raise ValueError("At least one FOV angle must be provided for synthetic-camera conversion")
    if camera_angle_x_rad is not None:
        fx = 0.5 * float(width) / max(math.tan(0.5 * float(camera_angle_x_rad)), EPS)
    else:
        fx = None
    if camera_angle_y_rad is not None:
        fy = 0.5 * float(height) / max(math.tan(0.5 * float(camera_angle_y_rad)), EPS)
    else:
        fy = None
    if fx is None:
        fx = float(fy)
    if fy is None:
        fy = float(fx)
    return CameraPhysicalMetadata(
        fx_px=float(fx),
        fy_px=float(fy),
        cx_px=0.5 * float(width),
        cy_px=0.5 * float(height),
        width=width,
        height=height,
        model="FOV_SYNTHETIC",
    )



def camera_physical_from_hwf(height: float, width: float, focal_px: float) -> CameraPhysicalMetadata:
    return CameraPhysicalMetadata(
        fx_px=float(focal_px),
        fy_px=float(focal_px),
        cx_px=0.5 * float(width),
        cy_px=0.5 * float(height),
        width=int(round(float(width))),
        height=int(round(float(height))),
        model="HWF",
    )



def _normal_pdf_1d(x: np.ndarray, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)[:, None]
    mean = np.asarray(mean, dtype=np.float64)[None, :]
    var = np.asarray(var, dtype=np.float64)[None, :]
    coef = 1.0 / np.sqrt(2.0 * math.pi * np.maximum(var, EPS))
    expo = np.exp(-0.5 * ((x - mean) ** 2) / np.maximum(var, EPS))
    return coef * expo



def _fit_gmm_1d_numpy(
    x: np.ndarray,
    n_components: int,
    *,
    reg_var: float,
    max_iters: int = 64,
    tol: float = 1e-6,
) -> dict:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n = x.size
    if n == 0:
        raise ValueError("empty input for 1D GMM")
    n_components = int(max(1, min(int(n_components), n)))
    x_sorted = np.sort(x)
    if n_components == 1:
        mean = np.array([float(np.mean(x_sorted))], dtype=np.float64)
        var = np.array([max(float(np.var(x_sorted)), reg_var)], dtype=np.float64)
        weight = np.array([1.0], dtype=np.float64)
        pdf = _normal_pdf_1d(x_sorted, mean, var)
        loglik = float(np.sum(np.log(np.maximum(pdf[:, 0], EPS))))
        resp = np.ones((n, 1), dtype=np.float64)
        labels = np.zeros(n, dtype=np.int32)
        return {
            "weights": weight,
            "means": mean,
            "vars": var,
            "resp": resp,
            "labels": labels,
            "loglik": loglik,
        }

    quantiles = np.linspace(0.0, 100.0, n_components + 2)[1:-1]
    means = np.percentile(x_sorted, quantiles).astype(np.float64)
    weights = np.full(n_components, 1.0 / n_components, dtype=np.float64)
    global_var = max(float(np.var(x_sorted)), reg_var)
    vars_ = np.full(n_components, global_var, dtype=np.float64)
    prev_loglik = -np.inf

    for _ in range(max_iters):
        pdf = _normal_pdf_1d(x_sorted, means, vars_)
        weighted = pdf * weights[None, :]
        denom = np.maximum(np.sum(weighted, axis=1, keepdims=True), EPS)
        resp = weighted / denom
        Nk = np.maximum(resp.sum(axis=0), EPS)
        weights = Nk / float(n)
        means = (resp * x_sorted[:, None]).sum(axis=0) / Nk
        vars_ = (resp * ((x_sorted[:, None] - means[None, :]) ** 2)).sum(axis=0) / Nk
        vars_ = np.maximum(vars_, reg_var)
        pdf = _normal_pdf_1d(x_sorted, means, vars_)
        weighted = pdf * weights[None, :]
        loglik = float(np.sum(np.log(np.maximum(np.sum(weighted, axis=1), EPS))))
        if abs(loglik - prev_loglik) <= tol:
            break
        prev_loglik = loglik

    order = np.argsort(means)
    means = means[order]
    vars_ = vars_[order]
    weights = weights[order]
    pdf = _normal_pdf_1d(x_sorted, means, vars_)
    weighted = pdf * weights[None, :]
    resp = weighted / np.maximum(np.sum(weighted, axis=1, keepdims=True), EPS)
    labels = np.argmax(resp, axis=1).astype(np.int32)
    return {
        "weights": weights,
        "means": means,
        "vars": vars_,
        "resp": resp,
        "labels": labels,
        "loglik": float(np.sum(np.log(np.maximum(np.sum(weighted, axis=1), EPS)))),
    }



def depth_clusters_1d_gmm(
    z_values: Iterable[float],
    depth_resolution: float,
    *,
    max_components: int = 3,
    bic_improve_min: float = 6.0,
    min_cluster_size: int = 4,
    mean_separation_mul: float = 1.0,
) -> List[np.ndarray]:
    z = np.asarray(list(z_values), dtype=np.float64)
    z = z[np.isfinite(z)]
    if z.size == 0:
        return []
    if z.size < max(2 * min_cluster_size, 8):
        return [np.sort(z)]
    z_sorted = np.sort(z)
    reg_var = max((0.35 * float(depth_resolution)) ** 2, EPS)
    best = None
    one_comp = None
    for k in range(1, max(1, int(max_components)) + 1):
        fit = _fit_gmm_1d_numpy(z_sorted, k, reg_var=reg_var)
        n_params = 3 * int(k) - 1
        bic = -2.0 * fit["loglik"] + n_params * math.log(max(z_sorted.size, 2))
        fit["bic"] = float(bic)
        if k == 1:
            one_comp = fit
        if best is None or bic < best["bic"]:
            best = fit
    if best is None:
        return [z_sorted]
    bic_gain = float(one_comp["bic"] - best["bic"]) if one_comp is not None else 0.0
    if best["means"].size <= 1 or bic_gain < float(bic_improve_min):
        return [z_sorted]

    labels = np.asarray(best["labels"], dtype=np.int32)
    means = np.asarray(best["means"], dtype=np.float64)
    vars_ = np.asarray(best["vars"], dtype=np.float64)
    weights = np.asarray(best["weights"], dtype=np.float64)

    components = []
    for comp_idx in range(means.size):
        comp = z_sorted[labels == comp_idx]
        if comp.size == 0:
            continue
        components.append({
            "mean": float(means[comp_idx]),
            "var": float(vars_[comp_idx]),
            "weight": float(weights[comp_idx]),
            "values": np.asarray(comp, dtype=np.float64),
        })
    if len(components) <= 1:
        return [z_sorted]

    merged = [components[0]]
    sep_thr = max(float(mean_separation_mul) * float(depth_resolution), EPS)
    for comp in components[1:]:
        prev = merged[-1]
        gap = float(comp["mean"] - prev["mean"])
        if gap < sep_thr or comp["values"].size < min_cluster_size:
            joined = np.concatenate([prev["values"], comp["values"]])
            prev["values"] = np.sort(joined)
            prev["mean"] = float(np.mean(joined))
            prev["var"] = float(max(np.var(joined), reg_var))
            prev["weight"] += comp["weight"]
        else:
            merged.append(comp)
    cleaned = []
    for comp in merged:
        if comp["values"].size < min_cluster_size and cleaned:
            cleaned[-1] = np.sort(np.concatenate([cleaned[-1], comp["values"]]))
        else:
            cleaned.append(np.sort(comp["values"]))
    return cleaned if len(cleaned) >= 2 else [z_sorted]



def depth_clusters_hybrid_1d(
    z_values: Iterable[float],
    depth_resolution: float,
    *,
    gap_multiplier: float = 1.5,
    min_cluster_size: int = 4,
    use_gmm: bool = True,
    gmm_max_components: int = 3,
    gmm_bic_improve_min: float = 6.0,
) -> List[np.ndarray]:
    clusters = depth_clusters_1d(
        z_values,
        depth_resolution=depth_resolution,
        gap_multiplier=gap_multiplier,
        min_cluster_size=min_cluster_size,
    )
    if len(clusters) >= 2 or not use_gmm:
        return clusters
    gmm_clusters = depth_clusters_1d_gmm(
        z_values,
        depth_resolution=depth_resolution,
        max_components=gmm_max_components,
        bic_improve_min=gmm_bic_improve_min,
        min_cluster_size=min_cluster_size,
        mean_separation_mul=max(0.75, gap_multiplier * 0.5),
    )
    return gmm_clusters if len(gmm_clusters) >= len(clusters) else clusters



def _resolve_intrinsic_meta(cam_intrinsics, extr, image_id: int) -> CameraPhysicalMetadata:
    if isinstance(cam_intrinsics, dict):
        if hasattr(extr, 'camera_id') and extr.camera_id in cam_intrinsics:
            source = cam_intrinsics[extr.camera_id]
        elif image_id in cam_intrinsics:
            source = cam_intrinsics[image_id]
        else:
            source = cam_intrinsics
    else:
        source = cam_intrinsics
    if isinstance(source, CameraPhysicalMetadata):
        return source
    if isinstance(source, dict):
        if 'fx_px' in source or 'fy_px' in source:
            return CameraPhysicalMetadata(
                fx_px=float(source.get('fx_px', source.get('fy_px', 0.0))),
                fy_px=float(source.get('fy_px', source.get('fx_px', 0.0))),
                cx_px=_float_or_none(source.get('cx_px')),
                cy_px=_float_or_none(source.get('cy_px')),
                width=int(source.get('width', 0)),
                height=int(source.get('height', 0)),
                model=str(source.get('model', 'DICT')),
            )
        if 'camera_angle_x' in source or 'camera_angle_y' in source:
            return camera_physical_from_fov(
                width=int(source.get('width', 0)),
                height=int(source.get('height', 0)),
                camera_angle_x_rad=source.get('camera_angle_x'),
                camera_angle_y_rad=source.get('camera_angle_y'),
            )
        if 'focal_px' in source and 'width' in source and 'height' in source:
            return camera_physical_from_hwf(source['height'], source['width'], source['focal_px'])
    return camera_physical_from_colmap(source)



def build_physical_pair_quality_matrix(
    *,
    image_ids: List[int],
    cam_extrinsics,
    cam_intrinsics,
    point_pack: dict,
    disparity_threshold_px: float = 1.0,
    shared_sample: int = 200,
    rng: np.random.RandomState | None = None,
    reduce: str = 'median',
) -> Tuple[np.ndarray, dict]:
    if reduce not in {'median', 'mean', 'p75'}:
        raise ValueError(
            f"physical pair reduce must be one of ['median', 'mean', 'p75'], got {reduce!r}"
        )
    n_views = len(image_ids)
    baseline = np.zeros((n_views, n_views), dtype=np.float64)
    pair_depth_res = np.full((n_views, n_views), np.inf, dtype=np.float64)
    centers = {iid: camera_center_from_extrinsic(cam_extrinsics[iid]) for iid in image_ids}
    intr_meta = {iid: _resolve_intrinsic_meta(cam_intrinsics, cam_extrinsics[iid], iid) for iid in image_ids}
    vis_sets = point_pack['vis_sets']
    depths_list = point_pack['depths_list']
    pt_xyz = np.asarray(point_pack['pt_xyz'], dtype=np.float64)
    quality_values = []
    depth_res_values = []
    disp_values = []
    for i in range(n_views):
        for j in range(i + 1, n_views):
            shared = list(vis_sets[i] & vis_sets[j])
            if not shared:
                continue
            if shared_sample > 0 and len(shared) > shared_sample:
                if rng is None:
                    shared = shared[:shared_sample]
                else:
                    shared = rng.choice(np.asarray(shared, dtype=np.int64), shared_sample, replace=False).tolist()
            q_vals = []
            dz_vals = []
            d_vals = []
            for pt_idx in shared:
                depth_i = depths_list[i].get(pt_idx)
                depth_j = depths_list[j].get(pt_idx)
                if depth_i is None or depth_j is None:
                    continue
                metrics = pair_resolution_metrics(
                    pt_xyz[int(pt_idx)],
                    centers[image_ids[i]],
                    centers[image_ids[j]],
                    depth_i,
                    depth_j,
                    intr_meta[image_ids[i]].f_eff_px,
                    intr_meta[image_ids[j]].f_eff_px,
                    disparity_threshold_px=disparity_threshold_px,
                )
                if not np.isfinite(metrics.min_depth_step):
                    continue
                q_vals.append(float(metrics.disparity_px / max(float(disparity_threshold_px), EPS)))
                dz_vals.append(float(metrics.min_depth_step))
                d_vals.append(float(metrics.disparity_px))
            if not q_vals:
                continue
            q_arr = np.asarray(q_vals, dtype=np.float64)
            dz_arr = np.asarray(dz_vals, dtype=np.float64)
            if reduce == 'mean':
                q_val = float(np.mean(q_arr))
                dz_val = float(np.mean(dz_arr))
            elif reduce == 'p75':
                q_val = float(np.percentile(q_arr, 75))
                dz_val = float(np.percentile(dz_arr, 25))
            else:
                q_val = float(np.median(q_arr))
                dz_val = float(np.median(dz_arr))
            q_norm = float(q_val / (1.0 + q_val))
            baseline[i, j] = baseline[j, i] = q_norm
            pair_depth_res[i, j] = pair_depth_res[j, i] = dz_val
            quality_values.extend(q_norm for _ in range(len(q_arr)))
            depth_res_values.extend(dz_vals)
            disp_values.extend(d_vals)
    diagnostics = {
        'enabled': True,
        'reduce': reduce,
        'pair_quality_p50': float(np.percentile(quality_values, 50)) if quality_values else 0.0,
        'pair_quality_p90': float(np.percentile(quality_values, 90)) if quality_values else 0.0,
        'pair_depth_res_m_p50': float(np.percentile(depth_res_values, 50)) if depth_res_values else None,
        'pair_disparity_px_p50': float(np.percentile(disp_values, 50)) if disp_values else None,
    }
    return baseline, diagnostics
