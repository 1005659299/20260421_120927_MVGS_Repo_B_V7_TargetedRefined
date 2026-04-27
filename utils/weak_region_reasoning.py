from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


EPS = 1e-8


@dataclass
class WeakRegionEvidence:
    photo_var: float
    mean_intensity: float
    grad_p95: float
    ray_block_ratio: float
    depth_cluster_count: int
    layer_gap_m: float
    z_median_m: float
    voxel_diag_m: float
    hotspot_radius_px: float
    f_px: float
    angular_gap_deg: float


def _clip01(value: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return float(max(0.0, min(1.0, (float(value) - lo) / (hi - lo))))


def classify_weak_region(ev: WeakRegionEvidence) -> dict:
    specular_score = (
        0.35 * _clip01(ev.photo_var, 0.02, 0.20)
        + 0.20 * _clip01(ev.mean_intensity, 0.55, 0.98)
        + 0.20 * _clip01(ev.grad_p95, 0.10, 0.80)
        + 0.15 * (1.0 - _clip01(ev.ray_block_ratio, 0.05, 0.90))
        + 0.10 * (1.0 - _clip01(ev.depth_cluster_count, 1.0, 2.0))
    )
    occlusion_score = (
        0.40 * _clip01(ev.ray_block_ratio, 0.10, 0.95)
        + 0.25 * _clip01(ev.depth_cluster_count, 1.0, 3.0)
        + 0.20 * _clip01(ev.layer_gap_m / max(ev.voxel_diag_m, EPS), 0.5, 4.0)
        + 0.15 * (1.0 - _clip01(ev.photo_var, 0.02, 0.20))
    )
    weak_texture_score = (
        0.45 * (1.0 - _clip01(ev.grad_p95, 0.05, 0.50))
        + 0.35 * (1.0 - _clip01(ev.photo_var, 0.01, 0.10))
        + 0.20 * (1.0 - _clip01(ev.mean_intensity, 0.15, 0.85))
    )
    scores = {
        "specular": float(specular_score),
        "occlusion": float(occlusion_score),
        "weak_texture": float(weak_texture_score),
    }
    label = max(scores.items(), key=lambda kv: kv[1])[0]
    return {"label": label, "scores": scores}


def specular_step_angle_deg(hotspot_radius_px: float, f_px: float, samples_per_lobe: float = 3.0) -> float:
    sigma_deg = math.degrees(max(float(hotspot_radius_px), 1.0) / max(float(f_px), EPS))
    step = sigma_deg / max(float(samples_per_lobe), 1.0)
    return float(max(0.25, min(3.0, step)))



def occlusion_step_angle_deg(z_median_m: float, voxel_diag_m: float, eta: float = 0.75) -> float:
    step = math.degrees(float(eta) * float(voxel_diag_m) / max(float(z_median_m), EPS))
    return float(max(0.25, min(5.0, step)))



def required_total_cameras(angular_gap_deg: float, step_angle_deg: float, max_total: int = 8) -> int:
    total = int(math.ceil(max(float(angular_gap_deg), 0.0) / max(float(step_angle_deg), EPS))) + 1
    return int(max(2, min(max_total, total)))



def narrow_baseline_plan(ev: WeakRegionEvidence) -> dict:
    cls = classify_weak_region(ev)
    label = cls["label"]
    if label == "specular":
        step_angle = specular_step_angle_deg(ev.hotspot_radius_px, ev.f_px)
    elif label == "occlusion":
        step_angle = occlusion_step_angle_deg(ev.z_median_m, ev.voxel_diag_m)
    else:
        step_angle = max(
            specular_step_angle_deg(ev.hotspot_radius_px, ev.f_px),
            occlusion_step_angle_deg(ev.z_median_m, ev.voxel_diag_m),
        )
    total = required_total_cameras(ev.angular_gap_deg, step_angle)
    return {
        "label": label,
        "scores": cls["scores"],
        "step_angle_deg": float(step_angle),
        "total_cameras": int(total),
        "additional_cameras": int(max(total - 1, 0)),
        "linked_to_multilayer_voxel": bool(ev.depth_cluster_count >= 2),
    }



def rgb_to_luma(rgb_samples) -> np.ndarray:
    rgb = np.asarray(rgb_samples, dtype=np.float64)
    if rgb.size == 0:
        return np.zeros(0, dtype=np.float64)
    rgb = np.reshape(rgb, (-1, 3))
    return np.dot(rgb, np.array([0.299, 0.587, 0.114], dtype=np.float64))



def robust_photo_var_stats(rgb_samples, trim_ratio: float = 0.10) -> dict:
    luma = rgb_to_luma(rgb_samples)
    if luma.size == 0:
        return {"photo_var": 0.0, "mean_intensity": 0.0}
    trim_ratio = float(max(0.0, min(0.45, trim_ratio)))
    if trim_ratio > 0.0 and luma.size >= 5:
        lo = np.quantile(luma, trim_ratio)
        hi = np.quantile(luma, 1.0 - trim_ratio)
        kept = luma[(luma >= lo) & (luma <= hi)]
        if kept.size >= 3:
            luma = kept
    return {
        "photo_var": float(np.var(luma)),
        "mean_intensity": float(np.mean(luma)),
    }



def robust_grad_p95(grad_samples) -> float:
    grad = np.asarray(grad_samples, dtype=np.float64).reshape(-1)
    grad = grad[np.isfinite(grad)]
    if grad.size == 0:
        return 0.0
    return float(np.percentile(grad, 95))



def build_weak_region_evidence_from_samples(
    *,
    rgb_samples,
    grad_samples,
    ray_block_ratio: float,
    depth_cluster_count: int,
    layer_gap_m: float,
    z_median_m: float,
    voxel_diag_m: float,
    hotspot_radius_px: float,
    f_px: float,
    angular_gap_deg: float,
) -> WeakRegionEvidence:
    photo = robust_photo_var_stats(rgb_samples)
    return WeakRegionEvidence(
        photo_var=photo["photo_var"],
        mean_intensity=photo["mean_intensity"],
        grad_p95=robust_grad_p95(grad_samples),
        ray_block_ratio=float(ray_block_ratio),
        depth_cluster_count=int(depth_cluster_count),
        layer_gap_m=float(layer_gap_m),
        z_median_m=float(z_median_m),
        voxel_diag_m=float(voxel_diag_m),
        hotspot_radius_px=float(hotspot_radius_px),
        f_px=float(f_px),
        angular_gap_deg=float(angular_gap_deg),
    )
