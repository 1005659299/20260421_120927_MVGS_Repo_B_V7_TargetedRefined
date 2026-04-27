from __future__ import annotations

import argparse
import shlex

PHYSICAL_PAIR_REDUCE_CHOICES = ("median", "mean", "p75")


def _bool_opt(name: str, value: bool) -> str:
    return f" --{name}" if bool(value) else f" --no-{name}"


def _opt_path(name: str, value: str) -> str:
    return f" --{name} {shlex.quote(str(value))}" if value else ""


def add_vf_offline_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    bool_action = argparse.BooleanOptionalAction
    parser.add_argument(
        "--vf_backend",
        type=str,
        default="exact_csr_numpy",
        choices=["exact_csr_numpy", "exact_numba", "packed_bitset"],
    )
    parser.add_argument("--vf_enable_point_score", action=bool_action, default=False)
    parser.add_argument("--vf_enable_region", action=bool_action, default=False)
    parser.add_argument("--vf_enable_obs_cap", action=bool_action, default=False)
    parser.add_argument("--vf_enable_viewdep_guard", action=bool_action, default=False)
    parser.add_argument("--vf_enable_shadow", action=bool_action, default=False)
    parser.add_argument("--vf_enable_shadow_guard", action=bool_action, default=False)
    parser.add_argument("--vf_enable_split_safe_voxel", action=bool_action, default=False)
    parser.add_argument("--vf_enable_physical_split", action=bool_action, default=False)
    parser.add_argument("--vf_enable_physical_pair", action=bool_action, default=False)
    parser.add_argument("--vf_phys_delta_px", type=float, default=1.0)
    parser.add_argument("--vf_phys_gap_mul", type=float, default=1.5)
    parser.add_argument("--vf_phys_diag_mul", type=float, default=1.25)
    parser.add_argument("--vf_phys_min_cluster_size", type=int, default=4)
    parser.add_argument("--vf_phys_use_gmm", action=bool_action, default=True)
    parser.add_argument("--vf_phys_gmm_max_components", type=int, default=3)
    parser.add_argument("--vf_phys_gmm_bic_gain", type=float, default=6.0)
    parser.add_argument("--vf_phys_split_blackhole_guard", action=bool_action, default=True)
    parser.add_argument(
        "--vf_phys_pair_reduce",
        type=str,
        default="median",
        choices=list(PHYSICAL_PAIR_REDUCE_CHOICES),
    )
    parser.add_argument("--vf_mask_path", type=str, default="")
    parser.add_argument("--vf_camera_mask_path", type=str, default="")
    parser.add_argument("--vf_edge_margin_px", type=int, default=15)
    parser.add_argument("--images_root", type=str, default="")
    return parser



def build_vf_config_from_args(args):
    from utils.view_selection import VFConfig

    return VFConfig(
        backend=args.vf_backend,
        enable_point_score=args.vf_enable_point_score,
        enable_region=args.vf_enable_region,
        enable_obs_cap=args.vf_enable_obs_cap,
        enable_viewdep_guard=args.vf_enable_viewdep_guard,
        enable_shadow=args.vf_enable_shadow,
        enable_shadow_guard=args.vf_enable_shadow_guard,
        enable_split_safe_voxel=args.vf_enable_split_safe_voxel,
        enable_physical_split=args.vf_enable_physical_split,
        enable_physical_pair=args.vf_enable_physical_pair,
        phys_delta_px=args.vf_phys_delta_px,
        phys_gap_mul=args.vf_phys_gap_mul,
        phys_diag_mul=args.vf_phys_diag_mul,
        phys_min_cluster_size=args.vf_phys_min_cluster_size,
        phys_use_gmm=args.vf_phys_use_gmm,
        phys_gmm_max_components=args.vf_phys_gmm_max_components,
        phys_gmm_bic_gain=args.vf_phys_gmm_bic_gain,
        phys_split_blackhole_guard=args.vf_phys_split_blackhole_guard,
        physical_pair_reduce=args.vf_phys_pair_reduce,
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
        delta=args.delta,
        edge_margin_px=args.vf_edge_margin_px,
    )



def vf_offline_args_to_cmd(args) -> str:
    return (
        f" --vf_backend {args.vf_backend}"
        f"{_bool_opt('vf_enable_point_score', args.vf_enable_point_score)}"
        f"{_bool_opt('vf_enable_region', args.vf_enable_region)}"
        f"{_bool_opt('vf_enable_obs_cap', args.vf_enable_obs_cap)}"
        f"{_bool_opt('vf_enable_viewdep_guard', args.vf_enable_viewdep_guard)}"
        f"{_bool_opt('vf_enable_shadow', args.vf_enable_shadow)}"
        f"{_bool_opt('vf_enable_shadow_guard', args.vf_enable_shadow_guard)}"
        f"{_bool_opt('vf_enable_split_safe_voxel', args.vf_enable_split_safe_voxel)}"
        f"{_bool_opt('vf_enable_physical_split', args.vf_enable_physical_split)}"
        f"{_bool_opt('vf_enable_physical_pair', args.vf_enable_physical_pair)}"
        f"{_bool_opt('vf_phys_use_gmm', args.vf_phys_use_gmm)}"
        f"{_bool_opt('vf_phys_split_blackhole_guard', args.vf_phys_split_blackhole_guard)}"
        f" --vf_phys_delta_px {args.vf_phys_delta_px}"
        f" --vf_phys_gap_mul {args.vf_phys_gap_mul}"
        f" --vf_phys_diag_mul {args.vf_phys_diag_mul}"
        f" --vf_phys_min_cluster_size {args.vf_phys_min_cluster_size}"
        f" --vf_phys_gmm_max_components {args.vf_phys_gmm_max_components}"
        f" --vf_phys_gmm_bic_gain {args.vf_phys_gmm_bic_gain}"
        f" --vf_phys_pair_reduce {args.vf_phys_pair_reduce}"
        f"{_opt_path('vf_mask_path', args.vf_mask_path)}"
        f"{_opt_path('vf_camera_mask_path', args.vf_camera_mask_path)}"
        f"{_opt_path('images_root', args.images_root)}"
        f" --vf_edge_margin_px {args.vf_edge_margin_px}"
    )
