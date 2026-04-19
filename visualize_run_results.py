from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np


def load_track(track_path: Path) -> np.ndarray:
    if not track_path.exists():
        raise FileNotFoundError(f"missing track file: {track_path}")

    try:
        data = np.loadtxt(track_path, delimiter=",")
    except ValueError:
        data = np.loadtxt(track_path)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    return data


def load_metrics(metrics_path: Path) -> dict:
    if not metrics_path.exists():
        return {}
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def load_run_config(config_path: Path) -> dict:
    if not config_path.exists():
        return {}
    return json.loads(config_path.read_text(encoding="utf-8"))


def load_groundtruth(groundtruth_path: Optional[Path]) -> Optional[np.ndarray]:
    if groundtruth_path is None:
        return None
    if not groundtruth_path.exists():
        raise FileNotFoundError(f"missing groundtruth file: {groundtruth_path}")

    data = np.loadtxt(groundtruth_path)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    if data.shape[1] < 3:
        raise ValueError(f"groundtruth file must contain at least 3 columns: {groundtruth_path}")
    return data[:, :3]


def resolve_reference_paths(run_dir: Path, run_config: dict, args) -> Tuple[
        Optional[Path], Optional[Path], Optional[Path]]:
    repo_root = Path(__file__).resolve().parent

    reference_odo = args.reference_odo.resolve() if args.reference_odo else None
    reference_exp = args.reference_exp.resolve() if args.reference_exp else None
    groundtruth = args.groundtruth.resolve() if args.groundtruth else None

    dataset_preset = run_config.get("dataset_preset")
    if dataset_preset == "syn_01":
        if reference_odo is None:
            candidate = repo_root / "datasets" / "odo_map00.txt"
            if candidate.exists():
                reference_odo = candidate
        if reference_exp is None:
            candidate = repo_root / "datasets" / "exp_map00.txt"
            if candidate.exists():
                reference_exp = candidate
        return reference_odo, reference_exp, groundtruth

    if groundtruth is None:
        candidate = repo_root / "flight_cycle9_groundtruth" / "groundtruth.txt"
        if candidate.exists():
            groundtruth = candidate
    return reference_odo, reference_exp, groundtruth


def normalized_xy(track_xyz: np.ndarray) -> np.ndarray:
    xy = track_xyz[:, :2].astype(np.float64).copy()
    xy -= xy[0]

    segment_lengths = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    total_length = float(np.sum(segment_lengths))
    if total_length > 1e-9:
        xy /= total_length
    return xy


def resample_xy_by_arclength(xy: np.ndarray, num_points: int = 400) -> np.ndarray:
    if len(xy) == 0:
        return xy
    if len(xy) == 1:
        return np.repeat(xy, num_points, axis=0)

    deltas = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(deltas)])
    total = cumulative[-1]
    if total < 1e-9:
        return np.repeat(xy[:1], num_points, axis=0)

    sample_positions = np.linspace(0.0, total, num_points)
    resampled = np.zeros((num_points, 2), dtype=np.float64)
    for axis in range(2):
        resampled[:, axis] = np.interp(sample_positions, cumulative, xy[:, axis])
    return resampled


def similarity_align_2d(source_xy: np.ndarray, target_xy: np.ndarray):
    if len(source_xy) != len(target_xy):
        raise ValueError("source and target must have the same number of points")

    src_mean = source_xy.mean(axis=0)
    tgt_mean = target_xy.mean(axis=0)
    src_centered = source_xy - src_mean
    tgt_centered = target_xy - tgt_mean

    covariance = (src_centered.T @ tgt_centered) / len(source_xy)
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = vt.T @ u.T

    src_var = float(np.mean(np.sum(src_centered**2, axis=1)))
    if src_var < 1e-12:
        scale = 1.0
    else:
        rotated = src_centered @ rotation.T
        scale = float(np.sum(rotated * tgt_centered) / np.sum(src_centered**2))

    aligned = scale * (source_xy - src_mean) @ rotation.T + tgt_mean
    translation = tgt_mean - scale * (src_mean @ rotation.T)
    rmse = float(np.sqrt(np.mean(np.sum((aligned - target_xy)**2, axis=1))))
    return aligned, {"scale": scale, "rotation": rotation, "translation": translation, "rmse": rmse}


def compute_alignment_metrics(track_xyz: np.ndarray,
                              groundtruth_xyz: Optional[np.ndarray]):
    if groundtruth_xyz is None:
        return None

    track_xy = normalized_xy(track_xyz)
    gt_xy = normalized_xy(groundtruth_xyz)
    num_points = min(400, len(track_xy), len(gt_xy))
    if num_points < 5:
        return None

    track_resampled = resample_xy_by_arclength(track_xy, num_points)
    gt_resampled = resample_xy_by_arclength(gt_xy, num_points)
    aligned, params = similarity_align_2d(track_resampled, gt_resampled)
    return {
        "track_resampled": track_resampled,
        "gt_resampled": gt_resampled,
        "aligned_track": aligned,
        "rmse": params["rmse"],
        "scale": params["scale"],
        "rotation": params["rotation"].tolist(),
        "translation": params["translation"].tolist(),
    }


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_xy_overview(output_dir: Path, odo: np.ndarray, exp: np.ndarray,
                     groundtruth: Optional[np.ndarray],
                     reference_odo: Optional[np.ndarray],
                     reference_exp: Optional[np.ndarray]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].plot(odo[:, 0], odo[:, 1], label="Odometry", linewidth=2)
    axes[0].plot(exp[:, 0], exp[:, 1], label="Experience", linewidth=2)
    if reference_odo is not None:
        axes[0].plot(reference_odo[:, 0],
                     reference_odo[:, 1],
                     label="Reference Odo",
                     linewidth=2,
                     linestyle="--")
    if reference_exp is not None:
        axes[0].plot(reference_exp[:, 0],
                     reference_exp[:, 1],
                     label="Reference Exp",
                     linewidth=2,
                     linestyle=":")
    axes[0].scatter(odo[0, 0], odo[0, 1], c="tab:green", s=60, label="Start")
    axes[0].scatter(odo[-1, 0], odo[-1, 1], c="tab:red", s=60, label="Final")
    axes[0].set_title("XY Trajectory")
    axes[0].set_xlabel("X")
    axes[0].set_ylabel("Y")
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    odo_norm = normalized_xy(odo[:, :3])
    exp_norm = normalized_xy(exp[:, :3])
    axes[1].plot(odo_norm[:, 0], odo_norm[:, 1], label="Odometry", linewidth=2)
    axes[1].plot(exp_norm[:, 0], exp_norm[:, 1], label="Experience", linewidth=2)
    if reference_odo is not None:
        ref_odo_norm = normalized_xy(reference_odo[:, :3])
        axes[1].plot(ref_odo_norm[:, 0],
                     ref_odo_norm[:, 1],
                     label="Reference Odo",
                     linewidth=2,
                     linestyle="--")
    if reference_exp is not None:
        ref_exp_norm = normalized_xy(reference_exp[:, :3])
        axes[1].plot(ref_exp_norm[:, 0],
                     ref_exp_norm[:, 1],
                     label="Reference Exp",
                     linewidth=2,
                     linestyle=":")
    if groundtruth is not None:
        gt_norm = normalized_xy(groundtruth)
        axes[1].plot(gt_norm[:, 0],
                     gt_norm[:, 1],
                     label="Groundtruth",
                     linewidth=2,
                     linestyle="--")
    axes[1].set_title("Normalized XY Shape")
    axes[1].set_xlabel("Normalized X")
    axes[1].set_ylabel("Normalized Y")
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    fig.tight_layout()
    save_path = output_dir / "xy_overview.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def save_aligned_xy(output_dir: Path, odo: np.ndarray, exp: np.ndarray,
                    groundtruth: Optional[np.ndarray],
                    reference_odo: Optional[np.ndarray],
                    reference_exp: Optional[np.ndarray]) -> Optional[Path]:
    odo_target = reference_odo if reference_odo is not None else groundtruth
    exp_target = reference_exp if reference_exp is not None else groundtruth
    if odo_target is None and exp_target is None:
        return None

    odo_alignment = compute_alignment_metrics(odo[:, :3], odo_target)
    exp_alignment = compute_alignment_metrics(exp[:, :3], exp_target)
    if odo_alignment is None and exp_alignment is None:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    if odo_alignment is not None:
        axes[0].plot(odo_alignment["aligned_track"][:, 0],
                     odo_alignment["aligned_track"][:, 1],
                     label=f"Odometry aligned (RMSE={odo_alignment['rmse']:.4f})",
                     linewidth=2)
        axes[0].plot(odo_alignment["gt_resampled"][:, 0],
                     odo_alignment["gt_resampled"][:, 1],
                     label="Reference",
                     linewidth=2,
                     linestyle="--")
    axes[0].set_title("Aligned Odometry")
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    if exp_alignment is not None:
        axes[1].plot(exp_alignment["aligned_track"][:, 0],
                     exp_alignment["aligned_track"][:, 1],
                     label=f"Experience aligned (RMSE={exp_alignment['rmse']:.4f})",
                     linewidth=2)
        axes[1].plot(exp_alignment["gt_resampled"][:, 0],
                     exp_alignment["gt_resampled"][:, 1],
                     label="Reference",
                     linewidth=2,
                     linestyle="--")
    axes[1].set_title("Aligned Experience")
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    fig.tight_layout()
    save_path = output_dir / "aligned_xy.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def save_z_yaw_overview(output_dir: Path, odo: np.ndarray, exp: np.ndarray,
                        groundtruth: Optional[np.ndarray],
                        reference_odo: Optional[np.ndarray],
                        reference_exp: Optional[np.ndarray]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    axes[0, 0].plot(odo[:, 2], label="Odometry Z", linewidth=2)
    axes[0, 0].plot(exp[:, 2], label="Experience Z", linewidth=2)
    if reference_odo is not None:
        axes[0, 0].plot(reference_odo[:, 2],
                        label="Reference Odo Z",
                        linewidth=2,
                        linestyle="--")
    if reference_exp is not None:
        axes[0, 0].plot(reference_exp[:, 2],
                        label="Reference Exp Z",
                        linewidth=2,
                        linestyle=":")
    axes[0, 0].set_title("Z Evolution")
    axes[0, 0].set_xlabel("Frame")
    axes[0, 0].set_ylabel("Z")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(loc="best")

    axes[0, 1].plot(odo[:, 3], label="Odometry Yaw", linewidth=2)
    axes[0, 1].plot(exp[:, 3], label="Experience Yaw", linewidth=2)
    axes[0, 1].set_title("Yaw Evolution")
    axes[0, 1].set_xlabel("Frame")
    axes[0, 1].set_ylabel("Yaw")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(loc="best")

    odo_step = np.linalg.norm(np.diff(odo[:, :3], axis=0), axis=1)
    exp_step = np.linalg.norm(np.diff(exp[:, :3], axis=0), axis=1)
    axes[1, 0].plot(odo_step, label="Odometry step", linewidth=1.5)
    axes[1, 0].plot(exp_step, label="Experience step", linewidth=1.5)
    axes[1, 0].set_title("Step Distance")
    axes[1, 0].set_xlabel("Frame")
    axes[1, 0].set_ylabel("Distance")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(loc="best")

    if groundtruth is not None:
        gt = groundtruth - groundtruth[0]
        axes[1, 1].plot(gt[:, 2], label="Groundtruth Z", linewidth=2)
        axes[1, 1].set_title("Groundtruth Z Evolution")
        axes[1, 1].set_xlabel("Groundtruth Index")
        axes[1, 1].set_ylabel("Z")
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend(loc="best")
    else:
        axes[1, 1].axis("off")
        axes[1, 1].text(0.5,
                        0.5,
                        "No groundtruth provided",
                        ha="center",
                        va="center")

    fig.tight_layout()
    save_path = output_dir / "z_yaw_overview.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def save_3d_overview(output_dir: Path, odo: np.ndarray, exp: np.ndarray,
                     groundtruth: Optional[np.ndarray],
                     reference_odo: Optional[np.ndarray],
                     reference_exp: Optional[np.ndarray]) -> Path:
    fig = plt.figure(figsize=(16, 6))

    ax1 = fig.add_subplot(131, projection="3d")
    ax1.plot(odo[:, 0], odo[:, 1], odo[:, 2], linewidth=2)
    ax1.scatter(odo[0, 0], odo[0, 1], odo[0, 2], c="tab:green", s=60)
    ax1.scatter(odo[-1, 0], odo[-1, 1], odo[-1, 2], c="tab:red", s=60)
    ax1.set_title("Odometry 3D")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")

    ax2 = fig.add_subplot(132, projection="3d")
    ax2.plot(exp[:, 0], exp[:, 1], exp[:, 2], linewidth=2, color="tab:orange")
    ax2.scatter(exp[0, 0], exp[0, 1], exp[0, 2], c="tab:green", s=60)
    ax2.scatter(exp[-1, 0], exp[-1, 1], exp[-1, 2], c="tab:red", s=60)
    ax2.set_title("Experience 3D")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Z")

    ax3 = fig.add_subplot(133, projection="3d")
    if reference_odo is not None:
        ref_odo = reference_odo - reference_odo[0]
        ax3.plot(ref_odo[:, 0],
                 ref_odo[:, 1],
                 ref_odo[:, 2],
                 linewidth=2,
                 color="tab:green")
        ax3.set_title("Reference Odo 3D")
        ax3.set_xlabel("X")
        ax3.set_ylabel("Y")
        ax3.set_zlabel("Z")
    elif reference_exp is not None:
        ref_exp = reference_exp - reference_exp[0]
        ax3.plot(ref_exp[:, 0],
                 ref_exp[:, 1],
                 ref_exp[:, 2],
                 linewidth=2,
                 color="tab:purple")
        ax3.set_title("Reference Exp 3D")
        ax3.set_xlabel("X")
        ax3.set_ylabel("Y")
        ax3.set_zlabel("Z")
    elif groundtruth is not None:
        gt = groundtruth - groundtruth[0]
        ax3.plot(gt[:, 0], gt[:, 1], gt[:, 2], linewidth=2, color="tab:purple")
        ax3.scatter(gt[0, 0], gt[0, 1], gt[0, 2], c="tab:green", s=60)
        ax3.scatter(gt[-1, 0], gt[-1, 1], gt[-1, 2], c="tab:red", s=60)
        ax3.set_title("Groundtruth 3D")
        ax3.set_xlabel("X")
        ax3.set_ylabel("Y")
        ax3.set_zlabel("Z")
    else:
        ax3.text2D(0.2, 0.5, "No groundtruth provided", transform=ax3.transAxes)
        ax3.set_title("Groundtruth 3D")

    fig.tight_layout()
    save_path = output_dir / "trajectory_3d.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def save_metrics_overview(output_dir: Path, metrics: dict) -> Optional[Path]:
    frame_times = np.asarray(metrics.get("frame_times_sec", []), dtype=np.float64)
    keyframe_frames = np.asarray(metrics.get("keyframe_frames", []), dtype=np.int64)
    if frame_times.size == 0 and keyframe_frames.size == 0:
        return None

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    if frame_times.size > 0:
        axes[0].plot(frame_times, label="Frame time", linewidth=1)
        if frame_times.size >= 30:
            kernel = np.ones(30) / 30.0
            rolling = np.convolve(frame_times, kernel, mode="valid")
            axes[0].plot(np.arange(29, 29 + len(rolling)),
                         rolling,
                         label="Rolling mean (30)",
                         linewidth=2)
        axes[0].set_title("Frame Time")
        axes[0].set_xlabel("Frame")
        axes[0].set_ylabel("Seconds")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc="best")
    else:
        axes[0].axis("off")

    if keyframe_frames.size > 0:
        intervals = np.diff(keyframe_frames) if keyframe_frames.size > 1 else np.array([])
        axes[1].scatter(keyframe_frames,
                        np.ones_like(keyframe_frames),
                        s=10,
                        label="Keyframe")
        axes[1].set_title("Keyframe Distribution")
        axes[1].set_xlabel("Frame")
        axes[1].set_yticks([])
        axes[1].grid(True, alpha=0.3)
        text_lines = [
            f"keyframes: {len(keyframe_frames)}",
            f"loop_matches: {metrics.get('loop_matches')}",
            f"loop_rejections: {metrics.get('loop_rejections')}",
            f"mean_frame_time_sec: {metrics.get('mean_frame_time_sec')}",
        ]
        if intervals.size > 0:
            text_lines.append(f"mean_keyframe_interval: {float(np.mean(intervals)):.2f}")
        axes[1].text(0.99,
                     0.95,
                     "\n".join(text_lines),
                     transform=axes[1].transAxes,
                     ha="right",
                     va="top",
                     bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "0.8"})
    else:
        axes[1].axis("off")

    fig.tight_layout()
    save_path = output_dir / "metrics_overview.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def save_summary_json(output_dir: Path, odo: np.ndarray, exp: np.ndarray,
                      metrics: dict, groundtruth: Optional[np.ndarray],
                      reference_odo: Optional[np.ndarray],
                      reference_exp: Optional[np.ndarray]) -> Path:
    odo_step = np.linalg.norm(np.diff(odo[:, :3], axis=0), axis=1)
    exp_step = np.linalg.norm(np.diff(exp[:, :3], axis=0), axis=1)

    summary = {
        "frames": int(len(odo)),
        "odo_final_pose": [float(v) for v in odo[-1]],
        "exp_final_pose": [float(v) for v in exp[-1]],
        "odo_bbox": {
            "x": [float(np.min(odo[:, 0])), float(np.max(odo[:, 0]))],
            "y": [float(np.min(odo[:, 1])), float(np.max(odo[:, 1]))],
            "z": [float(np.min(odo[:, 2])), float(np.max(odo[:, 2]))],
        },
        "exp_bbox": {
            "x": [float(np.min(exp[:, 0])), float(np.max(exp[:, 0]))],
            "y": [float(np.min(exp[:, 1])), float(np.max(exp[:, 1]))],
            "z": [float(np.min(exp[:, 2])), float(np.max(exp[:, 2]))],
        },
        "odo_path_length": float(np.sum(odo_step)),
        "exp_path_length": float(np.sum(exp_step)),
        "max_odo_step": float(np.max(odo_step)) if len(odo_step) else 0.0,
        "max_exp_step": float(np.max(exp_step)) if len(exp_step) else 0.0,
        "metrics": metrics,
    }

    if reference_odo is not None:
        odo_alignment = compute_alignment_metrics(odo[:, :3], reference_odo[:, :3])
        summary["reference_odo"] = {"points": int(len(reference_odo))}
        summary["aligned_xy_rmse"] = {
            "odometry": odo_alignment["rmse"] if odo_alignment else None,
            "experience": None,
        }

    if reference_exp is not None:
        exp_alignment = compute_alignment_metrics(exp[:, :3], reference_exp[:, :3])
        summary.setdefault("reference_exp", {"points": int(len(reference_exp))})
        summary.setdefault("aligned_xy_rmse", {})
        summary["aligned_xy_rmse"]["experience"] = (
            exp_alignment["rmse"] if exp_alignment else None)

    if groundtruth is not None:
        gt = groundtruth - groundtruth[0]
        gt_step = np.linalg.norm(np.diff(gt, axis=0), axis=1)
        odo_alignment = compute_alignment_metrics(odo[:, :3], groundtruth)
        exp_alignment = compute_alignment_metrics(exp[:, :3], groundtruth)
        summary["groundtruth"] = {
            "points": int(len(gt)),
            "bbox": {
                "x": [float(np.min(gt[:, 0])), float(np.max(gt[:, 0]))],
                "y": [float(np.min(gt[:, 1])), float(np.max(gt[:, 1]))],
                "z": [float(np.min(gt[:, 2])), float(np.max(gt[:, 2]))],
            },
            "path_length": float(np.sum(gt_step)),
        }
        if "aligned_xy_rmse" not in summary:
            summary["aligned_xy_rmse"] = {
                "odometry": odo_alignment["rmse"] if odo_alignment else None,
                "experience": exp_alignment["rmse"] if exp_alignment else None,
            }

    save_path = output_dir / "summary.json"
    save_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                         encoding="utf-8")
    return save_path


def build_parser():
    parser = argparse.ArgumentParser(
        description="Visualize a run folder that only contains exported tracks.")
    parser.add_argument("--run-dir",
                        required=True,
                        type=Path,
                        help="Path to a runs/... directory")
    parser.add_argument("--groundtruth",
                        type=Path,
                        default=None,
                        help="Optional groundtruth text file with X Y Z columns")
    parser.add_argument("--reference-odo",
                        type=Path,
                        default=None,
                        help="Optional reference odometry track")
    parser.add_argument("--reference-exp",
                        type=Path,
                        default=None,
                        help="Optional reference experience track")
    parser.add_argument("--output-dir",
                        type=Path,
                        default=None,
                        help="Directory to save generated figures")
    parser.add_argument("--show",
                        action="store_true",
                        help="Open generated figures after saving")
    return parser


def main():
    args = build_parser().parse_args()

    run_dir = args.run_dir.resolve()
    exports_dir = run_dir / "exports"
    if not exports_dir.exists():
        raise FileNotFoundError(f"missing exports directory: {exports_dir}")

    output_dir = ensure_dir(args.output_dir.resolve()
                            if args.output_dir else run_dir / "post_visualizations")

    odo = load_track(exports_dir / "odo_map.txt")
    exp = load_track(exports_dir / "exp_map.txt")
    metrics = load_metrics(exports_dir / "metrics.json")
    run_config = load_run_config(run_dir / "config.json")

    reference_odo_path, reference_exp_path, groundtruth_path = resolve_reference_paths(
        run_dir, run_config, args)
    reference_odo = load_track(reference_odo_path) if reference_odo_path else None
    reference_exp = load_track(reference_exp_path) if reference_exp_path else None
    groundtruth = load_groundtruth(groundtruth_path) if groundtruth_path else None

    saved_files = [
        save_xy_overview(output_dir, odo, exp, groundtruth, reference_odo,
                         reference_exp),
        save_z_yaw_overview(output_dir, odo, exp, groundtruth, reference_odo,
                            reference_exp),
        save_3d_overview(output_dir, odo, exp, groundtruth, reference_odo,
                         reference_exp),
        save_summary_json(output_dir, odo, exp, metrics, groundtruth,
                          reference_odo, reference_exp),
    ]

    aligned_xy = save_aligned_xy(output_dir, odo, exp, groundtruth,
                                 reference_odo, reference_exp)
    if aligned_xy is not None:
        saved_files.append(aligned_xy)

    metrics_plot = save_metrics_overview(output_dir, metrics)
    if metrics_plot is not None:
        saved_files.append(metrics_plot)

    print(f"run_dir={run_dir}")
    print(f"output_dir={output_dir}")
    for saved_file in saved_files:
        print(saved_file)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
