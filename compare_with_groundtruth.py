from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_points(path: Path):
    try:
        data = np.loadtxt(path, delimiter=",")
    except ValueError:
        data = np.loadtxt(path)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data


def resample_curve(points, target_length):
    if len(points) == target_length:
        return points.copy()
    source_index = np.linspace(0.0, 1.0, len(points))
    target_index = np.linspace(0.0, 1.0, target_length)
    resampled = np.zeros((target_length, points.shape[1]), dtype=np.float64)
    for dim in range(points.shape[1]):
        resampled[:, dim] = np.interp(target_index, source_index,
                                      points[:, dim])
    return resampled


def align_similarity_2d(source_xy, target_xy):
    source_mean = source_xy.mean(axis=0)
    target_mean = target_xy.mean(axis=0)

    source_centered = source_xy - source_mean
    target_centered = target_xy - target_mean

    covariance = source_centered.T @ target_centered / len(source_xy)
    u, singular_values, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = vt.T @ u.T

    source_var = np.mean(np.sum(source_centered**2, axis=1))
    scale = np.sum(singular_values) / max(source_var, 1e-9)
    translation = target_mean - scale * (rotation @ source_mean)
    return scale, rotation, translation


def apply_alignment(points, scale, rotation, translation, target_z):
    aligned = points.copy()
    aligned[:, :2] = (scale * (rotation @ points[:, :2].T)).T + translation

    z = points[:, 2] - points[0, 2]
    target_z = target_z - target_z[0]
    z_scale = (np.ptp(target_z) / max(np.ptp(z), 1e-9)
               if np.ptp(target_z) > 1e-9 else 1.0)
    aligned[:, 2] = z * z_scale + target_z[0]
    return aligned


def main():
    parser = argparse.ArgumentParser(description="Compare run with groundtruth")
    parser.add_argument("--run-dir", required=True, type=str)
    parser.add_argument("--groundtruth",
                        default="flight_cycle9_groundtruth/groundtruth.txt",
                        type=str)
    parser.add_argument("--output", default=None, type=str)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    gt_path = Path(args.groundtruth)
    exports_dir = run_dir / "exports"

    odo = load_points(exports_dir / "odo_map.txt")[:, :3]
    exp = load_points(exports_dir / "exp_map.txt")[:, :3]
    gt = load_points(gt_path)[:, :3]

    gt_resampled = resample_curve(gt, len(exp))
    gt_resampled -= gt_resampled[0]
    odo -= odo[0]
    exp -= exp[0]

    exp_scale, exp_rotation, exp_translation = align_similarity_2d(
        exp[:, :2], gt_resampled[:, :2])
    odo_scale, odo_rotation, odo_translation = align_similarity_2d(
        odo[:, :2], gt_resampled[:, :2])

    exp_aligned = apply_alignment(exp, exp_scale, exp_rotation, exp_translation,
                                  gt_resampled[:, 2])
    odo_aligned = apply_alignment(odo, odo_scale, odo_rotation, odo_translation,
                                  gt_resampled[:, 2])

    exp_xy_rmse = float(
        np.sqrt(np.mean(np.sum((exp_aligned[:, :2] - gt_resampled[:, :2])**2,
                               axis=1))))
    odo_xy_rmse = float(
        np.sqrt(np.mean(np.sum((odo_aligned[:, :2] - gt_resampled[:, :2])**2,
                               axis=1))))
    exp_z_rmse = float(
        np.sqrt(np.mean((exp_aligned[:, 2] - gt_resampled[:, 2])**2)))
    odo_z_rmse = float(
        np.sqrt(np.mean((odo_aligned[:, 2] - gt_resampled[:, 2])**2)))

    fig = plt.figure(figsize=(15, 10), dpi=120)

    ax1 = fig.add_subplot(221, projection="3d")
    ax1.plot(gt_resampled[:, 0], gt_resampled[:, 1], gt_resampled[:, 2],
             color="tab:green")
    ax1.set_title("Groundtruth 3D")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")

    ax2 = fig.add_subplot(222)
    ax2.plot(gt_resampled[:, 0], gt_resampled[:, 1], color="tab:green")
    ax2.plot(odo_aligned[:, 0], odo_aligned[:, 1], color="tab:blue")
    ax2.plot(exp_aligned[:, 0], exp_aligned[:, 1], color="tab:orange")
    ax2.set_aspect("equal", adjustable="box")
    ax2.grid(True, alpha=0.3)
    ax2.legend(["Groundtruth", "Odometry", "Experience"], loc="best")
    ax2.set_title("Aligned XY Comparison")

    ax3 = fig.add_subplot(223)
    ax3.plot(gt_resampled[:, 2], color="tab:green")
    ax3.plot(odo_aligned[:, 2], color="tab:blue")
    ax3.plot(exp_aligned[:, 2], color="tab:orange")
    ax3.grid(True, alpha=0.3)
    ax3.legend(["Groundtruth", "Odometry", "Experience"], loc="best")
    ax3.set_title("Aligned Z Comparison")

    ax4 = fig.add_subplot(224)
    ax4.axis("off")
    ax4.text(
        0.02,
        0.95,
        "\n".join([
            f"run_dir: {run_dir}",
            f"groundtruth: {gt_path}",
            f"odometry xy rmse: {odo_xy_rmse:.3f}",
            f"experience xy rmse: {exp_xy_rmse:.3f}",
            f"odometry z rmse: {odo_z_rmse:.3f}",
            f"experience z rmse: {exp_z_rmse:.3f}",
            f"frames compared: {len(exp)}",
        ]),
        va="top",
        fontsize=12,
    )
    ax4.set_title("Comparison Metrics")

    fig.tight_layout()

    output_path = (Path(args.output) if args.output else
                   run_dir / "groundtruth_comparison.png")
    fig.savefig(output_path)
    plt.close(fig)

    print(f"saved={output_path}")
    print(f"odometry_xy_rmse={odo_xy_rmse:.6f}")
    print(f"experience_xy_rmse={exp_xy_rmse:.6f}")
    print(f"odometry_z_rmse={odo_z_rmse:.6f}")
    print(f"experience_z_rmse={exp_z_rmse:.6f}")


if __name__ == "__main__":
    main()
