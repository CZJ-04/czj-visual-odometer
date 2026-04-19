from __future__ import annotations

import argparse
from pathlib import Path
import re

import neuroSLAM


DATASET_PRESETS = {
    "syn_01": "01_SynPerData",
    "real_mov9": "mydata_mov9",
}


def natural_key(path: Path):
    parts = re.split(r"(\d+)", path.name)
    return [int(part) if part.isdigit() else part.lower() for part in parts]


def load_images(dataset_dir: Path, max_frames=None):
    image_paths = [
        path for path in sorted(dataset_dir.iterdir(), key=natural_key)
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    ]
    if max_frames is not None:
        image_paths = image_paths[:max_frames]
    return [str(path) for path in image_paths]


def build_parser():
    parser = argparse.ArgumentParser(description="NeuroSLAM unified runner")
    parser.add_argument("--dataset-preset",
                        choices=sorted(DATASET_PRESETS.keys()),
                        default="syn_01")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--loop-check-interval", type=int, default=5)
    parser.add_argument("--recent-exclusion", type=int, default=50)
    parser.add_argument("--top-k-candidates", type=int, default=20)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--keyframe-match-threshold", type=float, default=0.28)
    parser.add_argument("--loop-match-threshold", type=float, default=0.18)
    parser.add_argument("--min-keyframe-translation", type=float, default=0.08)
    parser.add_argument("--min-keyframe-height", type=float, default=0.03)
    parser.add_argument("--keyframe-motion-multiplier",
                        type=float,
                        default=4.5)
    parser.add_argument("--keyframe-yaw-deg-threshold",
                        type=float,
                        default=7.0)
    parser.add_argument("--min-loop-frame-separation",
                        type=int,
                        default=150)
    parser.add_argument("--odo-trans-scale", type=float, default=30.0)
    parser.add_argument("--odo-yaw-rot-scale", type=float, default=1.0)
    parser.add_argument("--odo-height-scale", type=float, default=0.12)
    parser.add_argument("--no-loop-closure", action="store_true")
    parser.add_argument("--no-visualizations", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()

    repo_root = Path(__file__).resolve().parent
    dataset_dir = repo_root / DATASET_PRESETS[args.dataset_preset]
    if not dataset_dir.exists():
        raise FileNotFoundError(f"dataset not found: {dataset_dir}")

    image_source_list = load_images(dataset_dir, args.max_frames)
    if not image_source_list:
        raise ValueError(f"no images found in {dataset_dir}")

    config = neuroSLAM.SLAMConfig(
        dataset_preset=args.dataset_preset,
        max_frames=args.max_frames,
        enable_loop_closure=not args.no_loop_closure,
        loop_check_interval=args.loop_check_interval,
        recent_exclusion=args.recent_exclusion,
        top_k_candidates=args.top_k_candidates,
        enable_visualizations=not args.no_visualizations,
        save_dir=args.save_dir,
        keyframe_match_threshold=args.keyframe_match_threshold,
        loop_match_threshold=args.loop_match_threshold,
        min_keyframe_translation=args.min_keyframe_translation,
        min_keyframe_height=args.min_keyframe_height,
        keyframe_motion_multiplier=args.keyframe_motion_multiplier,
        keyframe_yaw_deg_threshold=args.keyframe_yaw_deg_threshold,
        min_loop_frame_separation=args.min_loop_frame_separation,
        odo_trans_scale=args.odo_trans_scale,
        odo_yaw_rot_scale=args.odo_yaw_rot_scale,
        odo_height_scale=args.odo_height_scale,
    )

    driver = neuroSLAM.neuroSLAM(image_source_list, config)
    try:
        while driver.has_next_frame():
            driver.evolve()
    finally:
        driver.close()

    print(f"run_dir={driver.run_dir}")
    print(f"frames_processed={driver.time_step}")
    print(f"keyframes={len(driver.view_templates.templates)}")
    print(f"experiences={len(driver.experience_map.exps)}")
    if driver.frame_times:
        print(f"mean_frame_time_sec={sum(driver.frame_times)/len(driver.frame_times):.6f}")


if __name__ == "__main__":
    main()
