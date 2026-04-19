from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence

import cv2
import matplotlib.pyplot as plt
import numpy as np

import grid_cells_network_change
import multilayered_experience_map_change
import visual_odometry_change
import visual_template_change1
import yaw_height_hdc_network_change


@dataclass
class SLAMConfig:
    dataset_preset: str = "syn_01"
    max_frames: Optional[int] = None
    enable_loop_closure: bool = True
    loop_check_interval: int = 5
    recent_exclusion: int = 50
    top_k_candidates: int = 20
    enable_visualizations: bool = True
    save_dir: Optional[str] = None
    keyframe_match_threshold: float = 0.28
    loop_match_threshold: float = 0.18
    min_keyframe_translation: float = 0.08
    min_keyframe_height: float = 0.03
    keyframe_motion_multiplier: float = 4.5
    keyframe_yaw_deg_threshold: float = 7.0
    min_loop_frame_separation: int = 150
    odo_trans_scale: float = 30.0
    odo_yaw_rot_scale: float = 1.0
    odo_height_scale: float = 0.12


class neuroSLAM:

    def __init__(self, image_source_list: Sequence[str], config: SLAMConfig):
        if not image_source_list:
            raise ValueError("image_source_list is empty")

        self.image_source_list = list(image_source_list)
        self.config = config
        self.time_step = 1
        self.frame_times: List[float] = []
        self.trans_history: List[float] = []
        self.height_history: List[float] = []
        self.accumulated_trans_since_keyframe = 0.0
        self.accumulated_yaw_since_keyframe = 0.0
        self.accumulated_height_since_keyframe = 0.0

        self.pending_loop_future = None
        self.latest_loop_debug: Optional[Dict[str, object]] = None
        self.current_loop_match = visual_template_change1.LoopClosureMatch(
            False, None, (0.0, 0.0, 0.0), (0.0, 0.0), float("inf"))
        self.frontend_scores: List[float] = []
        self.loop_scores: List[float] = []
        self.loop_matches = 0
        self.loop_rejections = 0
        self.keyframe_frames: List[int] = [0]
        self.last_frontend_score = float("inf")
        self.last_keyframe_created = True

        self.run_dir = self._create_run_dir()
        self.output_dirs = self._create_output_dirs()
        self.odo_export_path = self.output_dirs["exports"] / "odo_map.txt"
        self.exp_export_path = self.output_dirs["exports"] / "exp_map.txt"
        self.metrics_path = self.output_dirs["exports"] / "metrics.json"
        self.config_path = self.run_dir / "config.json"
        self._reset_output_files()
        self._save_config()

        self.first_image = self._read_frame(self.image_source_list[0])
        self.current_image = self.first_image

        self.visual_odometer = visual_odometry_change.VisualOdometry(
            img_shape=self.first_image.shape,
            ODO_TRANS_V_SCALE=self.config.odo_trans_scale,
            ODO_YAW_ROT_V_SCALE=self.config.odo_yaw_rot_scale,
            ODO_HEIGHT_V_SCALE=self.config.odo_height_scale,
        )
        self.visual_odometer.update(self.first_image)

        self.grid_cell_network = grid_cells_network_change.GridCellsNetwork()
        self.yaw_height_hdc_network = yaw_height_hdc_network_change.yawHeightHdcNetwork(
        )
        self.view_templates = visual_template_change1.ViewTemplateCollection(
            template_generator=self._build_template,
            match_threshold=self.config.keyframe_match_threshold,
            global_decay=0.05,
            recent_exclusion=self.config.recent_exclusion,
            top_k_candidates=self.config.top_k_candidates,
            loop_match_threshold=self.config.loop_match_threshold,
        )
        self.experience_map = multilayered_experience_map_change.ExperienceMap()

        gc_max = self.grid_cell_network.get_gc_xyz()
        hdc_max = self.yaw_height_hdc_network.get_current_yaw_height_value()
        first_template = self.view_templates.bootstrap(self.first_image, gc_max,
                                                       hdc_max, frame_id=0)
        self.view_templates.current_template = first_template
        self.experience_map.record_keyframe(first_template, gc_max[0], gc_max[1],
                                            gc_max[2], hdc_max[0], hdc_max[1])

        self.current_grid_cell = gc_max
        self.current_hdc_cell = hdc_max
        self.current_odo = list(self.visual_odometer.odometry)
        self.odo_trace: List[List[float]] = []
        self.exp_trace: List[List[float]] = []

        self.save_coordinates()
        if self.config.enable_visualizations:
            self._save_frame_summary(0)
            self._save_network_state_figure(0)
            self._save_odometry_debug_figure(0)
            self._save_loop_debug_figure(0, None, self.current_loop_match)

    def _read_frame(self, frame_path):
        image = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"failed to read image: {frame_path}")
        return image

    def _create_run_dir(self):
        if self.config.save_dir:
            run_dir = Path(self.config.save_dir)
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_dir = Path("runs") / f"{timestamp}_{self.config.dataset_preset}"
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir.resolve()

    def _create_output_dirs(self):
        names = [
            "frames",
            "network_states",
            "odometry_debug",
            "loop_closure_debug",
            "exports",
        ]
        output_dirs = {}
        for name in names:
            path = self.run_dir / name
            path.mkdir(parents=True, exist_ok=True)
            output_dirs[name] = path
        return output_dirs

    def _save_config(self):
        self.config_path.write_text(
            json.dumps(asdict(self.config), indent=2, ensure_ascii=False),
            encoding="utf-8")

    def _reset_output_files(self):
        for path in [self.odo_export_path, self.exp_export_path, self.metrics_path]:
            path.write_text("", encoding="utf-8")

    def _build_template(self, input_frame, template_id, frame_id, gc_xyz,
                        hdc_yaw_height):
        height, width = input_frame.shape[:2]
        y_margin = max(1, int(height * 0.1))
        x_margin = max(1, int(width * 0.1))
        return visual_template_change1.IntensityProfileTemplate(
            input_frame=input_frame,
            template_id=template_id,
            frame_id=frame_id,
            gc_xyz=gc_xyz,
            hdc_yaw_height=hdc_yaw_height,
            VT_IMG_CROP_Y_RANGE=slice(y_margin, height - y_margin),
            VT_IMG_CROP_X_RANGE=slice(x_margin, width - x_margin),
        )

    def has_next_frame(self):
        return self.time_step < len(self.image_source_list)

    def current_exp(self):
        return self.experience_map.current_exp

    def evolve(self):
        if not self.has_next_frame():
            return False

        frame_id = self.time_step
        frame_path = self.image_source_list[frame_id]
        start_time = time.perf_counter()

        self.current_image = self._read_frame(frame_path)
        self.current_odo = self.visual_odometer.update(self.current_image)
        delta = list(self.visual_odometer.delta)

        self.trans_history.append(abs(delta[0]))
        self.height_history.append(abs(delta[2]))
        self.accumulated_trans_since_keyframe += abs(delta[0])
        self.accumulated_yaw_since_keyframe += abs(delta[1])
        self.accumulated_height_since_keyframe += abs(delta[2])

        loop_match = self._consume_pending_loop_result()

        self.grid_cell_network.gc_iteration(delta, loop_match)
        self.yaw_height_hdc_network.yaw_height_hdc_iteration(delta, loop_match)
        self.current_grid_cell = self.grid_cell_network.get_gc_xyz()
        self.current_hdc_cell = self.yaw_height_hdc_network.get_current_yaw_height_value(
        )

        self.experience_map.update_motion(delta[0], delta[1], delta[2])

        frontend_match = self.view_templates.match_frontend(self.current_image)
        self.last_frontend_score = frontend_match.score
        self.frontend_scores.append(float(frontend_match.score))
        self.last_keyframe_created = False
        force_keyframe = loop_match.matched and loop_match.template_id is not None
        if self._should_create_keyframe(frontend_match.score) or force_keyframe:
            keyframe = self.view_templates.add_keyframe(
                self.current_image, self.current_grid_cell, self.current_hdc_cell,
                frame_id)
            self.experience_map.record_keyframe(keyframe,
                                                self.current_grid_cell[0],
                                                self.current_grid_cell[1],
                                                self.current_grid_cell[2],
                                                self.current_hdc_cell[0],
                                                self.current_hdc_cell[1])
            self.accumulated_trans_since_keyframe = 0.0
            self.accumulated_yaw_since_keyframe = 0.0
            self.accumulated_height_since_keyframe = 0.0
            self.keyframe_frames.append(frame_id)
            self.last_keyframe_created = True

        if loop_match.matched and loop_match.template_id is not None:
            matched_template = self.view_templates.get_template(
                loop_match.template_id)
            frame_separation_ok = (
                matched_template is not None and
                (frame_id - matched_template.frame_id) >=
                self.config.min_loop_frame_separation)
            if frame_separation_ok:
                accepted = self.experience_map.apply_loop_closure(
                    matched_template, self.current_grid_cell[0],
                    self.current_grid_cell[1], self.current_grid_cell[2],
                    self.current_hdc_cell[0], self.current_hdc_cell[1])
                if accepted is not None:
                    self.loop_matches += 1
                    self.loop_scores.append(float(loop_match.score))
                else:
                    self.loop_rejections += 1
            elif matched_template is not None:
                self.loop_rejections += 1

        self.current_odo = list(self.visual_odometer.odometry)
        self.save_coordinates()

        if self.config.enable_visualizations:
            self._save_frame_summary(frame_id)
            self._save_network_state_figure(frame_id)
            self._save_odometry_debug_figure(frame_id)
            self._save_loop_debug_figure(frame_id, self.latest_loop_debug,
                                         loop_match)

        self._schedule_loop_detection(frame_id)

        elapsed = time.perf_counter() - start_time
        self.frame_times.append(elapsed)
        self._save_metrics()

        self.time_step += 1
        return True

    def _consume_pending_loop_result(self):
        if self.pending_loop_future is None or not self.pending_loop_future.done(
        ):
            self.current_loop_match = visual_template_change1.LoopClosureMatch(
                False, None, (0.0, 0.0, 0.0), (0.0, 0.0), float("inf"))
            return self.current_loop_match

        loop_match, debug_data = self.pending_loop_future.result()
        self.pending_loop_future = None
        self.latest_loop_debug = debug_data
        self.current_loop_match = loop_match
        return loop_match

    def _schedule_loop_detection(self, frame_id):
        if not self.config.enable_loop_closure:
            return
        if self.pending_loop_future is not None:
            return
        if frame_id % max(1, self.config.loop_check_interval) != 0:
            return
        if len(self.view_templates.templates) <= self.config.recent_exclusion:
            return

        frame_copy = self.current_image.copy()
        self.pending_loop_future = self.view_templates.executor.submit(
            self.view_templates.detect_loop_closure, frame_id, frame_copy)

    def _should_create_keyframe(self, frontend_score):
        mean_trans = np.mean(self.trans_history[-30:]) if self.trans_history else 0.0
        mean_height = np.mean(self.height_history[-30:]
                              ) if self.height_history else 0.0

        trans_threshold = max(self.config.min_keyframe_translation,
                              self.config.keyframe_motion_multiplier *
                              mean_trans)
        yaw_threshold = np.deg2rad(self.config.keyframe_yaw_deg_threshold)
        height_threshold = max(self.config.min_keyframe_height,
                               self.config.keyframe_motion_multiplier *
                               mean_height)

        return (frontend_score > self.view_templates.match_threshold or
                self.accumulated_trans_since_keyframe > trans_threshold or
                self.accumulated_yaw_since_keyframe > yaw_threshold or
                self.accumulated_height_since_keyframe > height_threshold)

    def save_coordinates(self):
        current_pose = list(self.experience_map.get_current_pose())
        self.odo_trace.append(list(self.visual_odometer.odometry))
        self.exp_trace.append(current_pose)

        with self.odo_export_path.open("a", encoding="utf-8") as handle:
            handle.write(",".join(f"{value:.6f}"
                                  for value in self.visual_odometer.odometry) +
                         "\n")

        with self.exp_export_path.open("a", encoding="utf-8") as handle:
            handle.write(",".join(f"{value:.6f}" for value in current_pose) +
                         "\n")

    def _save_metrics(self):
        metrics = {
            "frames_processed": len(self.odo_trace),
            "keyframes": len(self.view_templates.templates),
            "experiences": len(self.experience_map.exps),
            "frame_times_sec": self.frame_times,
            "mean_frame_time_sec": float(np.mean(self.frame_times))
            if self.frame_times else 0.0,
            "frontend_score_mean": float(np.mean(self.frontend_scores))
            if self.frontend_scores else 0.0,
            "frontend_score_std": float(np.std(self.frontend_scores))
            if self.frontend_scores else 0.0,
            "loop_matches": self.loop_matches,
            "loop_rejections": self.loop_rejections,
            "loop_score_mean": float(np.mean(self.loop_scores))
            if self.loop_scores else None,
            "experience_loop_attempts": self.experience_map.loop_closures_attempted,
            "experience_loop_accepts": self.experience_map.loop_closures_accepted,
            "min_loop_frame_separation": self.config.min_loop_frame_separation,
            "keyframe_frames": self.keyframe_frames,
        }
        self.metrics_path.write_text(json.dumps(metrics, indent=2),
                                     encoding="utf-8")

    def _save_frame_summary(self, frame_id):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        axes[0].imshow(self.current_image, cmap="gray")
        axes[0].set_title(f"Frame {frame_id}")
        axes[0].axis("off")

        odo_trace = np.asarray(self.odo_trace)
        exp_trace = np.asarray(self.exp_trace)
        axes[1].plot(odo_trace[:, 0], odo_trace[:, 1], color="tab:blue")
        axes[1].plot(exp_trace[:, 0], exp_trace[:, 1], color="tab:orange")
        axes[1].set_title("XY Trajectory")
        axes[1].set_aspect("equal", adjustable="box")
        axes[1].legend(["Odometry", "Experience"], loc="best")
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(odo_trace[:, 2], color="tab:blue")
        axes[2].plot(exp_trace[:, 2], color="tab:orange")
        axes[2].set_title("Z Evolution")
        axes[2].legend(["Odometry", "Experience"], loc="best")
        axes[2].grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(self.output_dirs["frames"] / f"frame_{frame_id:06d}.png")
        plt.close(fig)

    def _save_network_state_figure(self, frame_id):
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        hdc = self.yaw_height_hdc_network.YAW_HEIGHT_HDC
        axes[0, 0].imshow(hdc, cmap="hot", aspect="auto")
        axes[0, 0].set_title("Yaw-Height HDC")

        axes[0, 1].plot(np.sum(hdc, axis=0), color="tab:red")
        axes[0, 1].set_title("Height Marginal")
        axes[0, 1].grid(True, alpha=0.3)

        gc = self.grid_cell_network.GRIDCELLS
        axes[1, 0].imshow(np.max(gc, axis=2), cmap="viridis", aspect="auto")
        axes[1, 0].set_title("GC XY Projection")

        axes[1, 1].imshow(np.max(gc, axis=1), cmap="viridis", aspect="auto")
        axes[1, 1].set_title("GC XZ Projection")

        max_xyz = self.current_grid_cell
        fig.suptitle(
            f"GC max=({max_xyz[0]:.2f}, {max_xyz[1]:.2f}, {max_xyz[2]:.2f})")
        fig.tight_layout()
        fig.savefig(
            self.output_dirs["network_states"] / f"network_{frame_id:06d}.png")
        plt.close(fig)

    def _save_odometry_debug_figure(self, frame_id):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(self.visual_odometer.previous_vertical_profile,
                     color="tab:blue")
        axes[0].plot(self.visual_odometer.current_vertical_profile,
                     color="tab:orange")
        axes[0].set_title("Vertical Profiles")
        axes[0].legend(["Previous", "Current"], loc="best")
        axes[0].grid(True, alpha=0.3)

        axes[1].axis("off")
        axes[1].text(
            0.05,
            0.85,
            "\n".join([
                f"vertical offset: {self.visual_odometer.current_vertical_offset}",
                f"height raw: {self.visual_odometer.current_height_raw:.6f}",
                f"height filtered: {self.visual_odometer.current_height_filtered:.6f}",
                f"yaw delta: {self.visual_odometer.delta[1]:.6f}",
                f"trans delta: {self.visual_odometer.delta[0]:.6f}",
                f"frontend score: {self.last_frontend_score:.6f}",
                f"new keyframe: {self.last_keyframe_created}",
            ]),
            fontsize=12,
            verticalalignment="top",
        )
        axes[1].set_title("Odometry Debug")

        fig.tight_layout()
        fig.savefig(
            self.output_dirs["odometry_debug"] / f"odo_{frame_id:06d}.png")
        plt.close(fig)

    def _save_loop_debug_figure(self, frame_id, debug_data, loop_match):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        if debug_data and debug_data.get("coarse_scores"):
            candidate_ids = [str(item[0]) for item in debug_data["coarse_scores"]]
            candidate_scores = [item[1] for item in debug_data["coarse_scores"]]
            axes[0].bar(candidate_ids, candidate_scores, color="tab:purple")
            axes[0].tick_params(axis="x", rotation=60)
            axes[0].set_title("Coarse Loop Candidates")
            axes[0].set_ylabel("L2 Distance")
        else:
            axes[0].text(0.5,
                         0.5,
                         "No loop candidates yet",
                         ha="center",
                         va="center")
            axes[0].set_title("Coarse Loop Candidates")

        axes[1].axis("off")
        status_lines = [
            f"matched: {loop_match.matched}",
            f"template_id: {loop_match.template_id}",
            f"score: {loop_match.score:.6f}",
        ]
        if debug_data:
            status_lines.append(
                f"best_score: {debug_data.get('best_score', float('nan')):.6f}")
            status_lines.append(
                f"second_best: {debug_data.get('second_best_score', float('nan')):.6f}")
            status_lines.append(
                f"ambiguous: {debug_data.get('ambiguous', False)}")
        axes[1].text(0.05,
                     0.8,
                     "\n".join(status_lines),
                     fontsize=12,
                     verticalalignment="top")
        axes[1].set_title("Loop Verification")

        fig.tight_layout()
        fig.savefig(
            self.output_dirs["loop_closure_debug"] / f"loop_{frame_id:06d}.png")
        plt.close(fig)

    def close(self):
        if self.pending_loop_future is not None and not self.pending_loop_future.done(
        ):
            self.pending_loop_future.cancel()
        self.view_templates.shutdown()
