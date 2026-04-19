from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import multiprocessing
import threading
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class LoopClosureMatch:
    matched: bool
    template_id: Optional[int]
    gc_xyz: Tuple[float, float, float]
    hdc_yaw_height: Tuple[float, float]
    score: float
    frame_id: Optional[int] = None


@dataclass
class FrontendMatch:
    template: Optional["IntensityProfileTemplate"]
    score: float


class ViewTemplate:

    def __init__(self, template_id: int, frame_id: int, gc_xyz,
                 hdc_yaw_height):
        self.template_id = template_id
        self.frame_id = frame_id
        self.gc_xyz = tuple(float(v) for v in gc_xyz)
        self.hdc_yaw_height = tuple(float(v) for v in hdc_yaw_height)
        self.exps: List[object] = []


class IntensityProfileTemplate(ViewTemplate):

    def __init__(self,
                 input_frame,
                 template_id: int,
                 frame_id: int,
                 gc_xyz,
                 hdc_yaw_height,
                 VT_IMG_CROP_Y_RANGE,
                 VT_IMG_CROP_X_RANGE):
        super().__init__(template_id, frame_id, gc_xyz, hdc_yaw_height)

        self.VT_IMG_CROP_X_RANGE = VT_IMG_CROP_X_RANGE
        self.VT_IMG_CROP_Y_RANGE = VT_IMG_CROP_Y_RANGE
        self.VT_IMG_RESIZE_Y_RANGE = 24
        self.VT_IMG_RESIZE_X_RANGE = 32
        self.PATCH_SIZE_Y_K = 5
        self.PATCH_SIZE_X_K = 5

        self.feature_detector = cv2.SIFT_create()
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)

        self.template = self.convert_frame(input_frame)
        self.template_keypoints, self.template_descriptors = self.detect_features(
            input_frame)
        self.coarse_descriptor = self.build_coarse_descriptor(input_frame)

    def _crop_frame(self, frame):
        return frame[self.VT_IMG_CROP_Y_RANGE, self.VT_IMG_CROP_X_RANGE]

    def convert_frame(self, input_frame):
        cropped = self._crop_frame(input_frame)
        resized = cv2.resize(cropped, (self.VT_IMG_RESIZE_X_RANGE,
                                       self.VT_IMG_RESIZE_Y_RANGE))
        resized = resized.astype(np.float32)

        padded = np.pad(
            resized,
            ((self.PATCH_SIZE_Y_K // 2, self.PATCH_SIZE_Y_K // 2),
             (self.PATCH_SIZE_X_K // 2, self.PATCH_SIZE_X_K // 2)),
            mode="reflect",
        )
        normalized = np.zeros_like(resized)

        for y in range(self.VT_IMG_RESIZE_Y_RANGE):
            for x in range(self.VT_IMG_RESIZE_X_RANGE):
                patch = padded[y:y + self.PATCH_SIZE_Y_K,
                               x:x + self.PATCH_SIZE_X_K]
                std = patch.std()
                if std < 1e-6:
                    normalized[y, x] = 0.0
                else:
                    normalized[y, x] = (resized[y, x] - patch.mean()) / std

        return normalized / 255.0

    @staticmethod
    def build_coarse_descriptor(frame):
        height, width = frame.shape[:2]
        x0 = int(width * 0.2)
        x1 = int(width * 0.8)
        y0 = int(height * 0.2)
        y1 = int(height * 0.8)
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            crop = frame
        resized = cv2.resize(crop, (32, 24)).astype(np.float32)
        vector = resized.reshape(-1)
        vector -= vector.mean()
        std = vector.std()
        if std > 1e-6:
            vector /= std
        return vector

    def detect_features(self, frame):
        cropped = self._crop_frame(frame)
        if cropped.ndim == 3:
            gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
        else:
            gray = cropped
        keypoints, descriptors = self.feature_detector.detectAndCompute(
            gray, None)
        return keypoints, descriptors

    def match_score(self, input_frame):
        current_template = self.convert_frame(input_frame)
        intensity_score = float(
            np.mean(np.abs(self.template - current_template)))

        _, descriptors = self.detect_features(input_frame)
        if descriptors is None or self.template_descriptors is None:
            return intensity_score

        if descriptors.dtype != np.float32:
            descriptors = descriptors.astype(np.float32)
        if self.template_descriptors.dtype != np.float32:
            template_descriptors = self.template_descriptors.astype(np.float32)
        else:
            template_descriptors = self.template_descriptors

        if len(descriptors) < 2 or len(template_descriptors) < 2:
            return intensity_score

        matches = self.matcher.knnMatch(template_descriptors, descriptors, k=2)
        filtered = []
        for pair in matches:
            if len(pair) != 2:
                continue
            first, second = pair
            if first.distance < 0.75 * second.distance:
                filtered.append(first.distance)

        if filtered:
            feature_score = float(np.median(filtered)) / 200.0
        else:
            feature_score = 1.0

        return 0.6 * intensity_score + 0.4 * feature_score


class ViewTemplateCollection:

    def __init__(self,
                 template_generator,
                 match_threshold,
                 global_decay,
                 recent_exclusion=50,
                 top_k_candidates=20,
                 loop_match_threshold=None):
        self.template_generator = template_generator
        self.match_threshold = match_threshold
        self.global_decay = global_decay
        self.recent_exclusion = recent_exclusion
        self.top_k_candidates = top_k_candidates
        self.loop_match_threshold = (loop_match_threshold if
                                     loop_match_threshold is not None else
                                     match_threshold * 1.15)

        self.templates: List[IntensityProfileTemplate] = []
        self.current_template: Optional[IntensityProfileTemplate] = None
        self._next_id = 0
        self._lock = threading.Lock()
        self.executor = ThreadPoolExecutor(
            max_workers=max(1, multiprocessing.cpu_count() // 2))

    def __getitem__(self, index):
        return self.templates[index]

    def bootstrap(self, input_frame, gc_xyz, hdc_yaw_height, frame_id=0):
        return self.add_keyframe(input_frame, gc_xyz, hdc_yaw_height, frame_id)

    def add_keyframe(self, input_frame, gc_xyz, hdc_yaw_height, frame_id):
        with self._lock:
            template_id = self._next_id
            self._next_id += 1
            template = self.template_generator(
                input_frame=input_frame,
                template_id=template_id,
                frame_id=frame_id,
                gc_xyz=gc_xyz,
                hdc_yaw_height=hdc_yaw_height,
            )
            self.templates.append(template)
            self.current_template = template
            return template

    def get_template(self, template_id):
        with self._lock:
            for template in self.templates:
                if template.template_id == template_id:
                    return template
        return None

    def match_frontend(self, input_frame):
        template = self.current_template
        if template is None:
            return FrontendMatch(template=None, score=float("inf"))
        return FrontendMatch(template=template,
                             score=template.match_score(input_frame))

    def detect_loop_closure(self, frame_id, input_frame):
        with self._lock:
            templates_snapshot = list(self.templates)

        if len(templates_snapshot) <= self.recent_exclusion:
            empty = LoopClosureMatch(False, None, (0.0, 0.0, 0.0),
                                     (0.0, 0.0), float("inf"))
            return empty, {"frame_id": frame_id, "coarse_scores": []}

        valid_templates = templates_snapshot[:-self.recent_exclusion]
        coarse_descriptor = IntensityProfileTemplate.build_coarse_descriptor(
            input_frame)
        descriptor_bank = np.vstack(
            [template.coarse_descriptor for template in valid_templates])
        coarse_distances = np.linalg.norm(descriptor_bank - coarse_descriptor,
                                          axis=1)

        top_k = min(self.top_k_candidates, len(valid_templates))
        top_indices = np.argsort(coarse_distances)[:top_k]
        coarse_scores = [(valid_templates[index].template_id,
                          float(coarse_distances[index]))
                         for index in top_indices]

        best_template = None
        best_score = float("inf")
        second_best_score = float("inf")
        for index in top_indices:
            template = valid_templates[index]
            score = template.match_score(input_frame)
            if score < best_score:
                second_best_score = best_score
                best_score = score
                best_template = template
            elif score < second_best_score:
                second_best_score = score

        ambiguous = (
            np.isfinite(second_best_score) and
            best_score > 0.92 * second_best_score and
            abs(second_best_score - best_score) < 0.02)

        if (best_template is None or best_score > self.loop_match_threshold or
                ambiguous):
            empty = LoopClosureMatch(False, None, (0.0, 0.0, 0.0),
                                     (0.0, 0.0), best_score)
            return empty, {
                "frame_id": frame_id,
                "coarse_scores": coarse_scores,
                "best_score": best_score,
                "second_best_score": second_best_score,
                "ambiguous": ambiguous,
            }

        match = LoopClosureMatch(
            matched=True,
            template_id=best_template.template_id,
            gc_xyz=best_template.gc_xyz,
            hdc_yaw_height=best_template.hdc_yaw_height,
            score=best_score,
            frame_id=best_template.frame_id,
        )
        return match, {
            "frame_id": frame_id,
            "coarse_scores": coarse_scores,
            "best_score": best_score,
            "second_best_score": second_best_score,
            "ambiguous": ambiguous,
        }

    def shutdown(self):
        self.executor.shutdown(wait=False)
