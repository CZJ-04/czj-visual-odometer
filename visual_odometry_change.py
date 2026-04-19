from __future__ import annotations

from collections import deque
import math

import cv2
import numpy as np


def compare_segments(seg1, seg2, shift_length, compare_length):
    shift_length = min(shift_length, compare_length - 1)
    offsets = range(-shift_length, shift_length + 1)

    best_offset = 0
    best_diff = float("inf")

    for offset in offsets:
        if offset >= 0:
            left = seg1[offset:compare_length]
            right = seg2[:compare_length - offset]
        else:
            left = seg1[:compare_length + offset]
            right = seg2[-offset:compare_length]

        if len(left) == 0 or len(right) == 0:
            continue

        diff = float(np.mean(np.abs(left - right)))
        if diff < best_diff:
            best_diff = diff
            best_offset = offset

    return best_offset, best_diff


class VisualOdometry:

    def __init__(self, img_shape=None, **kwargs):
        if img_shape is not None:
            img_height, img_width = img_shape
        else:
            img_height, img_width = 120, 160

        self.yaw_rot_y_range = kwargs.get("ODO_IMG_YAW_ROT_Y_RANGE",
                                          slice(0, img_height))
        self.yaw_rot_x_range = kwargs.get("ODO_IMG_YAW_ROT_X_RANGE",
                                          slice(0, img_width))

        self.shift_match_hori = kwargs.get("ODO_SHIFT_MATCH_HORI", 26)
        self.shift_match_vert = kwargs.get("ODO_SHIFT_MATCH_VERT", 20)
        self.yaw_rot_scale = kwargs.get("ODO_YAW_ROT_V_SCALE", 1.0)
        self.trans_scale = kwargs.get("ODO_TRANS_V_SCALE", 30.0)
        self.height_scale = kwargs.get("ODO_HEIGHT_V_SCALE", 0.12)

        self.max_yaw_threshold = kwargs.get("MAX_YAW_ROT_V_THRESHOLD", 2.5)
        self.max_trans_threshold = kwargs.get("MAX_TRANS_V_THRESHOLD", 0.5)
        self.max_height_threshold = kwargs.get("MAX_HEIGHT_V_THRESHOLD", 0.45)

        self.fov_hori_degree = kwargs.get("FOV_HORI_DEGREE", 81.5)
        self.degree_to_radian = np.pi / 180.0

        self.prev_yaw_rot = kwargs.get("PREV_YAW_ROT_V", 0.0)
        self.prev_trans = kwargs.get("PREV_TRANS_V", 0.025)
        self.prev_height = kwargs.get("PREV_HEIGHT_V", 0.0)

        self.prev_yaw_profile = None
        self.prev_vertical_profile = None

        self.height_history = deque(maxlen=5)
        self.odometry = [0.0, 0.0, 0.0, 0.0]
        self.delta = [0.0, 0.0, 0.0]

        self.kp1 = []
        self.current_vertical_profile = np.zeros(img_height, dtype=np.float32)
        self.previous_vertical_profile = np.zeros(img_height, dtype=np.float32)
        self.current_vertical_offset = 0
        self.current_height_raw = 0.0
        self.current_height_filtered = 0.0

        self.detector = cv2.SIFT_create(
            nfeatures=0,
            nOctaveLayers=3,
            contrastThreshold=0.04,
            edgeThreshold=10,
            sigma=1.6,
        )

    def preprocess_image(self, image):
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(image)
        return cv2.GaussianBlur(enhanced, (3, 3), 0)

    def update(self, raw_img):
        processed = self.preprocess_image(raw_img)
        self.kp1 = self.detector.detect(processed, None)

        yaw_profile = self._horizontal_profile(processed)
        if self.prev_yaw_profile is None:
            self.prev_yaw_profile = yaw_profile
            vertical_profile = self._vertical_profile(processed, 0)
            self.prev_vertical_profile = vertical_profile
            self.current_vertical_profile = vertical_profile
            self.previous_vertical_profile = vertical_profile
            return self.odometry

        min_offset, min_diff = compare_segments(yaw_profile,
                                                self.prev_yaw_profile,
                                                self.shift_match_hori,
                                                len(yaw_profile))
        yaw_rot = self._calculate_yaw_rotation(min_offset, processed.shape[1])
        trans = self._calculate_translation(min_diff)
        height = self._calculate_height_change(processed, min_offset)

        self.prev_yaw_profile = yaw_profile
        self._update_odometry(trans, yaw_rot, height)
        return self.odometry

    def _normalize(self, values):
        values = values.astype(np.float32)
        values -= values.mean()
        std = values.std()
        if std > 1e-6:
            values /= std
        return values

    def _horizontal_profile(self, processed):
        sub_image = processed[self.yaw_rot_y_range, self.yaw_rot_x_range]
        return self._normalize(np.sum(sub_image, axis=0))

    def _vertical_profile(self, processed, yaw_offset):
        compensated = np.roll(processed, -yaw_offset, axis=1)
        height, width = compensated.shape[:2]
        band_half_width = max(1, int(width * 0.2))
        center = width // 2
        x0 = max(0, center - band_half_width)
        x1 = min(width, center + band_half_width)
        band = compensated[:, x0:x1]
        profile = self._normalize(np.sum(band, axis=1))
        return profile

    def _calculate_yaw_rotation(self, min_offset, image_width):
        hori_deg_per_pixel = self.fov_hori_degree / image_width
        yaw_rot = self.yaw_rot_scale * min_offset * hori_deg_per_pixel * self.degree_to_radian
        if abs(yaw_rot) > self.max_yaw_threshold:
            yaw_rot = self.prev_yaw_rot
        else:
            self.prev_yaw_rot = yaw_rot
        return yaw_rot

    def _calculate_translation(self, min_diff):
        trans = min_diff * self.trans_scale
        if trans > self.max_trans_threshold:
            trans = self.prev_trans
        else:
            self.prev_trans = trans
        return trans

    def _calculate_height_change(self, processed, yaw_offset):
        vertical_profile = self._vertical_profile(processed, yaw_offset)
        self.current_vertical_profile = vertical_profile

        if self.prev_vertical_profile is None:
            self.prev_vertical_profile = vertical_profile
            self.previous_vertical_profile = vertical_profile
            return 0.0

        self.previous_vertical_profile = self.prev_vertical_profile
        compare_length = min(len(vertical_profile), len(self.prev_vertical_profile))
        min_offset, min_diff = compare_segments(vertical_profile[:compare_length],
                                                self.prev_vertical_profile[:compare_length],
                                                self.shift_match_vert,
                                                compare_length)

        self.current_vertical_offset = min_offset
        if abs(min_offset) <= 1:
            height_raw = 0.0
        else:
            height_raw = np.sign(min_offset) * (
                abs(min_offset) / max(1, compare_length) * self.height_scale *
                (1.0 + min_diff))

        self.current_height_raw = float(height_raw)
        self.height_history.append(self.current_height_raw)
        height = float(np.median(np.asarray(self.height_history)))

        if abs(height) > self.max_height_threshold:
            height = self.prev_height
        else:
            self.prev_height = height

        self.current_height_filtered = height
        self.prev_vertical_profile = vertical_profile
        return height

    def _update_odometry(self, trans, yaw_rot, height):
        self.odometry[3] += yaw_rot
        self.odometry[0] += trans * math.cos(self.odometry[3])
        self.odometry[1] += trans * math.sin(self.odometry[3])
        self.odometry[2] += height
        self.delta = [trans, yaw_rot, height]
