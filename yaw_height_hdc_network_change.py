from __future__ import annotations

import math

import numpy as np
from scipy.signal import convolve2d


class yawHeightHdcNetwork:

    def __init__(self, **kwargs):
        self.YAW_HEIGHT_HDC_Y_DIM = kwargs.pop("YAW_HEIGHT_HDC_Y_DIM", 36)
        self.YAW_HEIGHT_HDC_H_DIM = kwargs.pop("YAW_HEIGHT_HDC_H_DIM", 36)

        self.YAW_HEIGHT_HDC_EXCIT_Y_DIM = kwargs.pop(
            "YAW_HEIGHT_HDC_EXCIT_Y_DIM", 8)
        self.YAW_HEIGHT_HDC_EXCIT_H_DIM = kwargs.pop(
            "YAW_HEIGHT_HDC_EXCIT_H_DIM", 8)
        self.YAW_HEIGHT_HDC_INHIB_Y_DIM = kwargs.pop(
            "YAW_HEIGHT_HDC_INHIB_Y_DIM", 5)
        self.YAW_HEIGHT_HDC_INHIB_H_DIM = kwargs.pop(
            "YAW_HEIGHT_HDC_INHIB_H_DIM", 5)

        self.YAW_HEIGHT_HDC_GLOBAL_INHIB = kwargs.pop(
            "YAW_HEIGHT_HDC_GLOBAL_INHIB", 0.0002)
        self.YAW_HEIGHT_HDC_VT_INJECT_ENERGY = kwargs.pop(
            "YAW_HEIGHT_HDC_VT_INJECT_ENERGY", 0.001)

        self.YAW_HEIGHT_HDC_EXCIT_Y_VAR = kwargs.pop(
            "YAW_HEIGHT_HDC_EXCIT_Y_VAR", 1.9)
        self.YAW_HEIGHT_HDC_EXCIT_H_VAR = kwargs.pop(
            "YAW_HEIGHT_HDC_EXCIT_H_VAR", 1.9)
        self.YAW_HEIGHT_HDC_INHIB_Y_VAR = kwargs.pop(
            "YAW_HEIGHT_HDC_INHIB_Y_VAR", 3.0)
        self.YAW_HEIGHT_HDC_INHIB_H_VAR = kwargs.pop(
            "YAW_HEIGHT_HDC_INHIB_H_VAR", 3.0)

        self.YAW_HEIGHT_HDC_PACKET_SIZE = kwargs.pop(
            "YAW_HEIGHT_HDC_PACKET_SIZE", 5)

        self.YAW_HEIGHT_HDC_Y_TH_SIZE = (2 * np.pi) / self.YAW_HEIGHT_HDC_Y_DIM
        self.YAW_HEIGHT_HDC_H_SIZE = (2 * np.pi) / self.YAW_HEIGHT_HDC_H_DIM

        self.YAW_HEIGHT_HDC_Y_SUM_SIN_LOOKUP = np.sin(
            np.arange(1, self.YAW_HEIGHT_HDC_Y_DIM + 1) *
            self.YAW_HEIGHT_HDC_Y_TH_SIZE)
        self.YAW_HEIGHT_HDC_Y_SUM_COS_LOOKUP = np.cos(
            np.arange(1, self.YAW_HEIGHT_HDC_Y_DIM + 1) *
            self.YAW_HEIGHT_HDC_Y_TH_SIZE)
        self.YAW_HEIGHT_HDC_H_SUM_SIN_LOOKUP = np.sin(
            np.arange(1, self.YAW_HEIGHT_HDC_H_DIM + 1) *
            self.YAW_HEIGHT_HDC_H_SIZE)
        self.YAW_HEIGHT_HDC_H_SUM_COS_LOOKUP = np.cos(
            np.arange(1, self.YAW_HEIGHT_HDC_H_DIM + 1) *
            self.YAW_HEIGHT_HDC_H_SIZE)

        self.YAW_HEIGHT_HDC_EXCIT_WEIGHT = self.create_yaw_height_hdc_weights(
            self.YAW_HEIGHT_HDC_EXCIT_Y_DIM, self.YAW_HEIGHT_HDC_EXCIT_H_DIM,
            self.YAW_HEIGHT_HDC_EXCIT_Y_VAR, self.YAW_HEIGHT_HDC_EXCIT_H_VAR)
        self.YAW_HEIGHT_HDC_INHIB_WEIGHT = self.create_yaw_height_hdc_weights(
            self.YAW_HEIGHT_HDC_INHIB_Y_DIM, self.YAW_HEIGHT_HDC_INHIB_H_DIM,
            self.YAW_HEIGHT_HDC_INHIB_Y_VAR, self.YAW_HEIGHT_HDC_INHIB_H_VAR)

        self.YAW_HEIGHT_HDC = np.zeros(
            (self.YAW_HEIGHT_HDC_Y_DIM, self.YAW_HEIGHT_HDC_H_DIM),
            dtype=np.float32)
        yaw_index, height_index = self.get_hdc_initial_pos()
        self.YAW_HEIGHT_HDC[yaw_index, height_index] = 1.0

        self.MAX_ACTIVE_YAW_HEIGHT_HIS_PATH = [yaw_index, height_index]

    def get_hdc_initial_pos(self):
        return self.YAW_HEIGHT_HDC_Y_DIM // 2, self.YAW_HEIGHT_HDC_H_DIM // 2

    def create_yaw_height_hdc_weights(self, yawDim, heightDim, yawVar,
                                      heightVar):
        yaw = np.arange(yawDim) - math.floor(yawDim / 2)
        height = np.arange(heightDim) - math.floor(heightDim / 2)
        yaw_grid, height_grid = np.meshgrid(yaw, height, indexing="ij")
        weight = (
            np.exp(-(yaw_grid**2) / (2 * yawVar**2)) /
            (yawVar * np.sqrt(2 * np.pi)) *
            np.exp(-(height_grid**2) / (2 * heightVar**2)) /
            (heightVar * np.sqrt(2 * np.pi)))
        return weight / np.sum(weight)

    def get_current_yaw_height_value(self):
        temp = self.YAW_HEIGHT_HDC
        yaw_marginal = np.sum(temp, axis=1)
        height_marginal = np.sum(temp, axis=0)

        yaw_sum_sin = float(
            np.sum(self.YAW_HEIGHT_HDC_Y_SUM_SIN_LOOKUP * yaw_marginal))
        yaw_sum_cos = float(
            np.sum(self.YAW_HEIGHT_HDC_Y_SUM_COS_LOOKUP * yaw_marginal))
        height_sum_sin = float(
            np.sum(self.YAW_HEIGHT_HDC_H_SUM_SIN_LOOKUP * height_marginal))
        height_sum_cos = float(
            np.sum(self.YAW_HEIGHT_HDC_H_SUM_COS_LOOKUP * height_marginal))

        yaw_value = np.mod(
            np.arctan2(yaw_sum_sin, yaw_sum_cos) / self.YAW_HEIGHT_HDC_Y_TH_SIZE,
            self.YAW_HEIGHT_HDC_Y_DIM)
        height_value = np.mod(
            np.arctan2(height_sum_sin, height_sum_cos) /
            self.YAW_HEIGHT_HDC_H_SIZE, self.YAW_HEIGHT_HDC_H_DIM)
        return yaw_value, height_value

    def yaw_height_hdc_iteration(self, ododelta, loop_match=None):
        yaw_rot = ododelta[1]
        height_delta = ododelta[2]

        if loop_match is not None and loop_match.matched:
            act_yaw = int(
                np.clip(round(loop_match.hdc_yaw_height[0]), 0,
                        self.YAW_HEIGHT_HDC_Y_DIM - 1))
            act_height = int(
                np.clip(round(loop_match.hdc_yaw_height[1]), 0,
                        self.YAW_HEIGHT_HDC_H_DIM - 1))
            self.YAW_HEIGHT_HDC[
                act_yaw,
                act_height] += self.YAW_HEIGHT_HDC_VT_INJECT_ENERGY

        self.YAW_HEIGHT_HDC = convolve2d(self.YAW_HEIGHT_HDC,
                                         self.YAW_HEIGHT_HDC_EXCIT_WEIGHT,
                                         mode="same",
                                         boundary="wrap")
        self.YAW_HEIGHT_HDC -= convolve2d(self.YAW_HEIGHT_HDC,
                                          self.YAW_HEIGHT_HDC_INHIB_WEIGHT,
                                          mode="same",
                                          boundary="wrap")

        self.YAW_HEIGHT_HDC[self.YAW_HEIGHT_HDC <
                            self.YAW_HEIGHT_HDC_GLOBAL_INHIB] = 0.0
        mask = self.YAW_HEIGHT_HDC >= self.YAW_HEIGHT_HDC_GLOBAL_INHIB
        self.YAW_HEIGHT_HDC[mask] -= self.YAW_HEIGHT_HDC_GLOBAL_INHIB

        total = float(np.sum(self.YAW_HEIGHT_HDC))
        if total > 0:
            self.YAW_HEIGHT_HDC /= total

        if yaw_rot != 0:
            self.YAW_HEIGHT_HDC = self._fractional_roll(
                self.YAW_HEIGHT_HDC, yaw_rot / self.YAW_HEIGHT_HDC_Y_TH_SIZE,
                axis=0)
        if height_delta != 0:
            self.YAW_HEIGHT_HDC = self._fractional_roll(
                self.YAW_HEIGHT_HDC,
                height_delta / self.YAW_HEIGHT_HDC_H_SIZE,
                axis=1)

        self.MAX_ACTIVE_YAW_HEIGHT_HIS_PATH = self.get_current_yaw_height_value(
        )
        return self.MAX_ACTIVE_YAW_HEIGHT_HIS_PATH

    def _fractional_roll(self, matrix, shift, axis):
        whole = int(np.floor(shift))
        frac = shift - whole
        if frac == 0:
            return np.roll(matrix, whole, axis=axis)
        rolled_a = np.roll(matrix, whole, axis=axis)
        rolled_b = np.roll(matrix, whole + 1, axis=axis)
        return rolled_a * (1.0 - frac) + rolled_b * frac
