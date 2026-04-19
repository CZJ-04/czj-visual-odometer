from __future__ import annotations

import math

import numpy as np
from scipy.signal import fftconvolve


class GridCellsNetwork:

    def __init__(self, **kwargs):
        self.GC_X_DIM = kwargs.pop("GC_X_DIM", 36)
        self.GC_Y_DIM = kwargs.pop("GC_Y_DIM", 36)
        self.GC_Z_DIM = kwargs.pop("GC_Z_DIM", 36)

        self.GC_EXCIT_X_DIM = kwargs.pop("GC_EXCIT_X_DIM", 7)
        self.GC_EXCIT_Y_DIM = kwargs.pop("GC_EXCIT_Y_DIM", 7)
        self.GC_EXCIT_Z_DIM = kwargs.pop("GC_EXCIT_Z_DIM", 7)
        self.GC_INHIB_X_DIM = kwargs.pop("GC_INHIB_X_DIM", 5)
        self.GC_INHIB_Y_DIM = kwargs.pop("GC_INHIB_Y_DIM", 5)
        self.GC_INHIB_Z_DIM = kwargs.pop("GC_INHIB_Z_DIM", 5)

        self.GC_GLOBAL_INHIB = kwargs.pop("GC_GLOBAL_INHIB", 0.0002)
        self.GC_VT_INJECT_ENERGY = kwargs.pop("GC_VT_INJECT_ENERGY", 0.1)

        self.GC_EXCIT_X_VAR = kwargs.pop("GC_EXCIT_X_VAR", 1.5)
        self.GC_EXCIT_Y_VAR = kwargs.pop("GC_EXCIT_Y_VAR", 2.5)
        self.GC_EXCIT_Z_VAR = kwargs.pop("GC_EXCIT_Z_VAR", 1.5)
        self.GC_INHIB_X_VAR = kwargs.pop("GC_INHIB_X_VAR", 2.0)
        self.GC_INHIB_Y_VAR = kwargs.pop("GC_INHIB_Y_VAR", 2.0)
        self.GC_INHIB_Z_VAR = kwargs.pop("GC_INHIB_Z_VAR", 2.0)

        self.GC_PACKET_SIZE = kwargs.pop("GC_PACKET_SIZE", 4)
        self.GC_X_TH_SIZE = 2 * np.pi / self.GC_X_DIM
        self.GC_Y_TH_SIZE = 2 * np.pi / self.GC_Y_DIM
        self.GC_Z_TH_SIZE = 2 * np.pi / self.GC_Z_DIM

        self.GC_X_SUM_SIN_LOOKUP = np.sin(
            np.arange(1, self.GC_X_DIM + 1) * self.GC_X_TH_SIZE)
        self.GC_X_SUM_COS_LOOKUP = np.cos(
            np.arange(1, self.GC_X_DIM + 1) * self.GC_X_TH_SIZE)
        self.GC_Y_SUM_SIN_LOOKUP = np.sin(
            np.arange(1, self.GC_Y_DIM + 1) * self.GC_Y_TH_SIZE)
        self.GC_Y_SUM_COS_LOOKUP = np.cos(
            np.arange(1, self.GC_Y_DIM + 1) * self.GC_Y_TH_SIZE)
        self.GC_Z_SUM_SIN_LOOKUP = np.sin(
            np.arange(1, self.GC_Z_DIM + 1) * self.GC_Z_TH_SIZE)
        self.GC_Z_SUM_COS_LOOKUP = np.cos(
            np.arange(1, self.GC_Z_DIM + 1) * self.GC_Z_TH_SIZE)

        self.GC_MAX_X_WRAP = list(range(self.GC_X_DIM - self.GC_PACKET_SIZE,
                                        self.GC_X_DIM)) + list(
                                            range(0, self.GC_X_DIM)) + list(
                                                range(0, self.GC_PACKET_SIZE))
        self.GC_MAX_Y_WRAP = list(range(self.GC_Y_DIM - self.GC_PACKET_SIZE,
                                        self.GC_Y_DIM)) + list(
                                            range(0, self.GC_Y_DIM)) + list(
                                                range(0, self.GC_PACKET_SIZE))
        self.GC_MAX_Z_WRAP = list(range(self.GC_Z_DIM - self.GC_PACKET_SIZE,
                                        self.GC_Z_DIM)) + list(
                                            range(0, self.GC_Z_DIM)) + list(
                                                range(0, self.GC_PACKET_SIZE))

        self.GC_EXCIT_WEIGHT = self.create_gc_weights(
            self.GC_EXCIT_X_DIM, self.GC_EXCIT_Y_DIM, self.GC_EXCIT_Z_DIM,
            self.GC_EXCIT_X_VAR, self.GC_EXCIT_Y_VAR, self.GC_EXCIT_Z_VAR)
        self.GC_INHIB_WEIGHT = self.create_gc_weights(
            self.GC_INHIB_X_DIM, self.GC_INHIB_Y_DIM, self.GC_INHIB_Z_DIM,
            self.GC_INHIB_X_VAR, self.GC_INHIB_Y_VAR, self.GC_INHIB_Z_VAR)

        self.GRIDCELLS = np.zeros(
            (self.GC_X_DIM, self.GC_Y_DIM, self.GC_Z_DIM), dtype=np.float32)
        gc_x, gc_y, gc_z = self.get_gc_initial_pos()
        self.GRIDCELLS[gc_x, gc_y, gc_z] = 1.0
        self.MAX_ACTIVE_XYZ_PATH = [gc_x, gc_y, gc_z]

    def get_gc_initial_pos(self):
        return self.GC_X_DIM // 2, self.GC_Y_DIM // 2, self.GC_Z_DIM // 2

    def create_gc_weights(self, xDim, yDim, zDim, xVar, yVar, zVar):
        x = np.arange(xDim) - math.floor(xDim / 2)
        y = np.arange(yDim) - math.floor(yDim / 2)
        z = np.arange(zDim) - math.floor(zDim / 2)
        x_grid, y_grid, z_grid = np.meshgrid(x, y, z, indexing="ij")
        weight = (
            np.exp(-(x_grid**2) / (2 * xVar**2)) /
            (xVar * np.sqrt(2 * np.pi)) *
            np.exp(-(y_grid**2) / (2 * yVar**2)) /
            (yVar * np.sqrt(2 * np.pi)) *
            np.exp(-(z_grid**2) / (2 * zVar**2)) /
            (zVar * np.sqrt(2 * np.pi)))
        return weight / np.sum(weight)

    def _wrap_convolve(self, matrix, kernel):
        pad_x = kernel.shape[0] // 2
        pad_y = kernel.shape[1] // 2
        pad_z = kernel.shape[2] // 2
        padded = np.pad(matrix, ((pad_x, pad_x), (pad_y, pad_y),
                                 (pad_z, pad_z)),
                        mode="wrap")
        convolved = fftconvolve(padded, kernel, mode="same")
        return convolved[pad_x:pad_x + self.GC_X_DIM, pad_y:pad_y +
                         self.GC_Y_DIM, pad_z:pad_z + self.GC_Z_DIM]

    def get_gc_xyz(self):
        x, y, z = np.unravel_index(self.GRIDCELLS.argmax(),
                                   self.GRIDCELLS.shape)
        x_range = self.GC_MAX_X_WRAP[x:x + self.GC_PACKET_SIZE * 2 + 1]
        y_range = self.GC_MAX_Y_WRAP[y:y + self.GC_PACKET_SIZE * 2 + 1]
        z_range = self.GC_MAX_Z_WRAP[z:z + self.GC_PACKET_SIZE * 2 + 1]

        temp = self.GRIDCELLS[np.ix_(x_range, y_range, z_range)]
        x_sum = np.sum(temp, axis=(1, 2))
        y_sum = np.sum(temp, axis=(0, 2))
        z_sum = np.sum(temp, axis=(0, 1))

        x_value = np.mod(
            np.arctan2(np.sum(self.GC_X_SUM_SIN_LOOKUP[x_range] * x_sum),
                       np.sum(self.GC_X_SUM_COS_LOOKUP[x_range] * x_sum)) /
            self.GC_X_TH_SIZE, self.GC_X_DIM)
        y_value = np.mod(
            np.arctan2(np.sum(self.GC_Y_SUM_SIN_LOOKUP[y_range] * y_sum),
                       np.sum(self.GC_Y_SUM_COS_LOOKUP[y_range] * y_sum)) /
            self.GC_Y_TH_SIZE, self.GC_Y_DIM)
        z_value = np.mod(
            np.arctan2(np.sum(self.GC_Z_SUM_SIN_LOOKUP[z_range] * z_sum),
                       np.sum(self.GC_Z_SUM_COS_LOOKUP[z_range] * z_sum)) /
            self.GC_Z_TH_SIZE, self.GC_Z_DIM)

        return x_value, y_value, z_value

    def gc_iteration(self, ododelta, loop_match=None):
        trans_v, yaw_rot_v, height_v = ododelta

        if loop_match is not None and loop_match.matched:
            act_x = int(
                np.clip(round(loop_match.gc_xyz[0]), 0, self.GC_X_DIM - 1))
            act_y = int(
                np.clip(round(loop_match.gc_xyz[1]), 0, self.GC_Y_DIM - 1))
            act_z = int(
                np.clip(round(loop_match.gc_xyz[2]), 0, self.GC_Z_DIM - 1))
            self.GRIDCELLS[act_x, act_y, act_z] += self.GC_VT_INJECT_ENERGY

        self.GRIDCELLS = self._wrap_convolve(self.GRIDCELLS,
                                             self.GC_EXCIT_WEIGHT)
        self.GRIDCELLS -= self._wrap_convolve(self.GRIDCELLS,
                                              self.GC_INHIB_WEIGHT)

        self.GRIDCELLS[self.GRIDCELLS < self.GC_GLOBAL_INHIB] = 0.0
        mask = self.GRIDCELLS >= self.GC_GLOBAL_INHIB
        self.GRIDCELLS[mask] -= self.GC_GLOBAL_INHIB

        total = float(np.sum(self.GRIDCELLS))
        if total > 0:
            self.GRIDCELLS /= total

        if trans_v != 0:
            for z_index in range(self.GC_Z_DIM):
                angle = z_index * self.GC_Z_TH_SIZE + yaw_rot_v
                shift_x = trans_v * math.cos(angle)
                shift_y = trans_v * math.sin(angle)
                plane = self.GRIDCELLS[:, :, z_index]
                plane = self._fractional_roll(plane, shift_x, axis=0)
                plane = self._fractional_roll(plane, shift_y, axis=1)
                self.GRIDCELLS[:, :, z_index] = plane

        if height_v != 0:
            self.GRIDCELLS = self._fractional_roll(
                self.GRIDCELLS, height_v / self.GC_Z_TH_SIZE, axis=2)

        self.MAX_ACTIVE_XYZ_PATH = self.get_gc_xyz()
        return self.MAX_ACTIVE_XYZ_PATH

    def _fractional_roll(self, matrix, shift, axis):
        whole = int(np.floor(shift))
        frac = shift - whole
        if frac == 0:
            return np.roll(matrix, whole, axis=axis)
        rolled_a = np.roll(matrix, whole, axis=axis)
        rolled_b = np.roll(matrix, whole + 1, axis=axis)
        return rolled_a * (1.0 - frac) + rolled_b * frac
