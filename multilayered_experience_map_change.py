from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


def clip_radian_180(angle):
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle <= -np.pi:
        angle += 2 * np.pi
    return angle


def clip_radian_360(angle):
    while angle < 0:
        angle += 2 * np.pi
    while angle >= 2 * np.pi:
        angle -= 2 * np.pi
    return angle


def signed_delta_rad(angle1, angle2):
    direction = clip_radian_180(angle2 - angle1)
    delta_angle = abs(clip_radian_360(angle1) - clip_radian_360(angle2))

    if delta_angle < (2 * np.pi - delta_angle):
        return delta_angle if direction > 0 else -delta_angle
    return (2 * np.pi - delta_angle) if direction > 0 else -(2 * np.pi -
                                                                delta_angle)


@dataclass
class ExperienceLink:
    target: "Experience"
    heading_yaw_exp_rad: float
    facing_yaw_exp_rad: float
    d_xy: float
    d_z: float


class Experience:

    def __init__(self, parent, xGc, yGc, zGc, curYawHdc, curHeight, vt, x_exp,
                 y_exp, z_exp, yaw_exp_rad):
        self.xGc = float(xGc)
        self.yGc = float(yGc)
        self.zGc = float(zGc)
        self.curYawHdc = float(curYawHdc)
        self.curHeight = float(curHeight)

        self.x_exp = float(x_exp)
        self.y_exp = float(y_exp)
        self.z_exp = float(z_exp)
        self.yaw_exp_rad = float(yaw_exp_rad)

        self.parent_map = parent
        self.vt = vt
        self.links: List[ExperienceLink] = []

    def link_to(self, target, delta_x, delta_y, delta_z, target_yaw_exp_rad):
        d_xy = float(np.hypot(delta_x, delta_y))
        heading = float(np.arctan2(delta_y, delta_x)) if d_xy > 1e-9 else 0.0

        heading_yaw_exp_rad = signed_delta_rad(self.yaw_exp_rad, heading)
        facing_yaw_exp_rad = signed_delta_rad(self.yaw_exp_rad,
                                              target_yaw_exp_rad)

        self.links.append(
            ExperienceLink(
                target=target,
                heading_yaw_exp_rad=heading_yaw_exp_rad,
                facing_yaw_exp_rad=facing_yaw_exp_rad,
                d_xy=d_xy,
                d_z=float(delta_z),
            ))


class ExperienceMap:

    def __init__(self, **kwargs):
        self.EXP_LOOPS = kwargs.get("EXP_LOOPS", 8)
        self.EXP_CORRECTION = kwargs.get("EXP_CORRECTION", 0.08)
        self.MAX_RELAX_POSITION_STEP = kwargs.get("MAX_RELAX_POSITION_STEP",
                                                  0.35)
        self.MAX_RELAX_YAW_STEP = kwargs.get("MAX_RELAX_YAW_STEP", 0.08)
        self.MAX_LOOP_CLOSURE_POSITION_JUMP = kwargs.get(
            "MAX_LOOP_CLOSURE_POSITION_JUMP", 120.0)
        self.MAX_LOOP_CLOSURE_Z_JUMP = kwargs.get("MAX_LOOP_CLOSURE_Z_JUMP",
                                                  0.40)
        self.MAX_LOOP_CLOSURE_YAW_JUMP = kwargs.get(
            "MAX_LOOP_CLOSURE_YAW_JUMP", np.deg2rad(90.0))
        self.LOOP_SOURCE_CORRECTION = kwargs.get("LOOP_SOURCE_CORRECTION",
                                                 0.18)
        self.LOOP_TARGET_CORRECTION = kwargs.get("LOOP_TARGET_CORRECTION",
                                                 0.03)
        self.LOOP_MAX_LOCAL_STEP = kwargs.get("LOOP_MAX_LOCAL_STEP", 2.0)
        self.LOOP_MAX_LOCAL_YAW_STEP = kwargs.get("LOOP_MAX_LOCAL_YAW_STEP",
                                                  0.10)

        self.exps: List[Experience] = []
        self.current_exp: Optional[Experience] = None
        self.history: List[Experience] = []
        self.loop_closures_attempted = 0
        self.loop_closures_accepted = 0

        self._reset_accumulators()

    def _reset_accumulators(self):
        self.accum_dx = 0.0
        self.accum_dy = 0.0
        self.accum_dz = 0.0
        self.accum_dyaw = 0.0

    def update_motion(self, transV, yawRotV, heightV):
        base_yaw = self.current_exp.yaw_exp_rad if self.current_exp else 0.0
        self.accum_dyaw = clip_radian_180(self.accum_dyaw + float(yawRotV))
        motion_yaw = base_yaw + self.accum_dyaw

        self.accum_dx += float(transV) * np.cos(motion_yaw)
        self.accum_dy += float(transV) * np.sin(motion_yaw)
        self.accum_dz += float(heightV)

    def _create_experience(self, vt, xGc, yGc, zGc, curYawHdc, curHeight):
        x_exp, y_exp, z_exp, yaw_exp_rad = self.get_current_pose()

        exp = Experience(self, xGc, yGc, zGc, curYawHdc, curHeight, vt, x_exp,
                         y_exp, z_exp, yaw_exp_rad)
        self.exps.append(exp)
        vt.exps.append(exp)
        self.history.append(exp)
        return exp

    def record_keyframe(self, vt, xGc, yGc, zGc, curYawHdc, curHeight):
        new_exp = self._create_experience(vt, xGc, yGc, zGc, curYawHdc,
                                          curHeight)
        if self.current_exp is not None:
            self.current_exp.link_to(new_exp, self.accum_dx, self.accum_dy,
                                     self.accum_dz, new_exp.yaw_exp_rad)
        self.current_exp = new_exp
        self._reset_accumulators()
        return new_exp

    def apply_loop_closure(self, vt, xGc, yGc, zGc, curYawHdc, curHeight):
        self.loop_closures_attempted += 1
        matched_exp = self._select_loop_experience(vt, xGc, yGc, zGc,
                                                   curYawHdc, curHeight)
        if matched_exp is None:
            return None

        if self.current_exp is None or matched_exp is self.current_exp:
            return None

        current_pose = self.get_current_pose()
        position_jump = float(
            np.hypot(current_pose[0] - matched_exp.x_exp,
                     current_pose[1] - matched_exp.y_exp))
        z_jump = abs(current_pose[2] - matched_exp.z_exp)
        yaw_jump = abs(signed_delta_rad(current_pose[3], matched_exp.yaw_exp_rad))

        if (position_jump > self.MAX_LOOP_CLOSURE_POSITION_JUMP or
                z_jump > self.MAX_LOOP_CLOSURE_Z_JUMP or
                yaw_jump > self.MAX_LOOP_CLOSURE_YAW_JUMP):
            return None

        if self._link_exists(self.current_exp, matched_exp):
            return matched_exp

        self.current_exp.link_to(matched_exp, self.accum_dx, self.accum_dy,
                                 self.accum_dz, current_pose[3])
        self._apply_local_loop_correction(self.current_exp, matched_exp)
        self.loop_closures_accepted += 1

        self.history.append(self.current_exp)
        self._reset_accumulators()
        return matched_exp

    def _select_loop_experience(self, vt, xGc, yGc, zGc, curYawHdc, curHeight):
        if not vt.exps:
            return None

        best_exp = None
        best_score = float("inf")
        for exp in vt.exps:
            score = (
                abs(exp.xGc - xGc) + abs(exp.yGc - yGc) + abs(exp.zGc - zGc) +
                abs(exp.curYawHdc - curYawHdc) +
                abs(exp.curHeight - curHeight))
            if score < best_score:
                best_score = score
                best_exp = exp
        return best_exp

    def _link_exists(self, source, target):
        return any(link.target is target for link in source.links)

    def _apply_local_loop_correction(self, source, target):
        current_pose = self.get_current_pose()
        error_x = float(
            np.clip(target.x_exp - current_pose[0], -self.LOOP_MAX_LOCAL_STEP,
                    self.LOOP_MAX_LOCAL_STEP))
        error_y = float(
            np.clip(target.y_exp - current_pose[1], -self.LOOP_MAX_LOCAL_STEP,
                    self.LOOP_MAX_LOCAL_STEP))
        error_z = float(
            np.clip(target.z_exp - current_pose[2], -self.LOOP_MAX_LOCAL_STEP,
                    self.LOOP_MAX_LOCAL_STEP))
        error_yaw = float(
            np.clip(signed_delta_rad(current_pose[3], target.yaw_exp_rad),
                    -self.LOOP_MAX_LOCAL_YAW_STEP,
                    self.LOOP_MAX_LOCAL_YAW_STEP))

        source.x_exp += error_x * self.LOOP_SOURCE_CORRECTION
        source.y_exp += error_y * self.LOOP_SOURCE_CORRECTION
        source.z_exp += error_z * self.LOOP_SOURCE_CORRECTION
        source.yaw_exp_rad = clip_radian_180(source.yaw_exp_rad +
                                             error_yaw *
                                             self.LOOP_SOURCE_CORRECTION)

        target.x_exp -= error_x * self.LOOP_TARGET_CORRECTION
        target.y_exp -= error_y * self.LOOP_TARGET_CORRECTION
        target.z_exp -= error_z * self.LOOP_TARGET_CORRECTION
        target.yaw_exp_rad = clip_radian_180(target.yaw_exp_rad -
                                             error_yaw *
                                             self.LOOP_TARGET_CORRECTION)

    def relax(self):
        for _ in range(self.EXP_LOOPS):
            for source in self.exps:
                for link in source.links:
                    target = link.target

                    expected_x = source.x_exp + link.d_xy * np.cos(
                        source.yaw_exp_rad + link.heading_yaw_exp_rad)
                    expected_y = source.y_exp + link.d_xy * np.sin(
                        source.yaw_exp_rad + link.heading_yaw_exp_rad)
                    expected_z = source.z_exp + link.d_z

                    dx = (target.x_exp - expected_x) * self.EXP_CORRECTION
                    dy = (target.y_exp - expected_y) * self.EXP_CORRECTION
                    dz = (target.z_exp - expected_z) * self.EXP_CORRECTION
                    dx = float(
                        np.clip(dx, -self.MAX_RELAX_POSITION_STEP,
                                self.MAX_RELAX_POSITION_STEP))
                    dy = float(
                        np.clip(dy, -self.MAX_RELAX_POSITION_STEP,
                                self.MAX_RELAX_POSITION_STEP))
                    dz = float(
                        np.clip(dz, -self.MAX_RELAX_POSITION_STEP,
                                self.MAX_RELAX_POSITION_STEP))

                    source.x_exp += dx
                    source.y_exp += dy
                    source.z_exp += dz
                    target.x_exp -= dx
                    target.y_exp -= dy
                    target.z_exp -= dz

                    delta_yaw = signed_delta_rad(
                        source.yaw_exp_rad + link.facing_yaw_exp_rad,
                        target.yaw_exp_rad)
                    delta_yaw = float(
                        np.clip(delta_yaw, -self.MAX_RELAX_YAW_STEP,
                                self.MAX_RELAX_YAW_STEP))
                    source.yaw_exp_rad = clip_radian_180(source.yaw_exp_rad +
                                                         delta_yaw *
                                                         self.EXP_CORRECTION)
                    target.yaw_exp_rad = clip_radian_180(target.yaw_exp_rad -
                                                         delta_yaw *
                                                         self.EXP_CORRECTION)

    def get_current_pose(self):
        if self.current_exp is None:
            return 0.0, 0.0, 0.0, 0.0

        return (
            self.current_exp.x_exp + self.accum_dx,
            self.current_exp.y_exp + self.accum_dy,
            self.current_exp.z_exp + self.accum_dz,
            clip_radian_180(self.current_exp.yaw_exp_rad + self.accum_dyaw),
        )
