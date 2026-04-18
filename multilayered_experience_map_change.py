from typing import List, Optional
import numpy as np
import logging
from dataclasses import dataclass


# Clip the input angle to between -pi and pi radians
def clip_radian_180(angle):
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle <= -np.pi:
        angle += 2 * np.pi
    return angle


# Clip the input angle to between 0 and 2pi radians
def clip_radian_360(angle):
    while angle < 0:
        angle += 2 * np.pi
    while angle >= 2 * np.pi:
        angle -= 2 * np.pi
    return angle


# Get the minimum delta distance between two values assuming a wrap to zero at max
def get_min_delta(d1, d2, max):
    delta = min([abs(d1 - d2), max - abs(d1 - d2)])
    return delta


# Get the signed delta angle from angle1 to angle2 handling the wrap from 2pi to 0
def signed_delta_rad(angle1, angle2):
    dir = clip_radian_180(angle2 - angle1)

    delta_angle = abs(clip_radian_360(angle1) - clip_radian_360(angle2))

    if delta_angle < (2 * np.pi - delta_angle):
        if dir > 0:
            angle = delta_angle
        else:
            angle = -delta_angle
    else:
        if dir > 0:
            angle = 2 * np.pi - delta_angle
        else:
            angle = -(2 * np.pi - delta_angle)
    return angle


@dataclass
class ExperienceLink:
    """A directed link between two Experience objects"""
    target: 'Experience'
    heading_yaw_exp_rad: float
    facing_yaw_exp_rad: float
    d_xy: float
    d_z: float


class Experience:
    """A point in the experience map representing a specific location and orientation"""

    def __init__(self, parent, xGc, yGc, zGc, curYawHdc, curHeight, vt, x_exp,
                 y_exp, z_exp, yaw_exp_rad):
        self.xGc = float(xGc)  # 确保数据类型为float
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

    def link_to(self, target: 'Experience') -> None:
        """Create a new link from this experience to the target experience"""
        pm = self.parent_map
        d_xy = np.hypot(pm.ACCUM_DELTA_X, pm.ACCUM_DELTA_Y)  # 使用hypot替代sqrt
        heading_yaw_exp_rad = signed_delta_rad(
            self.yaw_exp_rad, -np.arctan2(pm.ACCUM_DELTA_Y, pm.ACCUM_DELTA_X))
        facing_yaw_exp_rad = signed_delta_rad(self.yaw_exp_rad,
                                              pm.ACCUM_DELTA_YAW)

        self.links.append(
            ExperienceLink(target=target,
                           heading_yaw_exp_rad=heading_yaw_exp_rad,
                           facing_yaw_exp_rad=facing_yaw_exp_rad,
                           d_xy=d_xy,
                           d_z=pm.ACCUM_DELTA_Z))


class ExperienceMap:

    def __init__(self, **kwargs):
        # 使用字典get方法设置默认值
        self.GC_X_DIM = kwargs.get("GC_X_DIM", 36)
        self.GC_Y_DIM = kwargs.get("GC_Y_DIM", 36)
        self.GC_Z_DIM = kwargs.get("GC_Z_DIM", 36)
        self.YAW_HEIGHT_HDC_Y_DIM = kwargs.get("YAW_HEIGHT_HDC_Y_DIM", 36)
        self.YAW_HEIGHT_HDC_H_DIM = kwargs.get("YAW_HEIGHT_HDC_H_DIM", 36)
        self.DELTA_EXP_GC_HDC_THRESHOLD = kwargs.get(
            "DELTA_EXP_GC_HDC_THRESHOLD", 5)
        self.EXP_LOOPS = kwargs.get("EXP_LOOPS", 1)
        self.EXP_CORRECTION = kwargs.get("EXP_CORRECTION", 0.1)

        self.exps: List[Experience] = []
        self.current_exp: Optional[Experience] = None
        self._reset_accumulators()
        self.history: List[Experience] = []

    def _reset_accumulators(self) -> None:
        """Reset all accumulator values to initial state"""
        self.ACCUM_DELTA_X = 0.0
        self.ACCUM_DELTA_Y = 0.0
        self.ACCUM_DELTA_Z = 0.0
        self.ACCUM_DELTA_YAW = 0.0

    def _calculate_delta_em(self, xGc, yGc, zGc, curYawHdc,
                            curHeight) -> float:
        """Calculate the experience map delta value"""
        if self.current_exp is None:
            return 0.0

        minDeltaX = get_min_delta(self.current_exp.xGc, xGc, self.GC_X_DIM)
        minDeltaY = get_min_delta(self.current_exp.yGc, yGc, self.GC_Y_DIM)
        minDeltaZ = get_min_delta(self.current_exp.zGc, zGc, self.GC_Z_DIM)

        # 优化Yaw计算
        minDeltaYaw = min(
            get_min_delta(self.current_exp.curYawHdc, curYawHdc,
                          self.YAW_HEIGHT_HDC_Y_DIM),
            get_min_delta(self.current_exp.curYawHdc,
                          (self.YAW_HEIGHT_HDC_Y_DIM / 2) - curYawHdc,
                          self.YAW_HEIGHT_HDC_Y_DIM))

        minDeltaHeight = get_min_delta(self.current_exp.curHeight, curHeight,
                                       self.YAW_HEIGHT_HDC_H_DIM)

        return np.sqrt(minDeltaX**2 + minDeltaY**2 + minDeltaZ**2 +
                       minDeltaYaw**2 + minDeltaHeight**2)

    def create_and_link_new_exp(self, vt, xGc, yGc, zGc, curYawHdc, curHeight):
        "Create a new experience and link current experience to it"

        new_x_exp = self.ACCUM_DELTA_X
        new_y_exp = self.ACCUM_DELTA_Y
        new_z_exp = self.ACCUM_DELTA_Z
        new_yaw_exp_rad = clip_radian_180(self.ACCUM_DELTA_YAW)

        # add contributions from the current exp, if one is available
        if self.current_exp is not None:
            new_x_exp += self.current_exp.x_exp
            new_y_exp += self.current_exp.y_exp
            new_z_exp += self.current_exp.z_exp
            new_yaw_exp_rad = clip_radian_180(self.ACCUM_DELTA_YAW)

        # create a new expereince
        new_exp = Experience(self, xGc, yGc, zGc, curYawHdc, curHeight, vt,
                             new_x_exp, new_y_exp, new_z_exp, new_yaw_exp_rad)

        if self.current_exp is not None:
            # link the current_exp for this one
            self.current_exp.link_to(new_exp)

        # add the new experience to the map
        self.exps.append(new_exp)

        # add this experience to the view template for efficient lookup
        vt.exps.append(new_exp)

        return new_exp

    def update(self, transV, yawRotV, heightV, xGc, yGc, zGc, curYawHdc,
               curHeight, vt):
        """Update the experience map with new movement and sensor data
        
        Args:
            transV (float): Translation velocity
            yawRotV (float): Yaw rotation velocity  
            heightV (float): Height velocity
            xGc (float): Grid cell x coordinate
            yGc (float): Grid cell y coordinate
            zGc (float): Grid cell z coordinate
            curYawHdc (float): Current yaw from head direction cells
            curHeight (float): Current height
            vt: Visual template object
        """
        # Update accumulators with movement
        self.ACCUM_DELTA_YAW = clip_radian_180(self.ACCUM_DELTA_YAW + yawRotV)
        self.ACCUM_DELTA_X += transV * np.cos(self.ACCUM_DELTA_YAW)
        self.ACCUM_DELTA_Y += transV * np.sin(self.ACCUM_DELTA_YAW)
        self.ACCUM_DELTA_Z += heightV

        # Calculate delta between current position and last experience
        delta_em = self._calculate_delta_em(xGc, yGc, zGc, curYawHdc,
                                            curHeight)

        # Create new experience if needed
        if len(vt.exps) == 0 or (delta_em > self.DELTA_EXP_GC_HDC_THRESHOLD):
            self.current_exp = self.create_and_link_new_exp(
                vt, xGc, yGc, zGc, curYawHdc, curHeight)
            self._reset_accumulators()
            self.ACCUM_DELTA_YAW = self.current_exp.yaw_exp_rad
            return

        # Handle view template changes
        if vt != self.current_exp.vt:
            self._handle_vt_change(vt, xGc, yGc, zGc, curYawHdc, curHeight)

        self.history.append(self.current_exp)

    def _handle_vt_change(self, vt, xGc, yGc, zGc, curYawHdc, curHeight):
        """Handle changes in visual template
        
        Args:
            vt: New visual template
            xGc, yGc, zGc: Grid cell coordinates
            curYawHdc: Current yaw
            curHeight: Current height
        """
        matched_exp = self._find_matching_experience(vt, xGc, yGc, zGc,
                                                     curYawHdc, curHeight)

        if matched_exp:
            if not self._link_exists(self.current_exp, matched_exp):
                self.current_exp.link_to(matched_exp)
        else:
            matched_exp = self.create_and_link_new_exp(vt, xGc, yGc, zGc,
                                                       curYawHdc, curHeight)

        self._reset_accumulators()
        self.ACCUM_DELTA_YAW = self.current_exp.yaw_exp_rad
        self.current_exp = matched_exp

        self._update_experience_map()

    def _find_matching_experience(self, vt, xGc, yGc, zGc, curYawHdc,
                                  curHeight):
        """Find matching experience for given parameters
        
        Returns:
            Experience or None if no match found
        """
        candidate_matches = []

        for exp in vt.exps:
            delta_em = self._calculate_match_delta(exp, xGc, yGc, zGc,
                                                   curYawHdc, curHeight)

            if delta_em < self.DELTA_EXP_GC_HDC_THRESHOLD:
                candidate_matches.append(exp)

        # Return None if multiple matches (ambiguous) or no matches
        if len(candidate_matches) != 1:
            if len(candidate_matches) > 1:
                logging.warning(
                    "Multiple candidate matches found - possible hash collision"
                )
            return None

        return candidate_matches[0]

    def _calculate_match_delta(self, exp, xGc, yGc, zGc, curYawHdc, curHeight):
        """Calculate delta between experience and current position"""
        minDeltaYaw = get_min_delta(exp.curYawHdc, curYawHdc,
                                    self.YAW_HEIGHT_HDC_Y_DIM)
        minDeltaHeight = get_min_delta(exp.curHeight, curHeight,
                                       self.YAW_HEIGHT_HDC_Y_DIM)

        return np.sqrt(
            get_min_delta(exp.xGc, xGc, self.GC_X_DIM)**2 +
            get_min_delta(exp.yGc, yGc, self.GC_Y_DIM)**2 +
            get_min_delta(exp.zGc, zGc, self.GC_Z_DIM)**2 + minDeltaYaw**2 +
            minDeltaHeight**2)

    def _link_exists(self, exp1, exp2):
        """Check if a link exists between two experiences"""
        return any(link.target == exp2 for link in exp1.links)

    def _update_experience_map(self):
        """Update experience map positions through iterative relaxation"""
        for _ in range(self.EXP_LOOPS):
            for e0 in self.exps:
                for link in e0.links:
                    e1 = link.target

                    # Calculate expected position based on link
                    lx = e0.x_exp + link.d_xy * np.cos(
                        e0.yaw_exp_rad + link.heading_yaw_exp_rad)
                    ly = e0.y_exp + link.d_xy * np.sin(
                        e0.yaw_exp_rad + link.heading_yaw_exp_rad)
                    lz = e0.z_exp + link.d_z

                    # Apply corrections
                    correction = self.EXP_CORRECTION
                    dx = (e1.x_exp - lx) * correction
                    dy = (e1.y_exp - ly) * correction
                    dz = (e1.z_exp - lz) * correction

                    e0.x_exp += dx
                    e0.y_exp += dy
                    e0.z_exp += dz
                    e1.x_exp -= dx
                    e1.y_exp -= dy
                    e1.z_exp -= dz

                    # Correct orientations
                    delta_yaw = signed_delta_rad(
                        e0.yaw_exp_rad + link.facing_yaw_exp_rad,
                        e1.yaw_exp_rad)

                    e0.yaw_exp_rad = clip_radian_180(e0.yaw_exp_rad +
                                                     delta_yaw * correction)
                    e1.yaw_exp_rad = clip_radian_180(e1.yaw_exp_rad -
                                                     delta_yaw * correction)
