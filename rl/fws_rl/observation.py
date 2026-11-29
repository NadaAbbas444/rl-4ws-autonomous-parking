"""Observation builder, shared by the training env and the ROS 2 policy node.

Keeping this in one place guarantees the deployed policy sees exactly the same
vector layout and normalisation it was trained on.

Layout (all roughly in [-1, 1]):
    [ v / v_max, df / steer_max, dr / steer_max,            # 3  ego actuator state
      lidar_k / lidar_range  for k in n_beams,              # n  body-frame ranges, CCW from +x
      for each of max_goals slots:                          # 5 * max_goals
          dx_body / goal_scale, dy_body / goal_scale,
          cos(dyaw), sin(dyaw), valid ]
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .kinematics import VehicleParams, wrap_angle


@dataclass(frozen=True)
class ObsConfig:
    n_beams: int = 36
    lidar_range: float = 2.5  # [m]
    max_goals: int = 4
    goal_scale: float = 2.0  # [m] distance that maps to 1.0 (clipped at +-2)

    @property
    def dim(self) -> int:
        return 3 + self.n_beams + 5 * self.max_goals

    def beam_angles(self) -> np.ndarray:
        return np.arange(self.n_beams) * (2.0 * np.pi / self.n_beams)

    def to_dict(self) -> dict:
        return asdict(self)


def build_observation(
    v: float,
    df: float,
    dr: float,
    lidar: np.ndarray,
    pose: tuple[float, float, float],
    goals: np.ndarray,
    p: VehicleParams,
    cfg: ObsConfig,
) -> np.ndarray:
    """goals: (k, 3) array of [x, y, yaw] in the same frame as `pose`, k <= max_goals."""
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    goal_feats = np.zeros((cfg.max_goals, 5), dtype=np.float32)
    for i, (gx, gy, gyaw) in enumerate(np.asarray(goals, dtype=float)[: cfg.max_goals]):
        dx, dy = gx - x, gy - y
        bx, by = c * dx + s * dy, -s * dx + c * dy
        dyaw = float(wrap_angle(gyaw - yaw))
        goal_feats[i] = [
            np.clip(bx / cfg.goal_scale, -2, 2),
            np.clip(by / cfg.goal_scale, -2, 2),
            np.cos(dyaw),
            np.sin(dyaw),
            1.0,
        ]
    ego = np.array(
        [v / p.max_speed, df / p.max_steer, dr / p.max_steer], dtype=np.float32
    )
    rng = np.clip(np.asarray(lidar, dtype=np.float32) / cfg.lidar_range, 0.0, 1.0)
    return np.concatenate([ego, rng, goal_feats.ravel()]).astype(np.float32)


def resample_scan(
    ranges: np.ndarray, angle_min: float, angle_increment: float, range_max: float, cfg: ObsConfig
) -> np.ndarray:
    """Map a ROS LaserScan onto the env's beam layout (minimum over each beam's sector)."""
    ranges = np.asarray(ranges, dtype=float)
    ranges = np.where(np.isfinite(ranges) & (ranges > 0), ranges, range_max)
    scan_angles = wrap_angle(angle_min + np.arange(len(ranges)) * angle_increment)
    half = np.pi / cfg.n_beams
    out = np.full(cfg.n_beams, cfg.lidar_range, dtype=float)
    for k, a in enumerate(cfg.beam_angles()):
        sel = np.abs(wrap_angle(scan_angles - a)) <= half
        if sel.any():
            out[k] = ranges[sel].min()
    return np.minimum(out, cfg.lidar_range)
