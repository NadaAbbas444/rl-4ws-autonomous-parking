"""Four-wheel-steering (double Ackermann) kinematics.

The vehicle is described by an extended kinematic bicycle model with a steerable
front *and* rear virtual wheel. The reference point (``base_link``) sits on the
longitudinal axis, ``lf`` behind the front axle and ``lr = wheelbase - lf`` in
front of the rear axle.

    beta      = atan((lf * tan(df) + lr * tan(dr)) / L)      # side-slip angle
    x_dot     = v * cos(psi + beta)
    y_dot     = v * sin(psi + beta)
    psi_dot   = v * cos(beta) * (tan(df) - tan(dr)) / L

Special cases: ``dr = 0`` is ordinary front steering, ``dr = -df`` is
counter-phase (about half the turning radius) and ``dr = df`` is crab motion
(pure translation at angle ``df``).

This module is pure numpy so it can be shared by the RL environment, the ROS 2
controller and the Isaac Sim scripts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class VehicleParams:
    wheelbase: float = 0.24
    track: float = 0.20
    lf: float = 0.12
    body_length: float = 0.32
    body_width: float = 0.24
    wheel_radius: float = 0.0425
    wheel_width: float = 0.03
    max_steer: float = 0.5
    max_steer_rate: float = 2.0
    max_speed: float = 0.5
    max_accel: float = 1.0

    @property
    def lr(self) -> float:
        return self.wheelbase - self.lf

    @property
    def wheel_positions(self) -> np.ndarray:
        """(4, 2) wheel contact points relative to base_link: FL, FR, RL, RR."""
        h = self.track / 2.0
        return np.array(
            [[self.lf, h], [self.lf, -h], [-self.lr, h], [-self.lr, -h]], dtype=float
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "VehicleParams":
        """Load from the flat ``key: value`` robot_params.yaml (no PyYAML needed)."""
        known = {f.name for f in fields(cls)}
        values: dict[str, float] = {}
        for raw in Path(path).read_text().splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            key, val = (s.strip() for s in line.split(":", 1))
            if key in known and val:
                values[key] = float(val)
        return cls(**values)

    def to_dict(self) -> dict:
        return asdict(self)


WHEEL_NAMES = ("front_left", "front_right", "rear_left", "rear_right")


def wrap_angle(a):
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


def slip_and_yaw_rate(v: float, df: float, dr: float, p: VehicleParams) -> tuple[float, float]:
    tf, tr = np.tan(df), np.tan(dr)
    beta = float(np.arctan((p.lf * tr + p.lr * tf) / p.wheelbase))
    yaw_rate = float(v * np.cos(beta) * (tf - tr) / p.wheelbase)
    return beta, yaw_rate


def turning_radius(df: float, dr: float, p: VehicleParams) -> float:
    """Radius of the path travelled by base_link (inf for straight/crab motion)."""
    beta, w = slip_and_yaw_rate(1.0, df, dr, p)
    return float("inf") if abs(w) < 1e-12 else 1.0 / abs(w)


@dataclass
class VehicleState:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    v: float = 0.0
    df: float = 0.0
    dr: float = 0.0

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.yaw, self.v, self.df, self.dr], dtype=float)


def _approach(cur: float, target: float, max_delta: float) -> float:
    return cur + float(np.clip(target - cur, -max_delta, max_delta))


def step(
    s: VehicleState,
    cmd_v: float,
    cmd_df: float,
    cmd_dr: float,
    dt: float,
    p: VehicleParams,
) -> VehicleState:
    """Advance one step with first-order actuator limits (accel + steering rate)."""
    cmd_v = float(np.clip(cmd_v, -p.max_speed, p.max_speed))
    cmd_df = float(np.clip(cmd_df, -p.max_steer, p.max_steer))
    cmd_dr = float(np.clip(cmd_dr, -p.max_steer, p.max_steer))

    v = _approach(s.v, cmd_v, p.max_accel * dt)
    df = _approach(s.df, cmd_df, p.max_steer_rate * dt)
    dr = _approach(s.dr, cmd_dr, p.max_steer_rate * dt)

    beta, w = slip_and_yaw_rate(v, df, dr, p)
    yaw_mid = s.yaw + 0.5 * w * dt  # midpoint integration
    x = s.x + v * np.cos(yaw_mid + beta) * dt
    y = s.y + v * np.sin(yaw_mid + beta) * dt
    yaw = float(wrap_angle(s.yaw + w * dt))
    return VehicleState(float(x), float(y), yaw, v, df, dr)


def wheel_commands(
    v: float, df: float, dr: float, p: VehicleParams
) -> tuple[np.ndarray, np.ndarray]:
    """Per-wheel steering angles [rad] and ground speeds [m/s] (double Ackermann).

    Every wheel is aligned with its own velocity, so all wheel normals meet at the
    instantaneous centre of rotation and the tyres do not scrub. Angles are folded
    into [-pi/2, pi/2] with the speed sign flipped, so reversing does not spin the
    steering joints round. Order: FL, FR, RL, RR.
    """
    v_dir = v if abs(v) > 1e-9 else 1.0  # angles are defined even when stopped
    beta, w = slip_and_yaw_rate(v_dir, df, dr, p)
    vx, vy = v_dir * np.cos(beta), v_dir * np.sin(beta)
    pos = p.wheel_positions
    wx = vx - w * pos[:, 1]
    wy = vy + w * pos[:, 0]
    angles = np.arctan2(wy, wx)
    speeds = np.hypot(wx, wy)
    flip = np.abs(angles) > np.pi / 2
    angles = np.where(flip, wrap_angle(angles + np.pi), angles)
    speeds = np.where(flip, -speeds, speeds)
    if abs(v) <= 1e-9:
        speeds = np.zeros(4)
    return angles, speeds


def body_twist_from_wheels(
    angles: np.ndarray, speeds: np.ndarray, p: VehicleParams
) -> tuple[float, float, float]:
    """Least-squares (vx, vy, yaw_rate) of base_link from measured wheel states.

    Each wheel i satisfies  speed_i * [cos a_i, sin a_i] = [vx - w*y_i, vy + w*x_i].
    Used for wheel odometry; robust to one slightly slipping wheel.
    """
    pos = p.wheel_positions
    a_rows, b = [], []
    for (xi, yi), ai, si in zip(pos, angles, speeds):
        a_rows.append([1.0, 0.0, -yi])
        b.append(si * np.cos(ai))
        a_rows.append([0.0, 1.0, xi])
        b.append(si * np.sin(ai))
    sol, *_ = np.linalg.lstsq(np.asarray(a_rows), np.asarray(b), rcond=None)
    return float(sol[0]), float(sol[1]), float(sol[2])


def classify_steering_mode(df: float, dr: float, eps: float = 0.05) -> str:
    """Label the current steering configuration (used for evaluation stats)."""
    if abs(dr) < eps:
        return "front_only" if abs(df) >= eps else "straight"
    if abs(df) < eps:
        return "rear_only"
    return "counter_phase" if np.sign(df) != np.sign(dr) else "in_phase"
