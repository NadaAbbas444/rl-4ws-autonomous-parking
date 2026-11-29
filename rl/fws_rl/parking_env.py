"""Gymnasium environment: autonomous parking for a four-wheel-steering robot.

Compared with the original thesis environment (ROS 1 / openai_ros), this one:

* controls the front and rear axles independently (continuous ``[v, df, dr]``),
  so counter-phase, in-phase/crab and front-only steering can all emerge;
* supports driving in reverse;
* parks into slots (pose + heading + stopped), not just reaching a point;
* offers several valid goal poses (parallel / perpendicular, both headings) and
  rewards the nearest one, so the policy decides which manoeuvre to use;
* runs at thousands of steps per second (pure numpy), and can inject VIO-like
  pose noise and drift for sim-to-sim transfer to Isaac Sim + ORB-SLAM3.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .geometry import raycast, rect_corners, rect_edges, rects_overlap
from .kinematics import VehicleParams, VehicleState, classify_steering_mode, step, wrap_angle
from .layouts import Layout, generate_layout, sample_start, sample_start_near_goal
from .observation import ObsConfig, build_observation


@dataclass(frozen=True)
class EnvConfig:
    dt: float = 0.1
    max_steps: int = 400
    rays_per_beam: int = 3
    layout_family: str | None = None  # None = random street/lot
    # curriculum level 0..1. It widens the start-pose spread, moves the start away from the
    # slot (reverse curriculum) and tightens the success tolerances from *_easy to final.
    difficulty: float = 1.0
    near_start_floor: float = 0.0  # min. share of starts placed near a goal (training only)
    front_only: bool = False  # ablation: lock the rear axle at 0
    # success tolerances
    pos_tol: float = 0.04  # [m]
    yaw_tol: float = np.deg2rad(8.0)
    speed_tol: float = 0.05  # [m/s]
    pos_tol_easy: float = 0.15  # tolerances at difficulty 0
    yaw_tol_easy: float = np.deg2rad(20.0)
    # reward weights
    w_progress: float = 1.0
    w_time: float = 0.005
    w_gear: float = 0.05
    w_steer_rate: float = 0.002
    w_slow: float = 0.05  # penalise speed close to the goal (teaches braking into the pose)
    slow_radius: float = 0.15  # [m]
    r_success: float = 20.0
    r_collision: float = 10.0
    yaw_weight: float = 0.3  # [m per rad] in the goal distance metric
    # VIO-like localisation error injected into the *observed* pose
    pose_noise_std: float = 0.0  # [m] white noise
    yaw_noise_std: float = 0.0  # [rad]
    drift_per_m: float = 0.0  # [m of random-walk per m travelled]

    def to_dict(self) -> dict:
        return asdict(self)


class FourWSParkingEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        vehicle: VehicleParams | None = None,
        config: EnvConfig | None = None,
        obs_config: ObsConfig | None = None,
        render_mode: str | None = None,
    ):
        super().__init__()
        self.p = vehicle or VehicleParams()
        self.cfg = config or EnvConfig()
        self.ocfg = obs_config or ObsConfig()
        self.render_mode = render_mode

        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(-2.0, 2.0, shape=(self.ocfg.dim,), dtype=np.float32)

        k, n = self.cfg.rays_per_beam, self.ocfg.n_beams
        offsets = (np.arange(k) - (k - 1) / 2) * (2 * np.pi / n) / max(k, 1)
        self._ray_body = (self.ocfg.beam_angles()[:, None] + offsets[None, :]).ravel()

        self.layout: Layout | None = None
        self.state = VehicleState()

    # ------------------------------------------------------------------ API
    def set_difficulty(self, d: float) -> None:
        self.cfg = replace(self.cfg, difficulty=float(np.clip(d, 0.0, 1.0)))

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        self.layout = options.get("layout") or generate_layout(
            self.np_random, self.p, family=options.get("family", self.cfg.layout_family),
            gap_factor=options.get("gap_factor"),
        )
        start = options.get("start")
        if start is None:
            d = self.cfg.difficulty
            if self.np_random.random() < max(self.cfg.near_start_floor, 1.0 - d):
                start = sample_start_near_goal(self.np_random, self.layout, self.p, d)
            if start is None:
                start = sample_start(self.np_random, self.layout, self.p, d)
        x, y, yaw = start
        self.state = VehicleState(x, y, yaw)
        self._obstacle_corners = [o.corners() for o in self.layout.obstacles]
        self._segments = np.concatenate([rect_edges(c) for c in self._obstacle_corners])
        self._goals = np.array([[g.x, g.y, g.yaw] for g in self.layout.goals])
        self._goal_kinds = [g.kind for g in self.layout.goals]
        self._steps = 0
        self._last_dir = 0
        self._gear_changes = 0
        self._drift = np.zeros(3)
        self._mode_counts: dict[str, int] = {}
        self._trail = [(x, y, 0.0)]
        self._done_reason = None
        self._dist, _ = self._goal_distance()
        return self._obs(), self._info()

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        cmd_v = a[0] * self.p.max_speed
        cmd_df = a[1] * self.p.max_steer
        cmd_dr = 0.0 if self.cfg.front_only else a[2] * self.p.max_steer

        prev = self.state
        self.state = step(prev, cmd_v, cmd_df, cmd_dr, self.cfg.dt, self.p)
        s = self.state
        self._steps += 1

        # localisation drift grows with distance travelled
        if self.cfg.drift_per_m > 0:
            travelled = np.hypot(s.x - prev.x, s.y - prev.y)
            sigma = self.cfg.drift_per_m * np.sqrt(travelled + 1e-12)
            self._drift += self.np_random.normal(0, 1, 3) * np.array([sigma, sigma, sigma / 0.5])

        # gear changes (direction reversals while actually moving)
        direction = int(np.sign(s.v)) if abs(s.v) > 0.1 * self.p.max_speed else 0
        gear_change = direction != 0 and self._last_dir != 0 and direction != self._last_dir
        if direction != 0:
            self._last_dir = direction
        self._gear_changes += int(gear_change)

        if abs(s.v) > 1e-3:
            mode = classify_steering_mode(s.df, s.dr)
            self._mode_counts[mode] = self._mode_counts.get(mode, 0) + 1

        dist, best = self._goal_distance()
        steer_rate = (abs(s.df - prev.df) + abs(s.dr - prev.dr)) / (self.p.max_steer_rate * self.cfg.dt)
        reward = (
            self.cfg.w_progress * (self._dist - dist) / self.p.body_length
            - self.cfg.w_time
            - self.cfg.w_gear * gear_change
            - self.cfg.w_steer_rate * steer_rate
            - self.cfg.w_slow * abs(s.v) / self.p.max_speed * float(np.exp(-dist / self.cfg.slow_radius))
        )
        self._dist = dist

        collided = self._collides()
        success = (not collided) and self._parked(best)
        terminated = collided or success
        if collided:
            reward -= self.cfg.r_collision
        if success:
            reward += self.cfg.r_success
        truncated = (not terminated) and self._steps >= self.cfg.max_steps
        self._trail.append((s.x, s.y, s.v))
        self._done_reason = ("parked" if success else "collision" if collided
                             else "timeout" if truncated else None)

        info = self._info()
        info.update(collision=collided, is_success=success, goal_kind=self._goal_kinds[best])
        return self._obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------- internals
    def _goal_errors(self) -> tuple[np.ndarray, np.ndarray]:
        s = self.state
        pos = np.hypot(self._goals[:, 0] - s.x, self._goals[:, 1] - s.y)
        yaw = np.abs(wrap_angle(self._goals[:, 2] - s.yaw))
        return pos, yaw

    def _goal_distance(self) -> tuple[float, int]:
        pos, yaw = self._goal_errors()
        d = pos + self.cfg.yaw_weight * yaw
        i = int(np.argmin(d))
        return float(d[i]), i

    def tolerances(self) -> tuple[float, float]:
        """Current (pos, yaw) success tolerances; they tighten with the curriculum."""
        d = self.cfg.difficulty
        c = self.cfg
        return (c.pos_tol_easy + d * (c.pos_tol - c.pos_tol_easy),
                c.yaw_tol_easy + d * (c.yaw_tol - c.yaw_tol_easy))

    def _parked(self, i: int) -> bool:
        pos, yaw = self._goal_errors()
        pos_tol, yaw_tol = self.tolerances()
        return bool(
            pos[i] < pos_tol
            and yaw[i] < yaw_tol
            and abs(self.state.v) < self.cfg.speed_tol
        )

    def _footprint(self) -> np.ndarray:
        s = self.state
        return rect_corners(s.x, s.y, s.yaw, self.p.body_length, self.p.body_width)

    def _collides(self) -> bool:
        fp = self._footprint()
        s = self.state
        reach = 0.5 * np.hypot(self.p.body_length, self.p.body_width)
        for o, c in zip(self.layout.obstacles, self._obstacle_corners):
            # broad phase on the larger obstacle dimension (walls are long)
            if np.hypot(o.x - s.x, o.y - s.y) > reach + 0.5 * np.hypot(o.length, o.width):
                continue
            if rects_overlap(fp, c):
                return True
        return False

    def _lidar(self) -> np.ndarray:
        s = self.state
        d = raycast(np.array([s.x, s.y]), s.yaw + self._ray_body, self._segments, self.ocfg.lidar_range)
        return d.reshape(self.ocfg.n_beams, self.cfg.rays_per_beam).min(axis=1)

    def estimated_pose(self) -> tuple[float, float, float]:
        s = self.state
        n = np.zeros(3)
        if self.cfg.pose_noise_std > 0 or self.cfg.yaw_noise_std > 0:
            n = self.np_random.normal(0, 1, 3) * np.array(
                [self.cfg.pose_noise_std, self.cfg.pose_noise_std, self.cfg.yaw_noise_std]
            )
        e = self._drift + n
        return s.x + e[0], s.y + e[1], float(wrap_angle(s.yaw + e[2]))

    def _obs(self) -> np.ndarray:
        s = self.state
        return build_observation(
            s.v, s.df, s.dr, self._lidar(), self.estimated_pose(), self._goals, self.p, self.ocfg
        )

    def _info(self) -> dict:
        pos, yaw = self._goal_errors()
        return {
            "family": self.layout.family,
            "gap": self.layout.gap,
            "valid_goals": list(self._goal_kinds),
            "pos_error": float(pos.min()),
            "gear_changes": self._gear_changes,
            "mode_counts": dict(self._mode_counts),
            "steps": self._steps,
        }

    # -------------------------------------------------------------- render
    def render(self):
        if self.render_mode != "rgb_array":
            return None
        from .render import render_frame

        return render_frame(self)
