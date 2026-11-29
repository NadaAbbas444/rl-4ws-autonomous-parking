"""Procedural parking-scene generator shared by the RL env and the Isaac Sim scene.

World frame: the curb runs along the x axis at y = 0 and the driving lane is at
y > 0. The free slot is always centred at x = 0.

Two layout families are generated:

* ``street``: cars parked lengthwise along the curb (a parallel-parking gap).
* ``lot``: cars parked nose-to-curb (a perpendicular bay). If the bay is wide
  enough, a parallel pose fits too, so the policy has to *choose*.

For every scene, all four candidate goals are tested: parallel with yaw 0 or pi,
and perpendicular with yaw +-pi/2. Only those that fit collision-free inside the
slot region are kept. Which manoeuvre type to use is therefore decided by the
geometry and the policy, not hard-coded.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .geometry import rect_corners, rect_inside, rects_overlap
from .kinematics import VehicleParams, wrap_angle

GOAL_TYPES = ("parallel", "parallel", "perpendicular", "perpendicular")
GOAL_YAWS = (0.0, np.pi, np.pi / 2, -np.pi / 2)


@dataclass
class Box:
    """Oriented rectangle obstacle: centre, yaw, length (local x), width (local y)."""

    x: float
    y: float
    yaw: float
    length: float
    width: float
    kind: str = "car"  # car | curb | wall

    def corners(self) -> np.ndarray:
        return rect_corners(self.x, self.y, self.yaw, self.length, self.width)


@dataclass
class Goal:
    x: float
    y: float
    yaw: float
    kind: str  # parallel | perpendicular


@dataclass
class Layout:
    family: str
    gap: float
    region: tuple[float, float, float, float]  # xmin, xmax, ymin, ymax of the free slot
    obstacles: list[Box] = field(default_factory=list)
    goals: list[Goal] = field(default_factory=list)
    lane_y: tuple[float, float] = (0.0, 0.0)  # driving lane y-range
    x_limits: tuple[float, float] = (0.0, 0.0)

    def to_dict(self) -> dict:
        return asdict(self)


def _row(start: float, direction: int, limit: float, size: float, rng, spacing: tuple[float, float]):
    """Centres of a row of cars of extent `size` along x, starting at `start`."""
    xs, x = [], start + direction * size / 2.0
    while abs(x) + size / 2.0 < limit:
        xs.append(x)
        x += direction * (size + rng.uniform(*spacing))
    return xs


def generate_layout(
    rng: np.random.Generator,
    p: VehicleParams,
    family: str | None = None,
    gap_factor: float | None = None,
    lane_width_factor: float = 3.0,
    half_extent_factor: float = 9.0,
) -> Layout:
    """Sample a parking scene. Retries until at least one goal is reachable-fit."""
    Lv, Wv = p.body_length, p.body_width
    clearance = 0.05 * Wv  # gap between curb and parked cars
    inflate = 0.03 * Wv  # goal-footprint safety margin
    x_lim = half_extent_factor * Lv

    for _ in range(100):
        fam = family or ("street" if rng.random() < 0.5 else "lot")
        obstacles: list[Box] = []
        if fam == "street":
            gap = (gap_factor or rng.uniform(1.2, 2.2)) * Lv
            depth = clearance + 1.35 * Wv
            yc = clearance + Wv / 2.0
            for d in (+1, -1):
                for x in _row(d * gap / 2.0, d, x_lim, Lv, rng, (0.15 * Lv, 0.5 * Lv)):
                    obstacles.append(Box(x, yc, 0.0, Lv, Wv))
        elif fam == "lot":
            gap = (gap_factor or rng.uniform(1.25, 2.6)) * Wv
            depth = clearance + 1.1 * Lv
            yc = clearance + Lv / 2.0
            for d in (+1, -1):
                for x in _row(d * gap / 2.0, d, x_lim, Wv, rng, (0.1 * Wv, 0.3 * Wv)):
                    obstacles.append(Box(x, yc, np.pi / 2, Lv, Wv))
        else:
            raise ValueError(f"unknown layout family {fam!r}")

        lane_lo, lane_hi = depth, depth + lane_width_factor * Lv
        t = 0.1 * Lv
        obstacles += [
            Box(0.0, -t / 2, 0.0, 2 * x_lim, t, "curb"),
            Box(0.0, lane_hi + t / 2, 0.0, 2 * x_lim, t, "wall"),
            Box(-x_lim - t / 2, lane_hi / 2, 0.0, t, lane_hi + 2 * t, "wall"),
            Box(x_lim + t / 2, lane_hi / 2, 0.0, t, lane_hi + 2 * t, "wall"),
        ]
        region = (-gap / 2.0, gap / 2.0, 0.0, depth)

        goals = []
        for kind, yaw in zip(GOAL_TYPES, GOAL_YAWS):
            half_depth = (Wv if kind == "parallel" else Lv) / 2.0
            g = Goal(0.0, clearance + half_depth + inflate, float(yaw), kind)
            fp = rect_corners(g.x, g.y, g.yaw, Lv + 2 * inflate, Wv + 2 * inflate)
            fits = rect_inside(fp, *region) and not any(
                rects_overlap(fp, o.corners()) for o in obstacles if o.kind == "car"
            )
            if fits:
                goals.append(g)
        if goals:
            return Layout(fam, gap, region, obstacles, goals, (lane_lo, lane_hi), (-x_lim, x_lim))
    raise RuntimeError("could not generate a feasible layout")


def sample_start(
    rng: np.random.Generator, layout: Layout, p: VehicleParams, difficulty: float
) -> tuple[float, float, float]:
    """Start pose in the driving lane. difficulty in [0, 1] widens x / yaw ranges."""
    Lv = p.body_length
    lane_lo, lane_hi = layout.lane_y
    lane_mid = 0.5 * (lane_lo + lane_hi)
    for _ in range(200):
        x = rng.uniform(-1.0, 1.0) * (0.5 + 4.5 * difficulty) * Lv
        y = lane_mid + rng.uniform(-0.5, 0.5) * (lane_hi - lane_lo - 1.2 * Lv) * difficulty
        base = 0.0 if rng.random() < 0.5 else np.pi
        yaw = float((base + rng.uniform(-1.0, 1.0) * np.pi * difficulty + np.pi) % (2 * np.pi) - np.pi)
        fp = rect_corners(x, y, yaw, p.body_length * 1.1, p.body_width * 1.1)
        if not any(rects_overlap(fp, o.corners()) for o in layout.obstacles):
            return float(x), float(y), yaw
    return 0.0, lane_mid, 0.0


def sample_start_near_goal(
    rng: np.random.Generator, layout: Layout, p: VehicleParams, difficulty: float
) -> tuple[float, float, float] | None:
    """Reverse curriculum: a start pose close to one of the valid goals.

    The offset grows with ``difficulty``. It is biased towards the lane (+y), which is
    where the car has to come from. Returns None if no collision-free pose was found.
    """
    Lv = p.body_length
    r = Lv * (0.15 + 2.0 * difficulty)
    yaw_spread = np.deg2rad(10.0 + 50.0 * difficulty)
    for _ in range(50):
        g = layout.goals[rng.integers(len(layout.goals))]
        x = g.x + rng.uniform(-0.5, 0.5) * r
        y = g.y + rng.uniform(-0.1, 1.0) * r
        yaw = float(wrap_angle(g.yaw + rng.uniform(-1.0, 1.0) * yaw_spread))
        fp = rect_corners(x, y, yaw, p.body_length * 1.05, p.body_width * 1.05)
        if any(rects_overlap(fp, o.corners()) for o in layout.obstacles):
            continue
        return float(x), float(y), yaw
    return None
