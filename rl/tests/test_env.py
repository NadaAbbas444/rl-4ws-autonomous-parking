import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from fws_rl.geometry import raycast, rect_corners, rect_edges, rects_overlap
from fws_rl.layouts import generate_layout
from fws_rl.kinematics import VehicleParams
from fws_rl.observation import ObsConfig, resample_scan
from fws_rl.parking_env import EnvConfig, FourWSParkingEnv

P = VehicleParams()


def test_gymnasium_api():
    check_env(FourWSParkingEnv(), skip_render_check=True)


def test_sat_and_raycast():
    a = rect_corners(0, 0, 0, 1, 1)
    assert rects_overlap(a, rect_corners(0.9, 0, 0.3, 1, 1))
    assert not rects_overlap(a, rect_corners(1.8, 0, np.pi / 4, 1, 0.2))
    d = raycast(np.zeros(2), np.array([0.0, np.pi]), rect_edges(rect_corners(2, 0, 0, 1, 1)), 10.0)
    assert d[0] == pytest.approx(1.5) and d[1] == pytest.approx(10.0)


def test_street_offers_only_parallel_and_wide_lot_offers_both():
    rng = np.random.default_rng(0)
    street = generate_layout(rng, P, family="street", gap_factor=1.6)
    assert {g.kind for g in street.goals} == {"parallel"}
    narrow = generate_layout(rng, P, family="lot", gap_factor=1.3)
    assert {g.kind for g in narrow.goals} == {"perpendicular"}
    wide = generate_layout(rng, P, family="lot", gap_factor=2.5)
    assert {g.kind for g in wide.goals} == {"parallel", "perpendicular"}


def test_start_is_collision_free_and_goals_are_free():
    env = FourWSParkingEnv()
    for seed in range(100):
        env.reset(seed=seed)
        assert not env._collides()
        for g in env.layout.goals:
            env.state.x, env.state.y, env.state.yaw = g.x, g.y, g.yaw
            assert not env._collides(), (seed, g)


def test_success_when_placed_on_goal():
    env = FourWSParkingEnv()
    env.reset(seed=1)
    g = env.layout.goals[0]
    env.state.x, env.state.y, env.state.yaw = g.x, g.y, g.yaw
    env._dist, _ = env._goal_distance()
    _, r, term, _, info = env.step(np.zeros(3))
    assert term and info["is_success"] and r > 5


def test_collision_terminates():
    env = FourWSParkingEnv()
    env.reset(seed=2, options={"start": (0.0, 0.5, -np.pi / 2), "family": "street", "gap_factor": 1.2})
    for _ in range(200):
        _, r, term, trunc, info = env.step(np.array([1.0, 0.0, 0.0]))  # drive at the cars
        if term:
            break
    assert info["collision"] and r < -5 or info["is_success"]


def test_front_only_locks_rear_axle():
    env = FourWSParkingEnv(config=EnvConfig(front_only=True))
    env.reset(seed=0)
    for _ in range(20):
        env.step(np.array([0.5, 1.0, 1.0]))
    assert env.state.dr == 0.0 and env.state.df > 0


def test_resample_scan_matches_env_convention():
    cfg = ObsConfig()
    ranges = np.full(360, 2.0)
    ranges[0] = 0.5  # straight ahead
    ranges[90] = np.inf
    out = resample_scan(ranges, 0.0, np.deg2rad(1.0), 4.0, cfg)
    assert out[0] == pytest.approx(0.5) and out.shape == (cfg.n_beams,)
    assert out.max() <= cfg.lidar_range


def test_speed():
    import time

    env = FourWSParkingEnv()
    env.reset(seed=0)
    t = time.perf_counter()
    n = 2000
    for _ in range(n):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            env.reset()
    rate = n / (time.perf_counter() - t)
    print(f"{rate:.0f} steps/s")
    assert rate > 500


def test_curriculum_tolerances_and_near_starts():
    env = FourWSParkingEnv(config=EnvConfig(difficulty=0.0))
    pos0, yaw0 = env.tolerances()
    env.set_difficulty(1.0)
    pos1, yaw1 = env.tolerances()
    assert pos0 > pos1 and yaw0 > yaw1
    assert np.isclose(pos1, env.cfg.pos_tol) and np.isclose(yaw1, env.cfg.yaw_tol)
    env.set_difficulty(0.0)
    near = 0
    for seed in range(30):
        env.reset(seed=seed)
        near += env._dist < 0.2
        assert not env._collides()
    assert near >= 25  # at difficulty 0 nearly all starts are next to a goal


def test_easy_level_is_reachable_by_braking():
    """At difficulty 0, braking from a near-goal start often already counts as parked."""
    env = FourWSParkingEnv(config=EnvConfig(difficulty=0.0))
    wins = 0
    for seed in range(40):
        env.reset(seed=seed)
        for _ in range(5):
            _, _, term, trunc, info = env.step([0.0, 0.0, 0.0])
            if term or trunc:
                break
        wins += info["is_success"]
    assert wins > 0
