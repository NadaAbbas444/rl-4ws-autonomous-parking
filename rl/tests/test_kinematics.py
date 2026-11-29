import numpy as np
import pytest

from fws_rl.kinematics import (
    VehicleParams,
    VehicleState,
    body_twist_from_wheels,
    classify_steering_mode,
    slip_and_yaw_rate,
    step,
    turning_radius,
    wheel_commands,
)

P = VehicleParams()


def test_front_only_matches_bicycle():
    d = 0.3
    beta, w = slip_and_yaw_rate(1.0, d, 0.0, P)
    assert beta == pytest.approx(np.arctan(P.lr * np.tan(d) / P.wheelbase))
    assert w == pytest.approx(np.cos(beta) * np.tan(d) / P.wheelbase)


def test_counter_phase_halves_turning_radius():
    d = 0.4
    r_front = turning_radius(d, 0.0, P)
    r_counter = turning_radius(d, -d, P)
    assert r_counter == pytest.approx(P.wheelbase / (2 * np.tan(d)))
    assert r_counter < 0.6 * r_front


def test_crab_keeps_heading_and_moves_diagonally():
    d = 0.35
    s = VehicleState(df=d, dr=d)
    for _ in range(50):
        s = step(s, 0.3, d, d, 0.05, P)
    assert s.yaw == pytest.approx(0.0, abs=1e-9)
    assert np.arctan2(s.y, s.x) == pytest.approx(d, abs=1e-3)


def test_rate_limits():
    s = step(VehicleState(), 10.0, 1.0, -1.0, 0.1, P)
    assert s.v == pytest.approx(P.max_accel * 0.1)
    assert s.df == pytest.approx(P.max_steer_rate * 0.1)
    assert s.dr == pytest.approx(-P.max_steer_rate * 0.1)


@pytest.mark.parametrize("v", [0.3, -0.3])
@pytest.mark.parametrize("df,dr", [(0.3, -0.3), (0.2, 0.2), (0.4, 0.0), (-0.25, 0.1)])
def test_wheel_ik_roundtrip(v, df, dr):
    angles, speeds = wheel_commands(v, df, dr, P)
    assert np.all(np.abs(angles) <= np.pi / 2 + 1e-9)
    beta, w = slip_and_yaw_rate(v, df, dr, P)
    vx, vy, wz = body_twist_from_wheels(angles, speeds, P)
    assert vx == pytest.approx(v * np.cos(beta), abs=1e-9)
    assert vy == pytest.approx(v * np.sin(beta), abs=1e-9)
    assert wz == pytest.approx(w, abs=1e-9)


def test_counter_phase_wheels_are_ackermann_symmetric():
    angles, speeds = wheel_commands(0.3, 0.3, -0.3, P)
    fl, fr, rl, rr = angles
    assert fl == pytest.approx(-rl) and fr == pytest.approx(-rr)
    assert fl > fr > 0  # left turn: inner (left) wheel steers more
    assert speeds[0] < speeds[1]  # inner wheel slower


def test_stopped_wheels_still_pre_steer():
    angles, speeds = wheel_commands(0.0, 0.3, -0.3, P)
    assert np.all(speeds == 0) and abs(angles[0]) > 0.2


def test_modes():
    assert classify_steering_mode(0.3, -0.3) == "counter_phase"
    assert classify_steering_mode(0.3, 0.3) == "in_phase"
    assert classify_steering_mode(0.3, 0.0) == "front_only"
    assert classify_steering_mode(0.0, 0.0) == "straight"


def test_yaml_matches_defaults():
    from fws_rl.config_io import DEFAULT_ROBOT_PARAMS

    if not DEFAULT_ROBOT_PARAMS.exists():
        pytest.skip("robot_params.yaml not mounted")
    assert VehicleParams.from_yaml(DEFAULT_ROBOT_PARAMS) == VehicleParams()
