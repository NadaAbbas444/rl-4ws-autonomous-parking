"""Save / load the exact vehicle, env and observation config a policy was trained with."""
from __future__ import annotations

import json
from pathlib import Path

from .kinematics import VehicleParams
from .observation import ObsConfig
from .parking_env import EnvConfig

DEFAULT_ROBOT_PARAMS = (
    Path(__file__).resolve().parents[2] / "ros_ws/src/fws_description/config/robot_params.yaml"
)


def default_vehicle() -> VehicleParams:
    if DEFAULT_ROBOT_PARAMS.exists():
        return VehicleParams.from_yaml(DEFAULT_ROBOT_PARAMS)
    return VehicleParams()


def save_run_config(path: Path, p: VehicleParams, cfg: EnvConfig, ocfg: ObsConfig, extra: dict | None = None):
    data = {"vehicle": p.to_dict(), "env": cfg.to_dict(), "obs": ocfg.to_dict(), **(extra or {})}
    Path(path).write_text(json.dumps(data, indent=2))


def load_run_config(path: Path) -> tuple[VehicleParams, EnvConfig, ObsConfig, dict]:
    data = json.loads(Path(path).read_text())
    return (
        VehicleParams(**data["vehicle"]),
        EnvConfig(**data["env"]),
        ObsConfig(**data["obs"]),
        data,
    )
