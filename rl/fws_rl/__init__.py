"""RL autonomous parking for a four-wheel-steering robot."""
from .kinematics import VehicleParams, VehicleState, wheel_commands  # noqa: F401
from .observation import ObsConfig, build_observation  # noqa: F401

__version__ = "0.1.0"

try:  # gymnasium is optional so Isaac Sim / ROS can import the pure-numpy modules
    from gymnasium.envs.registration import register

    register(id="FourWSParking-v0", entry_point="fws_rl.parking_env:FourWSParkingEnv")
except ImportError:  # pragma: no cover
    pass
