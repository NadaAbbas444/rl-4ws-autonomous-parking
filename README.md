# RL Autonomous Parking for a Four-Wheel-Steering Robot

Reinforcement-learning parking for a **four-wheel-steering (4WS / double-Ackermann)**
robot. The policy controls the front and rear axles independently, so it can use
counter-phase steering (tight turns), in-phase "crab" motion (sliding sideways into a
parallel gap) or plain front steering. It also **chooses between parallel and
perpendicular parking** based on the slot geometry.

<p align="center">
  <img src="results/showcase/tight_parallel.gif" width="49%" alt="Tight parallel gap: 4WS parks (top), front-only times out (bottom)">
  <img src="results/showcase/narrow_bay.gif" width="49%" alt="Narrow bay: 4WS parks (top), front-only collides (bottom)">
</p>
<p align="center"><sub>Same scene, same start. Top: 4WS policy. Bottom: front-steering-only policy.
Blue trail = forward, orange = reverse, red = lidar beams, green outline = target pose.</sub></p>

**Results page:** https://nadaabbas444.github.io/rl-4ws-autonomous-parking/ (results, clips, and a
[Math section](https://nadaabbas444.github.io/rl-4ws-autonomous-parking/#math) covering the 4WS kinematics,
double Ackermann, wheel odometry, reward, curriculum and SAC, with an interactive steering-geometry diagram)

The policy is trained in a fast 2D environment and deployed in **NVIDIA Isaac Sim**.
There, localisation comes from real **visual-inertial odometry** (ORB-SLAM3
stereo-inertial on a simulated RealSense D455) fused with wheel odometry. Everything
runs in Docker.

```
 ┌──────────── train (CPU) ─────────────┐        ┌──────────────── isaac (GPU) ────────────────┐
 │ fws_rl: numpy 4WS env, SAC / PPO     │        │ parking_scene.py                            │
 │  · multi-goal parallel/perpendicular │        │  · same layout generator as training        │
 │  · VIO-like noise & drift injection  │        │  · 4WS robot (URDF), textured asphalt       │
 │  → policy.onnx + config.json         │        │  · stereo cam 640x480@30, IMU@200, 2D lidar │
 └──────────────────┬───────────────────┘        └──────────────────────┬──────────────────────┘
                    │ runs/                                             │ ROS 2 (DDS, host net)
 ┌──────────────────▼───────────────────────────────────────────────────▼──────────────────────┐
 │ ros (Humble)                                                                                │
 │  fws_vio ─ ORB-SLAM3 stereo-inertial ─► /vio/odom ─┐                                        │
 │  fws_control ─ wheel odometry ───────► /wheel/odom ┼► robot_localization EKF ─► /odometry/  │
 │  /camera/imu ──────────────────────────────────────┘                             filtered   │
 │  fws_policy (ONNX) ◄─ /scan, /odometry/filtered, goals ─► /cmd_4ws ─► fws_control ─►        │
 │                                         /joint_command_steer (pos), /joint_command_wheel    │
 └─────────────────────────────────────────────────────────────────────────────────────────────┘
```

## Where it started

This revisits my BSc graduation project: a real dual-steering prototype (Jetson Xavier AGX,
RealSense D435i, Delta2A lidar, two steering servos) trained to park with PPO in Gazebo and
ROS 1 ([original code](https://github.com/NadaAbbas444/Dual-Steering-Self-Driving-Vehicle-Using-Reinforcement-Learning)).
The [results page](https://nadaabbas444.github.io/rl-4ws-autonomous-parking/#prototype) has
the CAD and the Gazebo training video.

<p align="center"><img src="docs/media/prototype-vehicle.webp" width="80%" alt="CAD of the four-wheel-steering prototype and its sensors"></p>

## What changed from the original thesis implementation

| | Thesis (ROS 1, openai_ros, PPO) | This repo |
|---|---|---|
| Rear axle | hard-wired `rear = -front` | independent action, all modes can emerge |
| Wheel geometry | same angle & speed on all wheels (tyre scrub) | per-wheel double Ackermann |
| Actions | 35 discrete, forward only | continuous `[v, δf, δr]`, forward **and reverse** |
| Task | reach one fixed point (±0.5 m, any heading) | park: position + heading + stopped |
| Slot types | none | parallel **and** perpendicular; policy picks when both fit |
| Observation | 3 lidar sectors + x, y, raw quaternion z | 36-beam lidar + actuator state + body-frame goals |
| Localisation | ground-truth odometry | ORB-SLAM3 VIO + wheel odom EKF |
| Training speed | real-time Gazebo | ~2.5k steps/s per process |

## Results

Two SAC policies, trained identically for 2M steps, evaluated on the same 400 unseen
scenes (deterministic actions, full difficulty). The only difference: one steers both
axles, the other only the front axle.

| | 4WS (front + rear) | Front steering only |
|---|---|---|
| **All 400 scenes** | **72 %** parked | 5 % |
| Parallel street (216) | 61 % | 0 % |
| Perpendicular lot (184) | 84 % | 11 % |
| Collisions | 4 % | 15 % |
| Time to park (lot / street) | 3.6 s / 7.9 s | 7.4 s / – |

* **Gap size:** 4WS parks reliably once a parallel gap is at least 1.4x the car length,
  or a bay is at least 1.5x the car width. Tighter than that, it mostly fails too.
* **Steering modes:** in parallel parking the policy spends 64 % of its driving time in
  in-phase (crab) mode and 21 % in counter-phase. Neither mode exists for a normal car.
* **Manoeuvre choice:** in the 160 lot scenes where both slot types fit, 4WS parked in
  155 and chose perpendicular every time (0.2 gear changes vs 5.7 for parallel). On
  streets, where only parallel fits, it parks parallel.

<p align="center"><img src="results/progress/curves.png" width="90%" alt="Eval success and curriculum level over training"></p>

**Limits:** one training seed per policy. Both runs were interrupted once and resumed;
the replay buffer is not checkpointed, so each dipped after resuming, and the numbers
above use each run's best pre-interruption checkpoint. Results are from the 2D
kinematic simulator with ground-truth pose; the Isaac Sim + VIO stack has not run yet.

### Training notes

A first version with a time-based curriculum never parked once in 1.6M steps: the
4 cm / 8 deg success region is too small to find by chance from the driving lane. What
fixed it (`rl/fws_rl/parking_env.py`, `train.py`):

* **Reverse curriculum:** episodes start next to the slot and move out into the lane
  as the policy improves.
* **Tolerance curriculum:** success starts at 15 cm / 20 deg and tightens to 4 cm / 8 deg.
* **Success-gated:** difficulty rises when training success is above 60 %, drops below 15 %.
* **Braking term:** speed is penalised close to the goal, so the policy learns to stop in the pose.

## Repository layout

```
rl/fws_rl/            kinematics, layouts, env, train / evaluate / export_onnx  (+ tests/)
                      render.py (top-down renderer), showcase.py, progress.py
results/              showcase clips, learning curves, summary.json
docs/                 results page (GitHub Pages)
isaac/                parking_scene.py (Isaac Sim scene + ROS 2 OmniGraph)
ros_ws/src/
  fws_description     URDF/xacro + robot_params.yaml (single source of geometry)
  fws_msgs            FourWSCommand.msg
  fws_control         4WS controller, wheel odometry
  fws_vio             ORB-SLAM3 stereo-inertial ROS 2 node (C++)
  fws_localization    ORB-SLAM3 settings, EKF config, launch
  fws_policy          ONNX policy runner
  fws_bringup         sim_stack.launch.py, RViz config
docker/               compose.yaml, ros/ and train/ Dockerfiles, Fast DDS profile
```

## Host prerequisites

Ubuntu with an NVIDIA RTX GPU (8 GB VRAM minimum for Isaac Sim), the NVIDIA driver,
Docker, the compose plugin and the NVIDIA Container Toolkit registered with Docker.
Isaac Sim plus its caches need about **80 GB of free disk**.

```bash
sudo apt install docker-compose-v2
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
make check
```

## Quick start

```bash
# 1. train the policy (no GPU or simulator needed)
make build-train
make test
make train RUN=sac_4ws_s0               # SAC, 2M steps, curriculum
make train-front                        # ablation: front steering only
make eval RUN=sac_4ws_s0                # success rates, mode usage, demo.gif
make export RUN=sac_4ws_s0              # -> rl/runs/sac_4ws_s0/policy.onnx

# 2. robot stack
make build-ros                          # ROS 2 + ORB-SLAM3 (compiles from source)
make urdf                               # colcon build + xacro -> isaac/assets/fws_robot.urdf

# 3. simulate (two terminals)
make sim SCENE_ARGS="--seed 3 --family lot"
make park RUN=sac_4ws_s0                # VIO + EKF + controller + policy + RViz
```

To drive manually instead of using the policy, run `make stack`, then publish commands:

```bash
docker compose -f docker/compose.yaml run --rm ros bash -lc "source install/setup.bash && ros2 topic pub -r 10 /cmd_4ws fws_msgs/msg/FourWSCommand '{speed: 0.2, front_steer: 0.3, rear_steer: -0.3}'"
```

## Experiments worth running

* **More seeds:** repeat both runs with 3-5 seeds to put error bars on the comparison.
* **Tighter gaps:** push 4WS below 1.4x car length (longer training, larger gap curriculum).
* **VIO robustness:** evaluate a `train-vio` policy with ORB-SLAM3 in the loop vs
  ground truth.

## Status

| Component | State |
|---|---|
| `fws_rl` env, training, evaluation, ONNX export | tested (27 unit tests); trained and evaluated, see Results |
| URDF/xacro | validated with `check_urdf` |
| Isaac Sim scene, ROS 2 nodes, ORB-SLAM3 image | written against Isaac Sim 5.0 / Humble APIs, **not yet run** |

Tuning still expected on first run: joint drive gains in `isaac/parking_scene.py`,
and IMU noise plus `IMU.T_b_c1` in `orbslam3_d455_sim.yaml` (if you change the camera mount).

## License

`fws_vio` links ORB-SLAM3 (GPL-3.0), so that package is GPL-3.0. The rest of the code
is Apache-2.0 unless stated otherwise.
