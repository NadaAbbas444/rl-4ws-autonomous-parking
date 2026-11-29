# Everything runs in Docker; see README.md.
COMPOSE := docker compose -f docker/compose.yaml
ROS     := $(COMPOSE) run --rm ros bash -lc
TRAIN   := $(COMPOSE) run --rm train
RUN     ?= sac_4ws_s0
SEED    ?= 0
export UID := $(shell id -u)
export GID := $(shell id -g)

.PHONY: help check build build-train build-ros test train train-front train-vio eval export showcase \
        ros-build urdf sim stack park shell tensorboard clean

help:            ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-13s %s\n", $$1, $$2}'

check:           ## verify host prerequisites (compose, GPU in Docker, disk)
	@scripts/check_host.sh

build: build-train build-ros  ## build all images

build-train:     ## build the training image
	$(COMPOSE) build train

build-ros:       ## build the ROS 2 + ORB-SLAM3 image (slow)
	$(COMPOSE) build ros

test:            ## run the RL unit tests
	$(TRAIN) python -m pytest -q

train:           ## train SAC with 4WS (RUN=name)
	$(TRAIN) python -m fws_rl.train --name $(RUN) --seed $(SEED)

train-front:     ## ablation: front steering only
	$(TRAIN) python -m fws_rl.train --front-only --name sac_front_s$(SEED) --seed $(SEED)

train-vio:       ## train with VIO-like pose noise / drift
	$(TRAIN) python -m fws_rl.train --vio-noise --name sac_4ws_vio_s$(SEED) --seed $(SEED)

eval:            ## evaluate runs/$(RUN) and write a gif
	$(TRAIN) python -m fws_rl.evaluate runs/$(RUN) --gif runs/$(RUN)/demo.gif

export:          ## export runs/$(RUN) to ONNX for the robot
	$(TRAIN) python -m fws_rl.export_onnx runs/$(RUN)

showcase:        ## side-by-side clips + learning curves of 4WS vs front-only -> results/
	$(TRAIN) python -m fws_rl.showcase --runs runs/sac_4ws_s0 runs/sac_front_s0 --out ../results/showcase
	$(TRAIN) python -m fws_rl.progress --runs runs/sac_4ws_s0 runs/sac_front_s0 --out ../results/progress --no-gif

tensorboard:     ## tensorboard on :6006
	$(COMPOSE) run --rm -p 6006:6006 train tensorboard --logdir runs --bind_all

ros-build:       ## colcon build the ROS 2 workspace
	$(ROS) "source /opt/ros/humble/setup.bash && colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release"

urdf: ros-build  ## generate isaac/assets/fws_robot.urdf from xacro
	$(ROS) "source install/setup.bash && xacro src/fws_description/urdf/fws_robot.urdf.xacro > /workspace/isaac/assets/fws_robot.urdf"

sim:             ## start Isaac Sim (SCENE_ARGS="--seed 3 --family lot")
	@test -f isaac/assets/fws_robot.urdf || { echo "run 'make urdf' first"; exit 1; }
	mkdir -p runtime && chmod a+rwx runtime   # the Isaac container runs as a different uid
	xhost +local: >/dev/null 2>&1 || true
	$(COMPOSE) up isaac

stack:           ## robot stack: controller + ORB-SLAM3 + EKF + RViz (manual driving)
	xhost +local: >/dev/null 2>&1 || true
	$(ROS) "source install/setup.bash && ros2 launch fws_bringup sim_stack.launch.py rviz:=true"

park:            ## robot stack + trained policy runs/$(RUN)
	xhost +local: >/dev/null 2>&1 || true
	$(ROS) "source install/setup.bash && ros2 launch fws_bringup sim_stack.launch.py rviz:=true policy:=true run_dir:=/workspace/rl/runs/$(RUN)"

shell:           ## interactive shell in the ROS container
	$(COMPOSE) run --rm ros bash

clean:           ## remove ROS build artefacts
	rm -rf ros_ws/build ros_ws/install ros_ws/log
