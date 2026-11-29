"""Run the trained parking policy (ONNX) on the robot.

Sub  /scan                  sensor_msgs/LaserScan    -> lidar part of the observation
     /odometry/filtered     nav_msgs/Odometry        EKF (VIO + wheel odom) pose in `odom`
     /joint_states          sensor_msgs/JointState   measured steering angles
Pub  /cmd_4ws               fws_msgs/FourWSCommand
     /parking/goals         geometry_msgs/PoseArray  candidate goal poses (for RViz)
     /parking/status        std_msgs/String          driving | parked | collision_risk

Goals come from the layout file written by the Isaac Sim scene (world frame). The
EKF `odom` frame starts at the robot's spawn pose, so goals are transformed into
`odom` using the spawn pose stored in the same file.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import rclpy
from fws_msgs.msg import FourWSCommand
from fws_rl.config_io import load_run_config
from fws_rl.kinematics import WHEEL_NAMES, wrap_angle
from fws_rl.observation import build_observation, resample_scan
from geometry_msgs.msg import Pose, PoseArray
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import JointState, LaserScan
from std_msgs.msg import String


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class PolicyNode(Node):
    def __init__(self):
        super().__init__("fws_policy")
        self.declare_parameter("run_dir", "")
        self.declare_parameter("layout_file", "")
        run_dir = Path(self.get_parameter("run_dir").value)
        self.p, self.cfg, self.ocfg, _ = load_run_config(run_dir / "config.json")
        self.sess = ort.InferenceSession(str(run_dir / "policy.onnx"), providers=["CPUExecutionProvider"])

        layout = json.loads(Path(self.get_parameter("layout_file").value).read_text())
        sx, sy, syaw = layout["start"]
        c, s = math.cos(syaw), math.sin(syaw)
        goals = []
        for g in layout["goals"]:  # world -> odom (odom origin = spawn pose)
            dx, dy = g["x"] - sx, g["y"] - sy
            goals.append([c * dx + s * dy, -s * dx + c * dy, float(wrap_angle(g["yaw"] - syaw))])
        self.goals = np.array(goals)
        self.get_logger().info(f"{layout['family']} layout, goals: {[g['kind'] for g in layout['goals']]}")

        self.scan = None
        self.pose = None
        self.v = 0.0
        self.steer = (0.0, 0.0)
        self.parked = False

        self.create_subscription(LaserScan, "scan", self.on_scan, 10)
        self.create_subscription(Odometry, "odometry/filtered", self.on_odom, 20)
        self.create_subscription(JointState, "joint_states", self.on_js, 20)
        self.pub_cmd = self.create_publisher(FourWSCommand, "cmd_4ws", 10)
        self.pub_goals = self.create_publisher(PoseArray, "parking/goals", 1)
        self.pub_status = self.create_publisher(String, "parking/status", 1)
        self.create_timer(self.cfg.dt, self.tick)

    def on_scan(self, m: LaserScan):
        self.scan = resample_scan(np.array(m.ranges), m.angle_min, m.angle_increment, m.range_max, self.ocfg)

    def on_odom(self, m: Odometry):
        q = m.pose.pose.orientation
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y, yaw_of(q))
        self.v = m.twist.twist.linear.x

    def on_js(self, m: JointState):
        idx = {n: i for i, n in enumerate(m.name)}
        names = [f"{w}_steer_joint" for w in WHEEL_NAMES]
        if all(n in idx for n in names):
            a = [m.position[idx[n]] for n in names]
            # virtual axle angle = angle whose tangent is the mean of the two wheels' tangents
            self.steer = (math.atan(0.5 * (math.tan(a[0]) + math.tan(a[1]))),
                          math.atan(0.5 * (math.tan(a[2]) + math.tan(a[3]))))

    def tick(self):
        self.publish_goals()
        if self.scan is None or self.pose is None:
            return
        if self.parked:
            self.pub_cmd.publish(FourWSCommand())
            return
        obs = build_observation(self.v, *self.steer, self.scan, self.pose, self.goals, self.p, self.ocfg)
        a = self.sess.run(["action"], {"obs": obs[None]})[0][0]
        cmd = FourWSCommand()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.speed = float(a[0] * self.p.max_speed)
        cmd.front_steer = float(a[1] * self.p.max_steer)
        cmd.rear_steer = 0.0 if self.cfg.front_only else float(a[2] * self.p.max_steer)
        self.pub_cmd.publish(cmd)

        x, y, yaw = self.pose
        pos = np.hypot(self.goals[:, 0] - x, self.goals[:, 1] - y)
        dyaw = np.abs(wrap_angle(self.goals[:, 2] - yaw))
        ok = (pos < self.cfg.pos_tol) & (dyaw < self.cfg.yaw_tol)
        status = "driving"
        if ok.any() and abs(self.v) < self.cfg.speed_tol:
            self.parked, status = True, "parked"
            self.get_logger().info(f"parked: pos err {pos[ok].min():.3f} m")
        elif self.scan.min() < 0.5 * self.p.body_width:
            status = "collision_risk"
        self.pub_status.publish(String(data=status))

    def publish_goals(self):
        pa = PoseArray()
        pa.header.frame_id = "odom"
        pa.header.stamp = self.get_clock().now().to_msg()
        for gx, gy, gyaw in self.goals:
            ps = Pose()
            ps.position.x, ps.position.y = float(gx), float(gy)
            ps.orientation.z, ps.orientation.w = math.sin(gyaw / 2), math.cos(gyaw / 2)
            pa.poses.append(ps)
        self.pub_goals.publish(pa)


def main():
    rclpy.init()
    rclpy.spin(PolicyNode())


if __name__ == "__main__":
    main()
