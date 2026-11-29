"""4WS controller + wheel odometry.

Sub  /cmd_4ws              fws_msgs/FourWSCommand (virtual-axle speed + front/rear steer)
     /joint_states         sensor_msgs/JointState (from Isaac Sim / hardware)
Pub  /joint_command_steer  sensor_msgs/JointState  position targets of the 4 steer joints
     /joint_command_wheel  sensor_msgs/JointState  velocity targets [rad/s] of the 4 wheels
     /wheel/odom           nav_msgs/Odometry      least-squares body twist from all wheels

Applies the same actuator limits (accel, steering rate) as the RL environment,
using fws_rl.kinematics, so training and deployment share one vehicle model.
"""
from __future__ import annotations

import math

import numpy as np
import rclpy
from fws_msgs.msg import FourWSCommand
from fws_rl.kinematics import (
    WHEEL_NAMES,
    VehicleParams,
    VehicleState,
    body_twist_from_wheels,
    step,
    wheel_commands,
)
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState

STEER_JOINTS = [f"{w}_steer_joint" for w in WHEEL_NAMES]
WHEEL_JOINTS = [f"{w}_wheel_joint" for w in WHEEL_NAMES]


class FourWSController(Node):
    def __init__(self):
        super().__init__("fws_controller")
        self.declare_parameter("robot_params", "")
        self.declare_parameter("rate", 50.0)
        self.declare_parameter("cmd_timeout", 0.5)
        path = self.get_parameter("robot_params").value
        self.p = VehicleParams.from_yaml(path) if path else VehicleParams()
        self.dt = 1.0 / self.get_parameter("rate").value
        self.timeout = self.get_parameter("cmd_timeout").value

        self.state = VehicleState()
        self.cmd = (0.0, 0.0, 0.0)
        self.last_cmd_time = None
        self.odom = np.zeros(3)  # x, y, yaw
        self.last_js_time = None

        self.create_subscription(FourWSCommand, "cmd_4ws", self.on_cmd, 10)
        self.create_subscription(JointState, "joint_states", self.on_joint_states, 50)
        self.pub_steer = self.create_publisher(JointState, "joint_command_steer", 10)
        self.pub_wheel = self.create_publisher(JointState, "joint_command_wheel", 10)
        self.pub_odom = self.create_publisher(Odometry, "wheel/odom", 20)
        self.create_timer(self.dt, self.tick)
        self.get_logger().info(f"4WS controller up: L={self.p.wheelbase} T={self.p.track}")

    def on_cmd(self, msg: FourWSCommand):
        self.cmd = (msg.speed, msg.front_steer, msg.rear_steer)
        self.last_cmd_time = self.get_clock().now()

    def tick(self):
        now = self.get_clock().now()
        stale = self.last_cmd_time is None or (now - self.last_cmd_time).nanoseconds * 1e-9 > self.timeout
        v_cmd, df_cmd, dr_cmd = (0.0, self.state.df, self.state.dr) if stale else self.cmd
        self.state = step(self.state, v_cmd, df_cmd, dr_cmd, self.dt, self.p)
        angles, speeds = wheel_commands(self.state.v, self.state.df, self.state.dr, self.p)

        stamp = now.to_msg()
        steer = JointState(name=STEER_JOINTS, position=[float(a) for a in angles])
        wheel = JointState(name=WHEEL_JOINTS, velocity=[float(s / self.p.wheel_radius) for s in speeds])
        steer.header.stamp = wheel.header.stamp = stamp
        self.pub_steer.publish(steer)
        self.pub_wheel.publish(wheel)

    def on_joint_states(self, msg: JointState):
        idx = {n: i for i, n in enumerate(msg.name)}
        if not all(j in idx for j in STEER_JOINTS + WHEEL_JOINTS) or not msg.velocity:
            return
        angles = np.array([msg.position[idx[j]] for j in STEER_JOINTS])
        speeds = np.array([msg.velocity[idx[j]] for j in WHEEL_JOINTS]) * self.p.wheel_radius
        vx, vy, wz = body_twist_from_wheels(angles, speeds, self.p)

        t = Time.from_msg(msg.header.stamp)
        if self.last_js_time is not None:
            dt = (t - self.last_js_time).nanoseconds * 1e-9
            if 0.0 < dt < 0.5:
                yaw = self.odom[2] + 0.5 * wz * dt
                self.odom += [(vx * math.cos(yaw) - vy * math.sin(yaw)) * dt,
                              (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt, wz * dt]
        self.last_js_time = t

        o = Odometry()
        o.header.stamp = msg.header.stamp
        o.header.frame_id = "odom"
        o.child_frame_id = "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y = float(self.odom[0]), float(self.odom[1])
        o.pose.pose.orientation.z = math.sin(self.odom[2] / 2)
        o.pose.pose.orientation.w = math.cos(self.odom[2] / 2)
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.angular.z = vx, vy, wz
        cov = np.diag([0.02, 0.02, 1e6, 1e6, 1e6, 0.05]) ** 2
        o.twist.covariance = cov.ravel().tolist()
        o.pose.covariance = (np.eye(6) * 1e3).ravel().tolist()
        self.pub_odom.publish(o)


def main():
    rclpy.init()
    rclpy.spin(FourWSController())


if __name__ == "__main__":
    main()
