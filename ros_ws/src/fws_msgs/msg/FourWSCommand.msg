# Command for a four-wheel-steering vehicle in virtual-axle (bicycle) form.
# The controller turns this into per-wheel double-Ackermann angles and speeds.
std_msgs/Header header
float64 speed        # [m/s] signed speed of base_link (negative = reverse)
float64 front_steer  # [rad] virtual front-axle steering angle
float64 rear_steer   # [rad] virtual rear-axle steering angle (= -front: counter-phase, = front: crab)
