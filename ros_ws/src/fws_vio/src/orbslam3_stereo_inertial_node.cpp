// ORB-SLAM3 stereo-inertial VIO node for ROS 2 (Humble).
//
// Sub  camera/left/image_raw, camera/right/image_raw  (sensor_msgs/Image, rectified)
//      camera/imu                                     (sensor_msgs/Imu, in camera_imu_frame)
// Pub  vio/odom  (nav_msgs/Odometry) pose of base_link in ORB-SLAM3's world frame
//      vio/state (std_msgs/Int32)   ORB-SLAM3 tracking state (2 = OK)
//
// No TF is broadcast: robot_localization fuses vio/odom in differential mode, so
// the arbitrary VIO world frame and any map re-initialisation do not matter.

#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <cv_bridge/cv_bridge.h>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <std_msgs/msg/int32.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include "System.h"
#include "ImuTypes.h"

using sensor_msgs::msg::Image;
using sensor_msgs::msg::Imu;
using SyncPolicy = message_filters::sync_policies::ApproximateTime<Image, Image>;

static double stamp_sec(const builtin_interfaces::msg::Time & t)
{
  return static_cast<double>(t.sec) + 1e-9 * static_cast<double>(t.nanosec);
}

class OrbSlam3StereoInertialNode : public rclcpp::Node
{
public:
  OrbSlam3StereoInertialNode()
  : Node("orbslam3_vio"), tf_buffer_(get_clock()), tf_listener_(tf_buffer_)
  {
    const auto vocab = declare_parameter<std::string>("vocabulary", "/opt/ORB_SLAM3/Vocabulary/ORBvoc.txt");
    const auto settings = declare_parameter<std::string>("settings", "");
    const bool viewer = declare_parameter<bool>("viewer", false);
    camera_frame_ = declare_parameter<std::string>("camera_frame", "camera_left_optical_frame");
    base_frame_ = declare_parameter<std::string>("base_frame", "base_link");

    RCLCPP_INFO(get_logger(), "loading ORB-SLAM3 (stereo-inertial), settings: %s", settings.c_str());
    slam_ = std::make_unique<ORB_SLAM3::System>(vocab, settings, ORB_SLAM3::System::IMU_STEREO, viewer);

    imu_sub_ = create_subscription<Imu>(
      "camera/imu", rclcpp::SensorDataQoS().keep_last(1000),
      [this](Imu::ConstSharedPtr m) {
        std::lock_guard<std::mutex> lk(imu_mtx_);
        imu_buf_.push_back(m);
      });

    const auto qos = rclcpp::SensorDataQoS().get_rmw_qos_profile();
    left_sub_.subscribe(this, "camera/left/image_raw", qos);
    right_sub_.subscribe(this, "camera/right/image_raw", qos);
    sync_ = std::make_shared<message_filters::Synchronizer<SyncPolicy>>(SyncPolicy(10), left_sub_, right_sub_);
    sync_->registerCallback(&OrbSlam3StereoInertialNode::on_stereo, this);

    odom_pub_ = create_publisher<nav_msgs::msg::Odometry>("vio/odom", 20);
    state_pub_ = create_publisher<std_msgs::msg::Int32>("vio/state", 5);
  }

  ~OrbSlam3StereoInertialNode() override
  {
    if (slam_) {slam_->Shutdown();}
  }

private:
  bool lookup_camera_in_base()
  {
    if (have_T_bc_) {return true;}
    try {
      const auto t = tf_buffer_.lookupTransform(base_frame_, camera_frame_, tf2::TimePointZero);
      const auto & q = t.transform.rotation;
      const auto & p = t.transform.translation;
      T_bc_ = Sophus::SE3f(
        Eigen::Quaternionf(q.w, q.x, q.y, q.z).normalized(),
        Eigen::Vector3f(p.x, p.y, p.z));
      have_T_bc_ = true;
    } catch (const std::exception & e) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "waiting for TF %s->%s: %s",
        base_frame_.c_str(), camera_frame_.c_str(), e.what());
    }
    return have_T_bc_;
  }

  void on_stereo(const Image::ConstSharedPtr & left, const Image::ConstSharedPtr & right)
  {
    if (!lookup_camera_in_base()) {return;}
    const double t_img = stamp_sec(left->header.stamp);

    std::vector<ORB_SLAM3::IMU::Point> imu;
    {
      std::lock_guard<std::mutex> lk(imu_mtx_);
      while (!imu_buf_.empty() && stamp_sec(imu_buf_.front()->header.stamp) <= t_img) {
        const auto & m = imu_buf_.front();
        const double t = stamp_sec(m->header.stamp);
        if (t > last_img_t_) {
          imu.emplace_back(
            m->linear_acceleration.x, m->linear_acceleration.y, m->linear_acceleration.z,
            m->angular_velocity.x, m->angular_velocity.y, m->angular_velocity.z, t);
        }
        imu_buf_.pop_front();
      }
    }
    if (last_img_t_ < 0 || imu.empty()) {  // need IMU between consecutive frames
      last_img_t_ = t_img;
      return;
    }
    last_img_t_ = t_img;

    cv::Mat l = cv_bridge::toCvShare(left, "mono8")->image;
    cv::Mat r = cv_bridge::toCvShare(right, "mono8")->image;
    const Sophus::SE3f Tcw = slam_->TrackStereo(l, r, t_img, imu);

    const int state = slam_->GetTrackingState();
    std_msgs::msg::Int32 s;
    s.data = state;
    state_pub_->publish(s);
    if (state != 2 /* OK */) {return;}

    // T_wb = T_wc * T_cb
    const Sophus::SE3f Twb = Tcw.inverse() * T_bc_.inverse();
    nav_msgs::msg::Odometry o;
    o.header.stamp = left->header.stamp;
    o.header.frame_id = "vio_world";
    o.child_frame_id = base_frame_;
    const auto & p = Twb.translation();
    const auto q = Twb.unit_quaternion();
    o.pose.pose.position.x = p.x();
    o.pose.pose.position.y = p.y();
    o.pose.pose.position.z = p.z();
    o.pose.pose.orientation.w = q.w();
    o.pose.pose.orientation.x = q.x();
    o.pose.pose.orientation.y = q.y();
    o.pose.pose.orientation.z = q.z();
    const double var_p = 0.01 * 0.01, var_r = 0.01 * 0.01;
    for (int i = 0; i < 3; ++i) {
      o.pose.covariance[i * 7] = var_p;
      o.pose.covariance[(i + 3) * 7] = var_r;
    }
    odom_pub_->publish(o);
  }

  std::unique_ptr<ORB_SLAM3::System> slam_;
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  std::string camera_frame_, base_frame_;
  Sophus::SE3f T_bc_;
  bool have_T_bc_{false};

  rclcpp::Subscription<Imu>::SharedPtr imu_sub_;
  std::mutex imu_mtx_;
  std::deque<Imu::ConstSharedPtr> imu_buf_;
  double last_img_t_{-1.0};

  message_filters::Subscriber<Image> left_sub_, right_sub_;
  std::shared_ptr<message_filters::Synchronizer<SyncPolicy>> sync_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  rclcpp::Publisher<std_msgs::msg::Int32>::SharedPtr state_pub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<OrbSlam3StereoInertialNode>());
  rclcpp::shutdown();
  return 0;
}
