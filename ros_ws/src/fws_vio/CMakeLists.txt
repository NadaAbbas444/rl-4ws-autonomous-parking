cmake_minimum_required(VERSION 3.8)
project(fws_vio)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(message_filters REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(OpenCV 4 REQUIRED)
find_package(Eigen3 3.3 REQUIRED)
find_package(Pangolin REQUIRED)

set(ORB_SLAM3_ROOT "$ENV{ORB_SLAM3_ROOT}" CACHE PATH "ORB-SLAM3 source/build tree")
if(NOT ORB_SLAM3_ROOT)
  set(ORB_SLAM3_ROOT /opt/ORB_SLAM3)
endif()

add_executable(orbslam3_stereo_inertial_node src/orbslam3_stereo_inertial_node.cpp)
target_include_directories(orbslam3_stereo_inertial_node PRIVATE
  ${ORB_SLAM3_ROOT}
  ${ORB_SLAM3_ROOT}/include
  ${ORB_SLAM3_ROOT}/include/CameraModels
  ${ORB_SLAM3_ROOT}/Thirdparty
  ${ORB_SLAM3_ROOT}/Thirdparty/Sophus
  ${EIGEN3_INCLUDE_DIR}
  ${Pangolin_INCLUDE_DIRS})
target_link_libraries(orbslam3_stereo_inertial_node
  ${ORB_SLAM3_ROOT}/lib/libORB_SLAM3.so
  ${ORB_SLAM3_ROOT}/Thirdparty/DBoW2/lib/libDBoW2.so
  ${ORB_SLAM3_ROOT}/Thirdparty/g2o/lib/libg2o.so
  ${OpenCV_LIBS}
  ${Pangolin_LIBRARIES})
ament_target_dependencies(orbslam3_stereo_inertial_node
  rclcpp sensor_msgs nav_msgs std_msgs cv_bridge message_filters tf2_ros)

install(TARGETS orbslam3_stereo_inertial_node DESTINATION lib/${PROJECT_NAME})
ament_package()
