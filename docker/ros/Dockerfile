# ROS 2 Humble + ORB-SLAM3 (v1.0) + robot_localization + ONNX Runtime.
# Build: make build-ros   (~20-30 min, ~6 GB; ORB-SLAM3 compiles from source)
FROM ros:humble-ros-base-jammy

ARG DEBIAN_FRONTEND=noninteractive
ARG JOBS=8
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git wget pkg-config python3-pip python3-colcon-common-extensions \
      libeigen3-dev libopencv-dev libboost-serialization-dev libssl-dev \
      libgl1-mesa-dev libglew-dev libepoxy-dev libwayland-dev libxkbcommon-dev wayland-protocols \
      ros-humble-cv-bridge ros-humble-message-filters ros-humble-tf2-ros ros-humble-tf2-geometry-msgs \
      ros-humble-robot-localization ros-humble-robot-state-publisher ros-humble-xacro \
      ros-humble-rviz2 ros-humble-rmw-fastrtps-cpp ros-humble-image-transport \
 && rm -rf /var/lib/apt/lists/*

# Pangolin (ORB-SLAM3 dependency; viewer stays off by default)
RUN git clone --depth 1 --branch v0.8 https://github.com/stevenlovegrove/Pangolin.git /opt/Pangolin \
 && cmake -S /opt/Pangolin -B /opt/Pangolin/build -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_TOOLS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_PANGOLIN_PYTHON=OFF -DBUILD_TESTS=OFF \
 && cmake --build /opt/Pangolin/build -j${JOBS} && cmake --install /opt/Pangolin/build \
 && rm -rf /opt/Pangolin/build && ldconfig

# ORB-SLAM3 v1.0: patched for GCC 11 / C++14 and built without -march=native so
# Eigen alignment matches our node (mixing native/non-native builds segfaults).
ENV ORB_SLAM3_ROOT=/opt/ORB_SLAM3
RUN git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git ${ORB_SLAM3_ROOT} \
 && cd ${ORB_SLAM3_ROOT} && git checkout v1.0-release \
 && sed -i 's/++11/++14/g' CMakeLists.txt \
 && sed -i 's/-march=native//g' CMakeLists.txt Thirdparty/DBoW2/CMakeLists.txt Thirdparty/g2o/CMakeLists.txt \
 && sed -i 's/std::pair<const KeyFrame\*, g2o::Sim3>/std::pair<KeyFrame* const, g2o::Sim3>/' include/LoopClosing.h \
 && sed -i 's/find_package(OpenCV 4.4)/find_package(OpenCV 4 REQUIRED)/' CMakeLists.txt \
 && for d in DBoW2 g2o; do \
      cmake -S Thirdparty/$d -B Thirdparty/$d/build -DCMAKE_BUILD_TYPE=Release && \
      cmake --build Thirdparty/$d/build -j${JOBS}; done \
 && cmake -S Thirdparty/Sophus -B Thirdparty/Sophus/build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF \
 && cmake --build Thirdparty/Sophus/build -j${JOBS} \
 && tar -xzf Vocabulary/ORBvoc.txt.tar.gz -C Vocabulary \
 && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
 && cmake --build build --target ORB_SLAM3 -j${JOBS} \
 && rm -rf build Thirdparty/*/build
ENV LD_LIBRARY_PATH=${ORB_SLAM3_ROOT}/lib:${ORB_SLAM3_ROOT}/Thirdparty/DBoW2/lib:${ORB_SLAM3_ROOT}/Thirdparty/g2o/lib:${LD_LIBRARY_PATH}

RUN pip3 install --no-cache-dir "numpy>=1.24,<2" "onnxruntime==1.19.2" "gymnasium==1.0.0"

ENV RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    PYTHONPATH=/workspace/rl \
    FASTRTPS_DEFAULT_PROFILES_FILE=/workspace/docker/fastdds_udp.xml
RUN echo 'source /opt/ros/humble/setup.bash' >> /root/.bashrc \
 && echo '[ -f /workspace/ros_ws/install/setup.bash ] && source /workspace/ros_ws/install/setup.bash' >> /root/.bashrc
WORKDIR /workspace/ros_ws
CMD ["bash"]
