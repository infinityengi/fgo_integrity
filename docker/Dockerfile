# Reference build container for M02-M06: Ubuntu 24.04 + ROS 2 Jazzy + GTSAM 4.3.0
# NOTE: Host Python verification (M00) does not require building this image.
FROM ros:jazzy-ros-base-noble

# Escape hatch (EXECUTION_PLAN.md M02.1): override with --build-arg GTSAM_VERSION=4.2.0
# or --build-arg USE_APT_GTSAM=1 if GTSAM 4.3.0 source build fails on the host toolchain.
ARG GTSAM_VERSION=4.3.0
ARG USE_APT_GTSAM=0

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    libeigen3-dev \
    libtbb-dev \
    libboost-all-dev \
    libgtest-dev \
    python3-colcon-common-extensions \
    python3-pip \
  && rm -rf /var/lib/apt/lists/*

RUN if [ "${USE_APT_GTSAM}" = "1" ]; then \
      apt-get update && apt-get install -y --no-install-recommends libgtsam-dev libgtsam-unstable-dev \
      && rm -rf /var/lib/apt/lists/*; \
    else \
      git clone --depth 1 --branch "${GTSAM_VERSION}" https://github.com/borglab/gtsam /opt/gtsam \
      && cmake -S /opt/gtsam -B /opt/gtsam/build \
           -DCMAKE_BUILD_TYPE=Release \
           -DGTSAM_BUILD_TESTS=OFF \
           -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF \
           -DGTSAM_USE_SYSTEM_EIGEN=ON \
           -DGTSAM_BUILD_UNSTABLE=ON \
           -DGTSAM_BUILD_PYTHON=OFF \
      && cmake --build /opt/gtsam/build -j"$(nproc)" \
      && cmake --install /opt/gtsam/build \
      && ldconfig \
      && rm -rf /opt/gtsam/build; \
    fi

WORKDIR /ws
COPY ros2_ws/src /ws/src
RUN . /opt/ros/jazzy/setup.sh \
  && colcon build --symlink-install \
       --cmake-args -DFGO_WITH_GTSAM=ON -DBUILD_TESTING=ON \
  && ctest --test-dir /ws/build/fgo_integrity_core --output-on-failure
