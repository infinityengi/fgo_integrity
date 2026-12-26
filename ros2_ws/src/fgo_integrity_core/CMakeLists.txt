cmake_minimum_required(VERSION 3.16)
project(fgo_integrity_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(FGO_WITH_GTSAM "Build GTSAM-backed fixed-lag smoother targets" OFF)
option(FGO_WITH_ONNX "Enable ONNX Runtime C++ inference wrapper" OFF)

find_package(Eigen3 REQUIRED)

add_library(fgo_integrity_core INTERFACE)
target_include_directories(fgo_integrity_core INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(fgo_integrity_core INTERFACE Eigen3::Eigen)

if(FGO_WITH_GTSAM)
  find_package(GTSAM REQUIRED)
  target_link_libraries(fgo_integrity_core INTERFACE gtsam gtsam_unstable)
  target_compile_definitions(fgo_integrity_core INTERFACE FGO_HAS_GTSAM=1)
endif()

if(FGO_WITH_ONNX)
  target_compile_definitions(fgo_integrity_core INTERFACE FGO_HAS_ONNX=1)
endif()
