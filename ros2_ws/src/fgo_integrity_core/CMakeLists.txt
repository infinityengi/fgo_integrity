cmake_minimum_required(VERSION 3.16)
project(fgo_integrity_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(FGO_WITH_GTSAM "Build GTSAM-backed fixed-lag smoother targets" OFF)
option(FGO_WITH_ONNX "Enable ONNX Runtime C++ inference wrapper" OFF)
include(CTest)

find_package(Eigen3 REQUIRED)

if(FGO_WITH_GTSAM)
  find_package(GTSAM REQUIRED)
  add_library(fgo_integrity_core STATIC src/fusion_engine.cpp)
  target_include_directories(fgo_integrity_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  )
  target_link_libraries(fgo_integrity_core PUBLIC Eigen3::Eigen gtsam gtsam_unstable)
  target_compile_definitions(fgo_integrity_core PUBLIC FGO_HAS_GTSAM=1)
else()
  add_library(fgo_integrity_core INTERFACE)
  target_include_directories(fgo_integrity_core INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  )
  target_link_libraries(fgo_integrity_core INTERFACE Eigen3::Eigen)
endif()

if(FGO_WITH_ONNX)
  if(FGO_WITH_GTSAM)
    target_compile_definitions(fgo_integrity_core PUBLIC FGO_HAS_ONNX=1)
  else()
    target_compile_definitions(fgo_integrity_core INTERFACE FGO_HAS_ONNX=1)
  endif()
endif()

# Headless M0_l2 GNSS+IMU runner (CSV/JSONL trace -> ENU TUM trajectory)
add_executable(m02_headless_runner src/m02_headless_runner.cpp)
target_link_libraries(m02_headless_runner PRIVATE fgo_integrity_core)

if(BUILD_TESTING)
  find_package(GTest REQUIRED)

  add_executable(test_woodbury_cpp tests/test_woodbury_cpp.cpp)
  target_link_libraries(test_woodbury_cpp PRIVATE fgo_integrity_core GTest::gtest_main)
  target_compile_definitions(test_woodbury_cpp PRIVATE FGO_HAS_GTEST=1)
  add_test(NAME test_woodbury_cpp COMMAND test_woodbury_cpp)

  add_executable(test_araim_m04 tests/test_araim_m04.cpp)
  target_link_libraries(test_araim_m04 PRIVATE fgo_integrity_core GTest::gtest_main)
  add_test(NAME test_araim_m04 COMMAND test_araim_m04)

  # Engine integration tests need the compiled BatchFixedLagFusionEngine (GTSAM build only).
  if(FGO_WITH_GTSAM)
    add_executable(test_m04_engine tests/test_m04_engine.cpp)
    target_link_libraries(test_m04_engine PRIVATE fgo_integrity_core GTest::gtest_main)
    add_test(NAME test_m04_engine COMMAND test_m04_engine)

    add_executable(test_m05_hybrid tests/test_m05_hybrid.cpp)
    target_link_libraries(test_m05_hybrid PRIVATE fgo_integrity_core GTest::gtest_main)
    add_test(NAME test_m05_hybrid COMMAND test_m05_hybrid)

    add_executable(test_lidar_degen tests/test_lidar_degen.cpp)
    target_link_libraries(test_lidar_degen PRIVATE fgo_integrity_core GTest::gtest_main)
    add_test(NAME test_lidar_degen COMMAND test_lidar_degen)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_factors.cpp")
    add_executable(test_factors tests/test_factors.cpp)
    target_link_libraries(test_factors PRIVATE fgo_integrity_core GTest::gtest)
    target_compile_definitions(test_factors PRIVATE FGO_USE_GTEST=1)
    add_test(NAME test_factors COMMAND test_factors)
  endif()
endif()

include(CMakePackageConfigHelpers)

if(FGO_WITH_GTSAM)
  install(TARGETS fgo_integrity_core m02_headless_runner
    EXPORT fgo_integrity_coreTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
  )
else()
  install(TARGETS fgo_integrity_core m02_headless_runner
    EXPORT fgo_integrity_coreTargets
    RUNTIME DESTINATION bin
  )
endif()
install(DIRECTORY include/ DESTINATION include)
install(EXPORT fgo_integrity_coreTargets
  FILE fgo_integrity_coreTargets.cmake
  NAMESPACE fgo_integrity_core::
  DESTINATION lib/cmake/fgo_integrity_core
)
configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/fgo_integrity_coreConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/fgo_integrity_coreConfig.cmake"
  INSTALL_DESTINATION lib/cmake/fgo_integrity_core
)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/fgo_integrity_coreConfig.cmake"
  DESTINATION lib/cmake/fgo_integrity_core
)
