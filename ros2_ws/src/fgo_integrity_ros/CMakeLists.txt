cmake_minimum_required(VERSION 3.16)
project(fgo_integrity_ros LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(lifecycle_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(fgo_integrity_msgs REQUIRED)
find_package(fgo_integrity_core REQUIRED)

add_executable(fgo_integrity_node src/main.cpp)
target_include_directories(fgo_integrity_node PRIVATE src)
target_link_libraries(fgo_integrity_node fgo_integrity_core::fgo_integrity_core)
ament_target_dependencies(fgo_integrity_node
  rclcpp
  rclcpp_lifecycle
  lifecycle_msgs
  sensor_msgs
  geometry_msgs
  fgo_integrity_msgs
)

install(TARGETS fgo_integrity_node
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_lifecycle_node test/test_lifecycle_node.cpp)
  target_include_directories(test_lifecycle_node PRIVATE src)
  target_link_libraries(test_lifecycle_node fgo_integrity_core::fgo_integrity_core)
  ament_target_dependencies(test_lifecycle_node
    rclcpp
    rclcpp_lifecycle
    lifecycle_msgs
    sensor_msgs
    geometry_msgs
    fgo_integrity_msgs
  )
endif()

ament_package()
