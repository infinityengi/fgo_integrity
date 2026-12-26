cmake_minimum_required(VERSION 3.16)
project(fgo_integrity_msgs)

find_package(ament_cmake REQUIRED)
find_package(std_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/GnssObs.msg"
  "msg/GnssObsArray.msg"
  "msg/ProtectionLevelStamped.msg"
  "msg/IntegrityStatus.msg"
  "msg/FactorGraphDiagnostics.msg"
  DEPENDENCIES std_msgs
)

ament_package()
