#pragma once

#include <Eigen/Core>

namespace fgo {

/// Analytical skew-symmetric matrix [v]_x.
inline Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
  Eigen::Matrix3d m;
  m << 0.0, -v.z(), v.y(),
       v.z(), 0.0, -v.x(),
       -v.y(), v.x(), 0.0;
  return m;
}

/// Exact GTSAM Pose3 right-tangent pseudorange Jacobian (1 x 6), [rot(3), trans(3)].
///
/// SPEC.md Errata Fix #1:
///   H_{T, rho} = -u^T * R_enu_to_ecef * R_body_to_enu * [ -[l_b]_x , I_3 ]
inline Eigen::Matrix<double, 1, 6> pseudorangePose3Jacobian(
    const Eigen::Vector3d& u_los_ecef, const Eigen::Matrix3d& R_enu_to_ecef,
    const Eigen::Matrix3d& R_body_to_enu, const Eigen::Vector3d& lever_arm_body_m) {
  Eigen::Matrix<double, 3, 6> block;
  block.leftCols<3>() = -skew(lever_arm_body_m);
  block.rightCols<3>() = Eigen::Matrix3d::Identity();
  return -u_los_ecef.transpose() * R_enu_to_ecef * R_body_to_enu * block;
}

}  // namespace fgo
