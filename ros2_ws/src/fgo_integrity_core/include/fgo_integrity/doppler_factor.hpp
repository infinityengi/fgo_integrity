// Copyright 2026 Om Prakash Sahu
// SPDX-License-Identifier: Apache-2.0
//
// Clean-room discrete-time GNSS Doppler factor with lever-arm angular-rate
// compensation and Sagnac range-rate correction for fgo_integrity_core.
//
// Authoritative references:
//   - SPEC.md §2.2 (Errata Fix #1: 4-way Doppler factor on X, V, B, C)
//   - src/fgo_integrity/geodesy.py::sagnac_rotate (passive R_z(omega_e * tau))
//   - src/fgo_integrity/spp.py::_solve_doppler_velocity
//   - SPEC.md Invariants I1 (Jacobian accuracy < 1e-6) and I7 (clean-room)

#pragma once

#include <Eigen/Core>
#include <memory>
#include <stdexcept>
#include <utility>

#include "fgo_integrity/factors.hpp"

namespace fgo {

/// Time derivative of the passive Sagnac range correction [m/s].
///
/// Consistent with passive R_z(omega_e * tau) used in geodesy.py::sagnac_rotate():
///   Delta_sagnac     = +(omega_e / c) * (p_s.x * p_a.y - p_s.y * p_a.x)
///   d(Delta_sagnac)/dt = +(omega_e / c) * (v_s.x * p_a.y + p_s.x * v_a.y
///                                        - v_s.y * p_a.x - p_s.y * v_a.x)
inline double sagnacRangeRateMps(const Eigen::Vector3d& sat_pos_ecef_m,
                                 const Eigen::Vector3d& sat_vel_ecef_mps,
                                 const Eigen::Vector3d& rx_pos_ecef_m,
                                 const Eigen::Vector3d& rx_vel_ecef_mps) {
  return kSagnacCoeff *
         (sat_vel_ecef_mps.x() * rx_pos_ecef_m.y() + sat_pos_ecef_m.x() * rx_vel_ecef_mps.y() -
          sat_vel_ecef_mps.y() * rx_pos_ecef_m.x() - sat_pos_ecef_m.y() * rx_vel_ecef_mps.x());
}

/// GNSS antenna ECEF velocity including lever-arm angular rate:
///   v_a^e = R_n^e * (v_k^n + R_{b,k}^n * ((omega_meas - b_g) x l^b))
inline Eigen::Vector3d antennaVelocityEcef(
    const Eigen::Matrix3d& R_enu_to_ecef, const Eigen::Matrix3d& R_body_to_enu,
    const Eigen::Vector3d& vel_enu_mps, const Eigen::Vector3d& omega_meas_body_radps,
    const Eigen::Vector3d& gyro_bias_radps, const Eigen::Vector3d& lever_arm_body_m) {
  const Eigen::Vector3d omega_corr = omega_meas_body_radps - gyro_bias_radps;
  const Eigen::Vector3d v_lever_body = omega_corr.cross(lever_arm_body_m);
  return R_enu_to_ecef * (vel_enu_mps + R_body_to_enu * v_lever_body);
}

/// Measurement and frame parameters for a single-epoch Doppler factor.
struct DopplerModel {
  Eigen::Vector3d origin_ecef_m{Eigen::Vector3d::Zero()};
  Eigen::Matrix3d R_enu_to_ecef{Eigen::Matrix3d::Identity()};
  Eigen::Vector3d lever_arm_body_m{Eigen::Vector3d::Zero()};
  Eigen::Vector3d sat_pos_sagnac_ecef_m{Eigen::Vector3d::Zero()};
  Eigen::Vector3d sat_vel_ecef_mps{Eigen::Vector3d::Zero()};
  Eigen::Vector3d omega_meas_body_radps{Eigen::Vector3d::Zero()};
  double measured_range_rate_mps{0.0};  ///< rho_dot_tilde = -lambda_i * f_{D,i} [m/s].
  double sat_clock_drift_mps{0.0};      ///< c * delta_t_dot_s [m/s], subtracted in h.
  Eigen::Index clock_dim{2};            ///< Total clock state size (n_sys + 1); drift at last idx.

  /// Convert Doppler shift [Hz] to measured range-rate [m/s] (SPEC.md §2.2).
  static constexpr double rangeRateFromDopplerHz(double doppler_hz, double wavelength_m) {
    return -wavelength_m * doppler_hz;
  }
};

/// Result of evaluating the pure-Eigen Doppler residual and exact Jacobians.
struct DopplerEvalResult {
  double residual_mps{0.0};
  Eigen::Matrix<double, 1, 6> H_pose{Eigen::Matrix<double, 1, 6>::Zero()};   ///< [rot(3), trans(3)]
  Eigen::Matrix<double, 1, 3> H_vel{Eigen::Matrix<double, 1, 3>::Zero()};    ///< ENU velocity
  Eigen::Matrix<double, 1, 6> H_bias{Eigen::Matrix<double, 1, 6>::Zero()};   ///< [b_a(3), b_g(3)]
  Eigen::RowVectorXd H_clock;                                                ///< 1 x clock_dim
};

/// Pure-Eigen Doppler residual e = h_{rho_dot} - rho_dot_tilde and exact Jacobians.
///
/// Includes:
///   - LOS unit vector derivative du/dp_a = -(1/rho)*(I - u u^T)
///   - Lever-arm position and angular-rate velocity derivatives w.r.t. Pose3 and b_g
///   - Passive Sagnac range-rate derivatives w.r.t. p_a^e and v_a^e
///   - Clock drift at index (clock_dim - 1)
inline DopplerEvalResult evaluateDoppler(
    const DopplerModel& model, const Eigen::Matrix3d& R_body_to_enu,
    const Eigen::Vector3d& pos_enu_m, const Eigen::Vector3d& vel_enu_mps,
    const Eigen::Vector3d& gyro_bias_radps, const Eigen::VectorXd& clock_state,
    bool compute_jacobians = true) {
  if (model.clock_dim < 2) {
    throw std::invalid_argument("DopplerModel::clock_dim must be >= 2");
  }
  if (clock_state.size() != model.clock_dim) {
    throw std::invalid_argument("clock_state size does not match DopplerModel::clock_dim");
  }

  const Eigen::Vector3d p_ant_ecef = antennaPositionEcef(
      model.origin_ecef_m, model.R_enu_to_ecef, R_body_to_enu, pos_enu_m, model.lever_arm_body_m);
  const Eigen::Vector3d omega_corr = model.omega_meas_body_radps - gyro_bias_radps;
  const Eigen::Vector3d v_lever_body = omega_corr.cross(model.lever_arm_body_m);
  const Eigen::Vector3d v_ant_ecef =
      model.R_enu_to_ecef * (vel_enu_mps + R_body_to_enu * v_lever_body);

  const Eigen::Vector3d los = model.sat_pos_sagnac_ecef_m - p_ant_ecef;
  const double range_m = los.norm();
  if (range_m < 1e-6) {
    throw std::domain_error("Degenerate Doppler geometry: range < 1e-6 m");
  }
  const Eigen::Vector3d u_los_ecef = los / range_m;
  const Eigen::Vector3d v_rel = model.sat_vel_ecef_mps - v_ant_ecef;
  const double sagnac_rr = sagnacRangeRateMps(
      model.sat_pos_sagnac_ecef_m, model.sat_vel_ecef_mps, p_ant_ecef, v_ant_ecef);
  const Eigen::Index drift_idx = model.clock_dim - 1;

  DopplerEvalResult out;
  const double h_rr = u_los_ecef.dot(v_rel) + sagnac_rr + clock_state(drift_idx) -
                      model.sat_clock_drift_mps;
  out.residual_mps = h_rr - model.measured_range_rate_mps;

  if (compute_jacobians) {
    // Gradients of h_rr w.r.t. antenna ECEF position and velocity.
    const Eigen::Vector3d v_perp = v_rel - u_los_ecef.dot(v_rel) * u_los_ecef;
    const Eigen::RowVector3d grad_sagnac_p =
        kSagnacCoeff *
        Eigen::RowVector3d(-model.sat_vel_ecef_mps.y(), model.sat_vel_ecef_mps.x(), 0.0);
    const Eigen::RowVector3d grad_sagnac_v =
        kSagnacCoeff *
        Eigen::RowVector3d(-model.sat_pos_sagnac_ecef_m.y(), model.sat_pos_sagnac_ecef_m.x(), 0.0);

    const Eigen::RowVector3d dh_dp_ant = -(v_perp.transpose() / range_m) + grad_sagnac_p;
    const Eigen::RowVector3d dh_dv_ant = -u_los_ecef.transpose() + grad_sagnac_v;

    const Eigen::Matrix3d R_be = model.R_enu_to_ecef * R_body_to_enu;

    // Pose3 body-frame right retraction [rot(3), trans(3)]:
    //   dp_a / dphi^b = -R_be * [l^b]_x,   dp_a / drho^b = R_be
    //   dv_a / dphi^b = -R_be * [v_lever^b]_x, dv_a / drho^b = 0
    out.H_pose.leftCols<3>() =
        dh_dp_ant * (-R_be * skew(model.lever_arm_body_m)) +
        dh_dv_ant * (-R_be * skew(v_lever_body));
    out.H_pose.rightCols<3>() = dh_dp_ant * R_be;

    // Velocity3 in ENU frame.
    out.H_vel = dh_dv_ant * model.R_enu_to_ecef;

    // ConstantBias [b_a(3), b_g(3)]:
    //   d((omega - b_g) x l^b) / db_g = -d(b_g x l^b)/db_g = +[l^b]_x
    out.H_bias.leftCols<3>().setZero();
    out.H_bias.rightCols<3>() = dh_dv_ant * (R_be * skew(model.lever_arm_body_m));

    // Clock vector [dt_r_0, ..., dt_r_{n_sys-1}, ddt_r].
    out.H_clock = Eigen::RowVectorXd::Zero(model.clock_dim);
    out.H_clock(0, drift_idx) = 1.0;
  }
  return out;
}

#ifdef FGO_HAS_GTSAM

/// 4-way tightly coupled GNSS Doppler factor connecting (Pose3, Vel3, Bias, Clock).
///
/// Implements SPEC.md §2.2 (Errata Fix #1) with exact lever-arm, gyro-bias, and
/// passive Sagnac range-rate Jacobians.
class DopplerFactor : public gtsam::NoiseModelFactorN<gtsam::Pose3, gtsam::Vector3,
                                                      gtsam::imuBias::ConstantBias,
                                                      gtsam::Vector> {
 public:
  using Base = gtsam::NoiseModelFactorN<gtsam::Pose3, gtsam::Vector3,
                                        gtsam::imuBias::ConstantBias, gtsam::Vector>;

  DopplerFactor(gtsam::Key pose_key, gtsam::Key vel_key, gtsam::Key bias_key,
                gtsam::Key clock_key, DopplerModel model,
                const gtsam::SharedNoiseModel& noise_model)
      : Base(noise_model, pose_key, vel_key, bias_key, clock_key), model_(std::move(model)) {}

  ~DopplerFactor() override = default;

  [[nodiscard]] gtsam::NonlinearFactor::shared_ptr clone() const override {
    return std::static_pointer_cast<gtsam::NonlinearFactor>(
        std::make_shared<DopplerFactor>(*this));
  }

  gtsam::Vector evaluateError(
      const gtsam::Pose3& pose, const gtsam::Vector3& vel_enu,
      const gtsam::imuBias::ConstantBias& bias, const gtsam::Vector& clock,
      gtsam::OptionalMatrixType H_pose = gtsam::OptionalMatrixType{},
      gtsam::OptionalMatrixType H_vel = gtsam::OptionalMatrixType{},
      gtsam::OptionalMatrixType H_bias = gtsam::OptionalMatrixType{},
      gtsam::OptionalMatrixType H_clock = gtsam::OptionalMatrixType{}) const override {
    const bool need_jac = static_cast<bool>(H_pose) || static_cast<bool>(H_vel) ||
                          static_cast<bool>(H_bias) || static_cast<bool>(H_clock);
    const DopplerEvalResult res = evaluateDoppler(
        model_, pose.rotation().matrix(), pose.translation(), vel_enu, bias.gyroscope(), clock,
        need_jac);
    detail::assignOptionalMatrix(H_pose, res.H_pose);
    detail::assignOptionalMatrix(H_vel, res.H_vel);
    detail::assignOptionalMatrix(H_bias, res.H_bias);
    detail::assignOptionalMatrix(H_clock, res.H_clock);
    return (gtsam::Vector(1) << res.residual_mps).finished();
  }

  [[nodiscard]] const DopplerModel& model() const { return model_; }

 private:
  DopplerModel model_;
};

#endif  // FGO_HAS_GTSAM

}  // namespace fgo
