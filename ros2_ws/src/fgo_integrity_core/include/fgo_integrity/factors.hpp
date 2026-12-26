// Copyright 2026 Om Prakash Sahu
// SPDX-License-Identifier: Apache-2.0
//
// Clean-room discrete-time GNSS pseudorange factor and IMU/bias topology
// helpers for fgo_integrity_core.
//
// Authoritative references:
//   - SPEC.md §1, §2.1 (Errata Fix #1: Pose3 body-frame right retraction)
//   - SPEC.md §2.3 (Errata Fix #5 / D3: ImuFactor + explicit BetweenFactor)
//   - SPEC.md Invariants I1 (Jacobian accuracy < 1e-6) and I7 (clean-room)

#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

#ifdef FGO_HAS_GTSAM
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Key.h>
#include <gtsam/navigation/ImuBias.h>
#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/nonlinear/NonlinearFactor.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#endif

namespace fgo {

/// WGS-84 Earth rotation rate [rad/s] (SPEC.md §2.1).
inline constexpr double kOmegaE = 7.2921151467e-5;

/// Speed of light in vacuum [m/s].
inline constexpr double kSpeedOfLight = 299792458.0;

/// Sagnac coefficient omega_e / c [s/m^2].
inline constexpr double kSagnacCoeff = kOmegaE / kSpeedOfLight;

/// Analytical skew-symmetric matrix [v]_x such that skew(v) * w == v.cross(w).
inline Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
  Eigen::Matrix3d m;
  m << 0.0, -v.z(), v.y(),
       v.z(), 0.0, -v.x(),
       -v.y(), v.x(), 0.0;
  return m;
}

/// SO(3) exponential map via Rodrigues' formula (for standalone SE(3) checks).
inline Eigen::Matrix3d so3Exp(const Eigen::Vector3d& phi) {
  const double theta = phi.norm();
  if (theta < 1e-12) {
    return Eigen::Matrix3d::Identity() + skew(phi);
  }
  const Eigen::Vector3d axis = phi / theta;
  const Eigen::Matrix3d K = skew(axis);
  return Eigen::Matrix3d::Identity() + std::sin(theta) * K +
         (1.0 - std::cos(theta)) * (K * K);
}

/// Passive Earth-rotation (Sagnac) correction R_z(omega_e * tau) * p_sat_tx.
///
/// Matches src/fgo_integrity/geodesy.py::sagnac_rotate():
///   R_z(alpha) = [[ cos(alpha),  sin(alpha), 0],
///                 [-sin(alpha),  cos(alpha), 0],
///                 [          0,           0, 1]]
/// To first order, ||R_z(alpha) p_s - p_r|| = ||p_s - p_r|| + (omega_e/c)*(x_s*y_r - y_s*x_r).
inline Eigen::Vector3d sagnacRotate(const Eigen::Vector3d& sat_pos_tx_ecef_m,
                                    double transit_time_s) {
  const double alpha = kOmegaE * transit_time_s;
  const double c = std::cos(alpha);
  const double s = std::sin(alpha);
  return Eigen::Vector3d(c * sat_pos_tx_ecef_m.x() + s * sat_pos_tx_ecef_m.y(),
                         -s * sat_pos_tx_ecef_m.x() + c * sat_pos_tx_ecef_m.y(),
                         sat_pos_tx_ecef_m.z());
}

/// GNSS antenna ECEF position: p_a^e = p_0^e + R_n^e * (p_k^n + R_{b,k}^n * l^b).
inline Eigen::Vector3d antennaPositionEcef(
    const Eigen::Vector3d& origin_ecef_m, const Eigen::Matrix3d& R_enu_to_ecef,
    const Eigen::Matrix3d& R_body_to_enu, const Eigen::Vector3d& pos_enu_m,
    const Eigen::Vector3d& lever_arm_body_m) {
  return origin_ecef_m + R_enu_to_ecef * (pos_enu_m + R_body_to_enu * lever_arm_body_m);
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

/// Measurement and frame parameters for a single-epoch pseudorange factor.
struct PseudorangeModel {
  Eigen::Vector3d origin_ecef_m{Eigen::Vector3d::Zero()};
  Eigen::Matrix3d R_enu_to_ecef{Eigen::Matrix3d::Identity()};
  Eigen::Vector3d lever_arm_body_m{Eigen::Vector3d::Zero()};
  Eigen::Vector3d sat_pos_sagnac_ecef_m{Eigen::Vector3d::Zero()};
  double measured_pr_m{0.0};
  double sat_clock_bias_m{0.0};  ///< c * delta_t_s [m], subtracted in h_rho.
  double iono_delay_m{0.0};      ///< Ionospheric delay I_i [m].
  double tropo_delay_m{0.0};     ///< Tropospheric delay T_i [m].
  Eigen::Index sys_idx{0};       ///< Constellation clock bias index in c_k.
  Eigen::Index clock_dim{2};     ///< Total clock state size (n_sys + 1).
};

/// Result of evaluating the pure-Eigen pseudorange residual and Jacobians.
struct PseudorangeEvalResult {
  double residual_m{0.0};
  Eigen::Matrix<double, 1, 6> H_pose{Eigen::Matrix<double, 1, 6>::Zero()};
  Eigen::RowVectorXd H_clock;
};

/// Pure-Eigen pseudorange residual e = h_rho - rho_tilde and analytical Jacobians.
///
/// State tangent conventions (SPEC.md §2.1):
///   - Pose3 right retraction: R <- R * Exp(dphi^b), p <- p + R * drho^b ([rot(3), trans(3)]).
///   - Clock state: c_k = [dt_r_0, ..., dt_r_{n_sys-1}, ddt_r]^T in [m, ..., m, m/s].
inline PseudorangeEvalResult evaluatePseudorange(
    const PseudorangeModel& model, const Eigen::Matrix3d& R_body_to_enu,
    const Eigen::Vector3d& pos_enu_m, const Eigen::VectorXd& clock_state,
    bool compute_jacobians = true) {
  if (model.clock_dim < 2) {
    throw std::invalid_argument("PseudorangeModel::clock_dim must be >= 2");
  }
  if (clock_state.size() != model.clock_dim) {
    throw std::invalid_argument("clock_state size does not match PseudorangeModel::clock_dim");
  }
  if (model.sys_idx < 0 || model.sys_idx >= model.clock_dim - 1) {
    throw std::invalid_argument("PseudorangeModel::sys_idx out of range for bias entries");
  }

  const Eigen::Vector3d p_ant_ecef = antennaPositionEcef(
      model.origin_ecef_m, model.R_enu_to_ecef, R_body_to_enu, pos_enu_m, model.lever_arm_body_m);
  const Eigen::Vector3d los = model.sat_pos_sagnac_ecef_m - p_ant_ecef;
  const double range_m = los.norm();
  if (range_m < 1e-6) {
    throw std::domain_error("Degenerate pseudorange geometry: range < 1e-6 m");
  }

  PseudorangeEvalResult out;
  const double h_rho = range_m + clock_state(model.sys_idx) - model.sat_clock_bias_m +
                       model.iono_delay_m + model.tropo_delay_m;
  out.residual_m = h_rho - model.measured_pr_m;

  if (compute_jacobians) {
    const Eigen::Vector3d u_los_ecef = los / range_m;
    out.H_pose = pseudorangePose3Jacobian(u_los_ecef, model.R_enu_to_ecef, R_body_to_enu,
                                          model.lever_arm_body_m);
    out.H_clock = Eigen::RowVectorXd::Zero(model.clock_dim);
    out.H_clock(0, model.sys_idx) = 1.0;
  }
  return out;
}

#ifdef FGO_HAS_GTSAM

namespace detail {
/// Assign an Eigen matrix to GTSAM's OptionalMatrixType across 4.2 (boost::optional)
/// and 4.3 (Matrix* raw pointer).
template <typename OptMat, typename Derived>
inline void assignOptionalMatrix(OptMat& opt_mat, const Eigen::MatrixBase<Derived>& value) {
  if (opt_mat) {
    *opt_mat = value;
  }
}

/// Construct an OptionalMatrixType bound to a writable gtsam::Matrix buffer.
template <typename OptMat = gtsam::OptionalMatrixType>
inline OptMat bindOptionalMatrix(gtsam::Matrix& buf) {
  if constexpr (std::is_pointer_v<OptMat>) {
    return &buf;
  } else {
    return OptMat(buf);
  }
}
}  // namespace detail

/// Tightly coupled GNSS pseudorange factor connecting (Pose3, ClockVector).
///
/// Implements SPEC.md §2.1 (Errata Fix #1) with body-frame right retraction Jacobians.
class PseudorangeFactor : public gtsam::NoiseModelFactorN<gtsam::Pose3, gtsam::Vector> {
 public:
  using Base = gtsam::NoiseModelFactorN<gtsam::Pose3, gtsam::Vector>;

  PseudorangeFactor(gtsam::Key pose_key, gtsam::Key clock_key, PseudorangeModel model,
                    const gtsam::SharedNoiseModel& noise_model)
      : Base(noise_model, pose_key, clock_key), model_(std::move(model)) {}

  ~PseudorangeFactor() override = default;

  [[nodiscard]] gtsam::NonlinearFactor::shared_ptr clone() const override {
    return std::static_pointer_cast<gtsam::NonlinearFactor>(
        std::make_shared<PseudorangeFactor>(*this));
  }

  gtsam::Vector evaluateError(
      const gtsam::Pose3& pose, const gtsam::Vector& clock,
      gtsam::OptionalMatrixType H_pose = gtsam::OptionalMatrixType{},
      gtsam::OptionalMatrixType H_clock = gtsam::OptionalMatrixType{}) const override {
    const bool need_jac = static_cast<bool>(H_pose) || static_cast<bool>(H_clock);
    const PseudorangeEvalResult res = evaluatePseudorange(
        model_, pose.rotation().matrix(), pose.translation(), clock, need_jac);
    detail::assignOptionalMatrix(H_pose, res.H_pose);
    detail::assignOptionalMatrix(H_clock, res.H_clock);
    return (gtsam::Vector(1) << res.residual_m).finished();
  }

  [[nodiscard]] const PseudorangeModel& model() const { return model_; }

 private:
  PseudorangeModel model_;
};

/// IMU bias random-walk and STATE_ALERT anchoring configuration (SPEC.md §2.3).
struct ImuBiasRwConfig {
  Eigen::Vector3d accel_rw_sigma_mps2_per_sqrt_s{1e-3, 1e-3, 1e-3};
  Eigen::Vector3d gyro_rw_sigma_radps_per_sqrt_s{1e-4, 1e-4, 1e-4};
  double alert_rw_scale{0.1};
  Eigen::Vector3d alert_anchor_accel_sigma{1e-3, 1e-3, 1e-3};
  Eigen::Vector3d alert_anchor_gyro_sigma{1e-4, 1e-4, 1e-4};
};

/// Build the 6-DOF bias random-walk Diagonal noise model [b_a(3), b_g(3)].
///
/// Scales per-axis RW sigma by sqrt(dt_s) and tightens by cfg.alert_rw_scale
/// while STATE_ALERT is active so slow spoofing cannot be absorbed into b_a.
inline gtsam::noiseModel::Diagonal::shared_ptr makeBiasRandomWalkNoise(
    const ImuBiasRwConfig& cfg, double dt_s, bool alert_active = false) {
  if (dt_s <= 0.0) {
    throw std::invalid_argument("makeBiasRandomWalkNoise requires dt_s > 0");
  }
  const double scale = std::sqrt(dt_s) * (alert_active ? cfg.alert_rw_scale : 1.0);
  Eigen::Matrix<double, 6, 1> sigmas;
  sigmas.head<3>() = cfg.accel_rw_sigma_mps2_per_sqrt_s * scale;
  sigmas.tail<3>() = cfg.gyro_rw_sigma_radps_per_sqrt_s * scale;
  return gtsam::noiseModel::Diagonal::Sigmas(sigmas);
}

/// Add the locked SPEC.md §2.3 (Errata Fix #5 / D3) IMU factor topology:
///   gtsam::ImuFactor(X_i, V_i, X_j, V_j, B_i, pim)
///   + explicit gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>(B_i, B_j, 0, rw_noise)
///
/// NEVER pair gtsam::CombinedImuFactor with BetweenFactor<ConstantBias>, which
/// double-counts bias random walk.
inline void addImuAndBiasFactors(gtsam::NonlinearFactorGraph& graph, gtsam::Key x_i, gtsam::Key v_i,
                                 gtsam::Key x_j, gtsam::Key v_j, gtsam::Key b_i, gtsam::Key b_j,
                                 const gtsam::PreintegratedImuMeasurements& pim,
                                 const gtsam::SharedNoiseModel& bias_rw_noise) {
  graph.emplace_shared<gtsam::ImuFactor>(x_i, v_i, x_j, v_j, b_i, pim);
  graph.emplace_shared<gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>>(
      b_i, b_j, gtsam::imuBias::ConstantBias(), bias_rw_noise);
}

/// Add ImuFactor + explicit BetweenFactor<ConstantBias> with STATE_ALERT RW
/// tightening and optional anchor PriorFactor<ConstantBias> at B_j (SPEC.md §2.3).
inline void addImuAndBiasFactors(
    gtsam::NonlinearFactorGraph& graph, gtsam::Key x_i, gtsam::Key v_i, gtsam::Key x_j,
    gtsam::Key v_j, gtsam::Key b_i, gtsam::Key b_j,
    const gtsam::PreintegratedImuMeasurements& pim, const ImuBiasRwConfig& rw_cfg, double dt_s,
    bool alert_active = false, const gtsam::imuBias::ConstantBias* alert_anchor_bias = nullptr) {
  const auto rw_noise = makeBiasRandomWalkNoise(rw_cfg, dt_s, alert_active);
  addImuAndBiasFactors(graph, x_i, v_i, x_j, v_j, b_i, b_j, pim, rw_noise);

  if (alert_active && alert_anchor_bias != nullptr) {
    Eigen::Matrix<double, 6, 1> anchor_sigmas;
    anchor_sigmas.head<3>() = rw_cfg.alert_anchor_accel_sigma;
    anchor_sigmas.tail<3>() = rw_cfg.alert_anchor_gyro_sigma;
    const auto anchor_noise = gtsam::noiseModel::Diagonal::Sigmas(anchor_sigmas);
    graph.emplace_shared<gtsam::PriorFactor<gtsam::imuBias::ConstantBias>>(
        b_j, *alert_anchor_bias, anchor_noise);
  }
}

#endif  // FGO_HAS_GTSAM

}  // namespace fgo
