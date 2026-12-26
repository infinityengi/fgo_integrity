// Copyright 2026 Om Prakash Sahu
// SPDX-License-Identifier: Apache-2.0
//
// Clean-room discrete-time receiver clock process model and u-blox ±1 ms
// clock-reset variance-inflation factor for fgo_integrity_core.
//
// Authoritative references:
//   - SPEC.md §2.4 (Clock process model c_{k+1} = F c_k + w & reset handler)
//   - SPEC.md Invariants I1 (Jacobian accuracy < 1e-6) and I7 (clean-room)

#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

#include "fgo_integrity/factors.hpp"

namespace fgo {

/// Parameters for the multi-constellation receiver clock process model.
///
/// Clock state vector: c_k = [dt_r_0, ..., dt_r_{n_sys-1}, ddt_r]^T
/// with biases in meters [m] and drift in meters per second [m/s].
struct ClockProcessParams {
  double bias_psd_m2_s{1.0};        ///< White-frequency bias random-walk PSD [m^2/s].
  double drift_psd_m2_s3{0.1};      ///< Frequency drift random-walk PSD [m^2/s^3].
  double reset_threshold_m{1e5};    ///< |median_delta_pr| reset threshold [m] (SPEC.md §2.4).
  double reset_bias_sigma_m{1e6};   ///< Reset std dev [m] -> variance (1e6 m)^2 (SPEC.md §2.4).
  double min_dt_s{1e-6};            ///< Minimum positive dt_s clamp for covariance conditioning.
};

/// Detect u-blox ±1 ms (±299.8 km) discrete receiver clock step (SPEC.md §2.4).
inline bool isClockResetDetected(double median_delta_pr_m, double threshold_m = 1e5) {
  return std::abs(median_delta_pr_m) > threshold_m;
}

/// Clock state transition matrix F (dimension (num_sys + 1) x (num_sys + 1)):
///   F = [[ I_{n_sys},  dt * 1 ],
///        [    0^T   ,    1    ]]
inline Eigen::MatrixXd clockTransitionMatrix(Eigen::Index num_sys, double dt_s) {
  if (num_sys < 1) {
    throw std::invalid_argument("clockTransitionMatrix requires num_sys >= 1");
  }
  const Eigen::Index dim = num_sys + 1;
  Eigen::MatrixXd F = Eigen::MatrixXd::Identity(dim, dim);
  F.topRightCorner(num_sys, 1).setConstant(dt_s);
  return F;
}

/// Discrete-time clock process noise covariance Q(dt_s) (strictly SPD).
///
/// When clock_reset is true (|median_delta_pr| > 1e5 m), inflates every
/// clock-bias variance entry to (params.reset_bias_sigma_m)^2 = (1e6 m)^2
/// and decouples the bias rows from drift so the step reset is cleanly
/// absorbed without corrupting the oscillator drift estimate (SPEC.md §2.4).
inline Eigen::MatrixXd clockProcessCovariance(Eigen::Index num_sys, double dt_s,
                                              const ClockProcessParams& params = {},
                                              bool clock_reset = false) {
  if (num_sys < 1) {
    throw std::invalid_argument("clockProcessCovariance requires num_sys >= 1");
  }
  if (params.bias_psd_m2_s <= 0.0 || params.drift_psd_m2_s3 <= 0.0) {
    throw std::invalid_argument("ClockProcessParams PSD values must be strictly positive");
  }
  const double dt = std::max(dt_s, params.min_dt_s);
  const Eigen::Index dim = num_sys + 1;
  const Eigen::Index drift_idx = num_sys;
  Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(dim, dim);

  if (clock_reset) {
    const double reset_var = params.reset_bias_sigma_m * params.reset_bias_sigma_m;
    for (Eigen::Index i = 0; i < num_sys; ++i) {
      Q(i, i) = reset_var;
    }
    Q(drift_idx, drift_idx) = params.drift_psd_m2_s3 * dt;
    return Q;
  }

  const double q_b = params.bias_psd_m2_s;
  const double q_d = params.drift_psd_m2_s3;
  const double dt2 = dt * dt;
  const double dt3 = dt2 * dt;

  Q.topLeftCorner(num_sys, num_sys).setConstant((1.0 / 3.0) * q_d * dt3);
  for (Eigen::Index i = 0; i < num_sys; ++i) {
    Q(i, i) += q_b * dt;
    Q(i, drift_idx) = 0.5 * q_d * dt2;
    Q(drift_idx, i) = 0.5 * q_d * dt2;
  }
  Q(drift_idx, drift_idx) = q_d * dt;
  return Q;
}

/// Result of evaluating the pure-Eigen clock process residual and Jacobians.
struct ClockEvalResult {
  Eigen::VectorXd residual;
  Eigen::MatrixXd H_prev;  ///< de / dc_k = -F
  Eigen::MatrixXd H_curr;  ///< de / dc_{k+1} = I
};

/// Pure-Eigen clock transition residual e = c_{k+1} - F * c_k and exact Jacobians.
inline ClockEvalResult evaluateClockTransition(const Eigen::VectorXd& c_k,
                                               const Eigen::VectorXd& c_k1, double dt_s,
                                               bool compute_jacobians = true) {
  if (c_k.size() < 2) {
    throw std::invalid_argument("Clock state vector must have dimension >= 2");
  }
  if (c_k.size() != c_k1.size()) {
    throw std::invalid_argument("c_k and c_k1 must have identical dimension");
  }
  const Eigen::Index dim = c_k.size();
  const Eigen::MatrixXd F = clockTransitionMatrix(dim - 1, dt_s);

  ClockEvalResult out;
  out.residual = c_k1 - F * c_k;
  if (compute_jacobians) {
    out.H_prev = -F;
    out.H_curr = Eigen::MatrixXd::Identity(dim, dim);
  }
  return out;
}

#ifdef FGO_HAS_GTSAM

/// Linear clock dynamics factor connecting (c_k, c_{k+1}) with e = c_{k+1} - F * c_k.
///
/// Implements SPEC.md §2.4 with helper factory for u-blox ±1 ms clock resets.
class ClockBetweenFactor : public gtsam::NoiseModelFactorN<gtsam::Vector, gtsam::Vector> {
 public:
  using Base = gtsam::NoiseModelFactorN<gtsam::Vector, gtsam::Vector>;

  ClockBetweenFactor(gtsam::Key c_k_key, gtsam::Key c_k1_key, double dt_s,
                     const gtsam::SharedNoiseModel& noise_model)
      : Base(noise_model, c_k_key, c_k1_key), dt_s_(dt_s) {}

  ~ClockBetweenFactor() override = default;

  /// Construct a ClockBetweenFactor with automatic u-blox ±1 ms reset variance inflation.
  static ClockBetweenFactor makeWithResetDetection(gtsam::Key c_k_key, gtsam::Key c_k1_key,
                                                   Eigen::Index num_sys, double dt_s,
                                                   double median_delta_pr_m,
                                                   const ClockProcessParams& params = {}) {
    const bool is_reset = isClockResetDetected(median_delta_pr_m, params.reset_threshold_m);
    const Eigen::MatrixXd Q = clockProcessCovariance(num_sys, dt_s, params, is_reset);
    const auto noise = gtsam::noiseModel::Gaussian::Covariance(Q);
    return ClockBetweenFactor(c_k_key, c_k1_key, dt_s, noise);
  }

  [[nodiscard]] gtsam::NonlinearFactor::shared_ptr clone() const override {
    return std::static_pointer_cast<gtsam::NonlinearFactor>(
        std::make_shared<ClockBetweenFactor>(*this));
  }

  gtsam::Vector evaluateError(
      const gtsam::Vector& c_k, const gtsam::Vector& c_k1,
      gtsam::OptionalMatrixType H_prev = gtsam::OptionalMatrixType{},
      gtsam::OptionalMatrixType H_curr = gtsam::OptionalMatrixType{}) const override {
    const bool need_jac = static_cast<bool>(H_prev) || static_cast<bool>(H_curr);
    const ClockEvalResult res = evaluateClockTransition(c_k, c_k1, dt_s_, need_jac);
    detail::assignOptionalMatrix(H_prev, res.H_prev);
    detail::assignOptionalMatrix(H_curr, res.H_curr);
    return res.residual;
  }

  [[nodiscard]] double dt() const { return dt_s_; }

 private:
  double dt_s_{1.0};
};

#endif  // FGO_HAS_GTSAM

}  // namespace fgo
