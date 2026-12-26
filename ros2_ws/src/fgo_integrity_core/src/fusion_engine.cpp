// Copyright 2026 Om Prakash Sahu
// SPDX-License-Identifier: Apache-2.0
//
// M0_l2 discrete fixed-lag tightly coupled GNSS/IMU smoother implementation.
// Backed by gtsam::BatchFixedLagSmoother (10 s window, D1/D7 escape hatch) with
// gtsam::ImuFactor + explicit BetweenFactor<ConstantBias> (D3 / Errata Fix #5)
// and u-blox ±1 ms clock-reset variance inflation (SPEC.md §2.4).

#include "fgo_integrity/fusion_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "fgo_integrity/clock_factor.hpp"
#include "fgo_integrity/doppler_factor.hpp"
#include "fgo_integrity/factors.hpp"

#ifdef FGO_HAS_GTSAM
#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot3.h>
#include <gtsam/inference/Key.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/navigation/ImuBias.h>
#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/navigation/PreintegrationParams.h>
#include <gtsam/nonlinear/LevenbergMarquardtParams.h>
#include <gtsam/nonlinear/Marginals.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/PriorFactor.h>
#if __has_include(<gtsam/nonlinear/BatchFixedLagSmoother.h>)
#include <gtsam/nonlinear/BatchFixedLagSmoother.h>
#include <gtsam/nonlinear/FixedLagSmoother.h>
#else
#include <gtsam_unstable/nonlinear/BatchFixedLagSmoother.h>
#include <gtsam_unstable/nonlinear/FixedLagSmoother.h>
#endif
#endif

namespace fgo {

#ifdef FGO_HAS_GTSAM
namespace {

inline gtsam::Key poseKey(std::uint64_t idx) { return gtsam::Symbol('x', idx); }
inline gtsam::Key velKey(std::uint64_t idx) { return gtsam::Symbol('v', idx); }
inline gtsam::Key biasKey(std::uint64_t idx) { return gtsam::Symbol('b', idx); }
inline gtsam::Key clockKey(std::uint64_t idx) { return gtsam::Symbol('c', idx); }

}  // namespace
#endif

struct BatchFixedLagFusionEngine::Impl {
  FusionConfig cfg;
  Eigen::Matrix3d R_enu_to_ecef{Eigen::Matrix3d::Identity()};
  std::uint64_t epoch_count{0};
  bool initialized{false};
  bool bias_frozen{false};
  bool last_clock_reset{false};
  double last_epoch_time_s{0.0};
  double last_imu_time_s{0.0};
  bool has_imu_time{false};
  bool force_next_clock_reset{false};
  double forced_clock_reset_sigma_m{1.0e6};

  std::vector<GnssSatMeasurement> prev_obs;
  std::vector<ImuMeasurement> pending_imu;
  Eigen::Vector3d last_gyro_body{Eigen::Vector3d::Zero()};

#ifdef FGO_HAS_GTSAM
  std::unique_ptr<gtsam::BatchFixedLagSmoother> smoother;
  std::shared_ptr<gtsam::PreintegrationParams> preint_params;
  gtsam::imuBias::ConstantBias last_clean_bias{};
  gtsam::Pose3 last_pose{};
  gtsam::Vector3 last_vel{gtsam::Vector3::Zero()};
  gtsam::imuBias::ConstantBias last_bias{};
  gtsam::Vector last_clock;
  Eigen::MatrixXd last_pose_clock_cov;
  ImuBiasRwConfig bias_rw_cfg{};
  ClockProcessParams clock_params{};
#endif

  explicit Impl(FusionConfig c) : cfg(std::move(c)) {
    cfg.num_systems = std::max(1, cfg.num_systems);
    R_enu_to_ecef = enuToEcefRotation(cfg.origin_ecef_m);

#ifdef FGO_HAS_GTSAM
    gtsam::LevenbergMarquardtParams lm;
    lm.setMaxIterations(std::max(1, cfg.max_batch_iterations));
    lm.setRelativeErrorTol(cfg.relative_error_tol);
    lm.setAbsoluteErrorTol(cfg.absolute_error_tol);
    smoother = std::make_unique<gtsam::BatchFixedLagSmoother>(cfg.lag_window_s, lm);

    // Local ENU frame has +Z Up -> MakeSharedU sets gravity = (0, 0, -g).
    preint_params = gtsam::PreintegrationParams::MakeSharedU(cfg.gravity_mps2);
    preint_params->accelerometerCovariance =
        Eigen::Matrix3d::Identity() * (cfg.accel_noise_sigma * cfg.accel_noise_sigma);
    preint_params->gyroscopeCovariance =
        Eigen::Matrix3d::Identity() * (cfg.gyro_noise_sigma * cfg.gyro_noise_sigma);
    preint_params->integrationCovariance =
        Eigen::Matrix3d::Identity() * (cfg.integration_sigma * cfg.integration_sigma);

    bias_rw_cfg.accel_rw_sigma_mps2_per_sqrt_s =
        Eigen::Vector3d::Constant(cfg.accel_bias_rw_sigma);
    bias_rw_cfg.gyro_rw_sigma_radps_per_sqrt_s =
        Eigen::Vector3d::Constant(cfg.gyro_bias_rw_sigma);
    bias_rw_cfg.alert_rw_scale = cfg.alert_bias_rw_scale;
    bias_rw_cfg.alert_anchor_accel_sigma =
        Eigen::Vector3d::Constant(cfg.alert_bias_anchor_sigma_accel);
    bias_rw_cfg.alert_anchor_gyro_sigma =
        Eigen::Vector3d::Constant(cfg.alert_bias_anchor_sigma_gyro);

    clock_params.bias_psd_m2_s = cfg.clock_bias_rw_sigma_m * cfg.clock_bias_rw_sigma_m;
    clock_params.drift_psd_m2_s3 =
        cfg.clock_drift_rw_sigma_mps * cfg.clock_drift_rw_sigma_mps;
    clock_params.reset_threshold_m = cfg.clock_reset_threshold_m;
    clock_params.reset_bias_sigma_m = cfg.clock_reset_sigma_m;

    const Eigen::Index clock_dim = static_cast<Eigen::Index>(cfg.num_systems + 1);
    last_clock = gtsam::Vector::Zero(clock_dim);
    last_pose_clock_cov = Eigen::MatrixXd::Zero(6 + clock_dim, 6 + clock_dim);
#endif
  }
};

BatchFixedLagFusionEngine::BatchFixedLagFusionEngine(FusionConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}

BatchFixedLagFusionEngine::~BatchFixedLagFusionEngine() = default;

BatchFixedLagFusionEngine::BatchFixedLagFusionEngine(BatchFixedLagFusionEngine&&) noexcept =
    default;
BatchFixedLagFusionEngine& BatchFixedLagFusionEngine::operator=(
    BatchFixedLagFusionEngine&&) noexcept = default;

void BatchFixedLagFusionEngine::addImu(const ImuMeasurement& imu) {
  impl_->pending_imu.push_back(imu);
  impl_->last_gyro_body = imu.gyro_radps;
  impl_->last_imu_time_s = imu.timestamp_s;
  impl_->has_imu_time = true;
}

void BatchFixedLagFusionEngine::resetClockPrior(double bias_sigma_m) {
  impl_->force_next_clock_reset = true;
  impl_->forced_clock_reset_sigma_m = std::max(bias_sigma_m, 1.0);
}

void BatchFixedLagFusionEngine::freezeBiasDuringAlert(bool active) {
  impl_->bias_frozen = active;
}

Eigen::MatrixXd BatchFixedLagFusionEngine::jointPoseClockCovariance() const {
#ifdef FGO_HAS_GTSAM
  return impl_->last_pose_clock_cov;
#else
  return Eigen::MatrixXd();
#endif
}

bool BatchFixedLagFusionEngine::isGtsamEnabled() const noexcept {
#ifdef FGO_HAS_GTSAM
  return true;
#else
  return false;
#endif
}

const FusionConfig& BatchFixedLagFusionEngine::config() const noexcept { return impl_->cfg; }

std::uint64_t BatchFixedLagFusionEngine::epochCount() const noexcept { return impl_->epoch_count; }

bool BatchFixedLagFusionEngine::lastClockResetDetected() const noexcept {
  return impl_->last_clock_reset;
}

bool BatchFixedLagFusionEngine::biasFrozen() const noexcept { return impl_->bias_frozen; }

FusionEstimate BatchFixedLagFusionEngine::addGnssEpoch(const GnssEpochInput& epoch) {
  FusionEstimate est;
  est.timestamp_s = epoch.timestamp_s;

#ifndef FGO_HAS_GTSAM
  (void)epoch;
  return est;
#else
  const Eigen::Index num_sys = static_cast<Eigen::Index>(impl_->cfg.num_systems);
  const Eigen::Index clock_dim = num_sys + 1;
  const std::uint64_t idx = impl_->epoch_count;

  double median_delta_pr = 0.0;
  bool clock_reset = false;
  if (impl_->initialized) {
    clock_reset = detectClockReset(impl_->prev_obs, epoch.obs, impl_->cfg.clock_reset_threshold_m,
                                   &median_delta_pr);
  }
  if (impl_->force_next_clock_reset) {
    clock_reset = true;
  }
  impl_->last_clock_reset = clock_reset;
  est.clock_reset_detected = clock_reset;
  est.median_delta_pr_m = median_delta_pr;

  const gtsam::Key x_k = poseKey(idx);
  const gtsam::Key v_k = velKey(idx);
  const gtsam::Key b_k = biasKey(idx);
  const gtsam::Key c_k = clockKey(idx);

  gtsam::NonlinearFactorGraph new_factors;
  gtsam::Values new_values;
  gtsam::FixedLagSmoother::KeyTimestampMap new_timestamps;

  new_timestamps[x_k] = epoch.timestamp_s;
  new_timestamps[v_k] = epoch.timestamp_s;
  new_timestamps[b_k] = epoch.timestamp_s;
  new_timestamps[c_k] = epoch.timestamp_s;

  // Initial guess for this keyframe.
  gtsam::Pose3 init_pose;
  gtsam::Vector3 init_vel = gtsam::Vector3::Zero();
  gtsam::imuBias::ConstantBias init_bias;
  gtsam::Vector init_clock = gtsam::Vector::Zero(clock_dim);

  if (!impl_->initialized) {
    if (epoch.has_initial_guess) {
      const Eigen::Quaterniond q = epoch.init_quat_body_to_enu.normalized();
      init_pose = gtsam::Pose3(gtsam::Rot3(q.toRotationMatrix()), epoch.init_pos_enu_m);
      init_vel = epoch.init_vel_enu_mps;
    } else {
      init_pose = gtsam::Pose3();
    }
    if (epoch.init_clock_state.size() == clock_dim) {
      init_clock = epoch.init_clock_state;
    } else {
      // Pre-initialize each constellation clock bias from median pseudorange residual
      // so LM converges quickly even for large (±1–5 ms) u-blox receiver clock offsets.
      const Eigen::Vector3d p_ant0 = antennaPositionEcef(
          impl_->cfg.origin_ecef_m, impl_->R_enu_to_ecef, init_pose.rotation().matrix(),
          init_pose.translation(), impl_->cfg.lever_arm_body_m);
      for (Eigen::Index sys = 0; sys < num_sys; ++sys) {
        std::vector<double> biases;
        for (const auto& obs : epoch.obs) {
          if (obs.excluded || !std::isfinite(obs.pseudorange_m) ||
              static_cast<Eigen::Index>(obs.key.sys) != sys) {
            continue;
          }
          const Eigen::Vector3d sat_pos =
              impl_->cfg.sat_pos_is_sagnac
                  ? obs.sat_pos_ecef_m
                  : sagnacRotate(obs.sat_pos_ecef_m,
                                 (obs.sat_pos_ecef_m - p_ant0).norm() / kSpeedOfLight);
          const double geom = (sat_pos - p_ant0).norm();
          biases.push_back(obs.pseudorange_m - geom + obs.sat_clock_bias_m - obs.iono_m -
                           obs.tropo_m);
        }
        if (!biases.empty()) {
          std::sort(biases.begin(), biases.end());
          const std::size_t mid = biases.size() / 2U;
          init_clock(sys) =
              (biases.size() % 2U == 1U) ? biases[mid] : 0.5 * (biases[mid - 1U] + biases[mid]);
        }
      }
    }

    // Prior factors anchoring epoch 0 (pure L2 Gaussian).
    Eigen::Matrix<double, 6, 1> pose_sigmas;
    pose_sigmas << impl_->cfg.init_rot_sigma_rad, impl_->cfg.init_rot_sigma_rad,
        impl_->cfg.init_rot_sigma_rad, impl_->cfg.init_pos_sigma_m, impl_->cfg.init_pos_sigma_m,
        impl_->cfg.init_pos_sigma_m;
    new_factors.emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(
        x_k, init_pose, gtsam::noiseModel::Diagonal::Sigmas(pose_sigmas));
    new_factors.emplace_shared<gtsam::PriorFactor<gtsam::Vector3>>(
        v_k, init_vel, gtsam::noiseModel::Isotropic::Sigma(3, impl_->cfg.init_vel_sigma_mps));

    Eigen::Matrix<double, 6, 1> bias_sigmas;
    bias_sigmas << impl_->cfg.init_accel_bias_sigma, impl_->cfg.init_accel_bias_sigma,
        impl_->cfg.init_accel_bias_sigma, impl_->cfg.init_gyro_bias_sigma,
        impl_->cfg.init_gyro_bias_sigma, impl_->cfg.init_gyro_bias_sigma;
    new_factors.emplace_shared<gtsam::PriorFactor<gtsam::imuBias::ConstantBias>>(
        b_k, init_bias, gtsam::noiseModel::Diagonal::Sigmas(bias_sigmas));

    Eigen::VectorXd clock_sigmas(clock_dim);
    clock_sigmas.head(num_sys).setConstant(impl_->cfg.init_clock_bias_sigma_m);
    clock_sigmas(num_sys) = impl_->cfg.init_clock_drift_sigma_mps;
    new_factors.emplace_shared<gtsam::PriorFactor<gtsam::Vector>>(
        c_k, init_clock, gtsam::noiseModel::Diagonal::Sigmas(clock_sigmas));
  } else {
    const std::uint64_t prev_idx = idx - 1;
    const double dt_epoch = std::max(epoch.timestamp_s - impl_->last_epoch_time_s, 1.0e-3);

    // Build preintegrated IMU measurements spanning (last_epoch_time_s, epoch.timestamp_s].
    gtsam::PreintegratedImuMeasurements pim(impl_->preint_params, impl_->last_bias);
    double integrated_dt = 0.0;
    double prev_t = impl_->last_epoch_time_s;
    const ImuMeasurement* last_used_imu = nullptr;
    std::vector<ImuMeasurement> remaining_imu;
    for (const auto& s : impl_->pending_imu) {
      if (s.timestamp_s <= impl_->last_epoch_time_s) {
        continue;
      }
      if (s.timestamp_s <= epoch.timestamp_s) {
        const double dt = s.timestamp_s - prev_t;
        if (dt > 0.0) {
          pim.integrateMeasurement(s.accel_mps2, s.gyro_radps, dt);
          integrated_dt += dt;
          prev_t = s.timestamp_s;
          last_used_imu = &s;
        }
        impl_->last_gyro_body = s.gyro_radps;
      } else {
        remaining_imu.push_back(s);
      }
    }
    // Hold the last in-interval IMU sample across any trailing sub-sample gap to epoch.timestamp_s.
    if (last_used_imu != nullptr && (epoch.timestamp_s - prev_t) > 1.0e-6) {
      const double tail_dt = epoch.timestamp_s - prev_t;
      pim.integrateMeasurement(last_used_imu->accel_mps2, last_used_imu->gyro_radps, tail_dt);
      integrated_dt += tail_dt;
    }
    impl_->pending_imu = std::move(remaining_imu);

    if (impl_->cfg.use_imu && integrated_dt > 0.0) {
      const gtsam::NavState prev_nav(impl_->last_pose, impl_->last_vel);
      const gtsam::NavState pred_nav = pim.predict(prev_nav, impl_->last_bias);
      init_pose = pred_nav.pose();
      init_vel = pred_nav.velocity();
      init_bias = impl_->last_bias;

      // Locked topology (SPEC.md §2.3 / D3):
      // gtsam::ImuFactor + explicit BetweenFactor<ConstantBias> (never CombinedImuFactor).
      const gtsam::imuBias::ConstantBias* anchor_ptr =
          impl_->bias_frozen ? &impl_->last_clean_bias : nullptr;
      addImuAndBiasFactors(new_factors, poseKey(prev_idx), velKey(prev_idx), x_k, v_k,
                           biasKey(prev_idx), b_k, pim, impl_->bias_rw_cfg, dt_epoch,
                           impl_->bias_frozen, anchor_ptr);
    } else {
      // Constant-velocity fallback when IMU samples are absent between epochs.
      init_pose = epoch.has_initial_guess
                      ? gtsam::Pose3(
                            gtsam::Rot3(epoch.init_quat_body_to_enu.normalized().toRotationMatrix()),
                            epoch.init_pos_enu_m)
                      : gtsam::Pose3(impl_->last_pose.rotation(),
                                     impl_->last_pose.translation() + impl_->last_vel * dt_epoch);
      init_vel = epoch.has_initial_guess ? epoch.init_vel_enu_mps : impl_->last_vel;
      init_bias = impl_->last_bias;

      Eigen::Matrix<double, 6, 1> rw_pose;
      rw_pose << 0.5 * std::sqrt(dt_epoch), 0.5 * std::sqrt(dt_epoch), 0.5 * std::sqrt(dt_epoch),
          5.0 * dt_epoch, 5.0 * dt_epoch, 5.0 * dt_epoch;
      new_factors.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
          poseKey(prev_idx), x_k, gtsam::Pose3(), gtsam::noiseModel::Diagonal::Sigmas(rw_pose));
      new_factors.emplace_shared<gtsam::BetweenFactor<gtsam::Vector3>>(
          velKey(prev_idx), v_k, gtsam::Vector3::Zero(),
          gtsam::noiseModel::Isotropic::Sigma(3, 2.0 * std::sqrt(dt_epoch)));
      const auto b_noise = makeBiasRandomWalkNoise(impl_->bias_rw_cfg, dt_epoch, impl_->bias_frozen);
      new_factors.emplace_shared<gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>>(
          biasKey(prev_idx), b_k, gtsam::imuBias::ConstantBias(), b_noise);
    }

    // Clock process model c_{k+1} = F c_k + w with u-blox ±1 ms reset inflation (SPEC.md §2.4).
    const Eigen::MatrixXd F_clk = clockTransitionMatrix(num_sys, dt_epoch);
    init_clock = F_clk * impl_->last_clock;
    if (clock_reset && std::abs(median_delta_pr) > impl_->cfg.clock_reset_threshold_m) {
      init_clock.head(num_sys).array() += median_delta_pr;
    }

    ClockProcessParams step_params = impl_->clock_params;
    if (impl_->force_next_clock_reset) {
      step_params.reset_bias_sigma_m = impl_->forced_clock_reset_sigma_m;
    }
    const Eigen::MatrixXd Q_clk =
        clockProcessCovariance(num_sys, dt_epoch, step_params, clock_reset);
    const auto clk_noise = gtsam::noiseModel::Gaussian::Covariance(Q_clk);
    new_factors.emplace_shared<ClockBetweenFactor>(clockKey(prev_idx), c_k, dt_epoch, clk_noise);
    impl_->force_next_clock_reset = false;
  }

  // Approximate antenna ECEF position for Sagnac transit time.
  const Eigen::Vector3d p_ant_approx =
      antennaPositionEcef(impl_->cfg.origin_ecef_m, impl_->R_enu_to_ecef,
                          init_pose.rotation().matrix(), init_pose.translation(),
                          impl_->cfg.lever_arm_body_m);
  const Eigen::Vector3d omega_meas =
      epoch.has_gyro_sample ? epoch.gyro_body_radps : impl_->last_gyro_body;

  // Insert strictly L2 Gaussian pseudorange and Doppler factors (M0_l2 baseline).
  std::size_t n_pr = 0;
  std::size_t n_dop = 0;
  for (const auto& obs : epoch.obs) {
    if (obs.excluded || !std::isfinite(obs.pseudorange_m)) {
      continue;
    }
    const Eigen::Index sys_idx = static_cast<Eigen::Index>(obs.key.sys);
    if (sys_idx < 0 || sys_idx >= num_sys) {
      continue;
    }
    const Eigen::Vector3d sat_pos_sagnac =
        impl_->cfg.sat_pos_is_sagnac
            ? obs.sat_pos_ecef_m
            : sagnacRotate(obs.sat_pos_ecef_m,
                           (obs.sat_pos_ecef_m - p_ant_approx).norm() / kSpeedOfLight);

    PseudorangeModel pr_model;
    pr_model.origin_ecef_m = impl_->cfg.origin_ecef_m;
    pr_model.R_enu_to_ecef = impl_->R_enu_to_ecef;
    pr_model.lever_arm_body_m = impl_->cfg.lever_arm_body_m;
    pr_model.sat_pos_sagnac_ecef_m = sat_pos_sagnac;
    pr_model.measured_pr_m = obs.pseudorange_m;
    pr_model.sat_clock_bias_m = obs.sat_clock_bias_m;
    pr_model.iono_delay_m = obs.iono_m;
    pr_model.tropo_delay_m = obs.tropo_m;
    pr_model.sys_idx = sys_idx;
    pr_model.clock_dim = clock_dim;

    const double sigma_pr = std::max(obs.sigma_pr_m, 0.1);
    const auto pr_noise = gtsam::noiseModel::Isotropic::Sigma(1, sigma_pr);
    new_factors.emplace_shared<PseudorangeFactor>(x_k, c_k, pr_model, pr_noise);
    ++n_pr;

    if (impl_->cfg.use_doppler && obs.has_range_rate && std::isfinite(obs.range_rate_mps)) {
      DopplerModel dop_model;
      dop_model.origin_ecef_m = impl_->cfg.origin_ecef_m;
      dop_model.R_enu_to_ecef = impl_->R_enu_to_ecef;
      dop_model.lever_arm_body_m = impl_->cfg.lever_arm_body_m;
      dop_model.sat_pos_sagnac_ecef_m = sat_pos_sagnac;
      dop_model.sat_vel_ecef_mps = obs.sat_vel_ecef_mps;
      dop_model.omega_meas_body_radps = omega_meas;
      dop_model.measured_range_rate_mps = obs.range_rate_mps;
      dop_model.sat_clock_drift_mps = obs.sat_clock_drift_mps;
      dop_model.clock_dim = clock_dim;

      const double sigma_rr = std::max(obs.sigma_rr_mps, 0.02);
      const auto dop_noise = gtsam::noiseModel::Isotropic::Sigma(1, sigma_rr);
      new_factors.emplace_shared<DopplerFactor>(x_k, v_k, b_k, c_k, dop_model, dop_noise);
      ++n_dop;
    }
  }

  new_values.insert(x_k, init_pose);
  new_values.insert(v_k, init_vel);
  new_values.insert(b_k, init_bias);
  new_values.insert(c_k, init_clock);

  // Drop stale IMU samples before initialization epoch.
  if (!impl_->initialized) {
    impl_->pending_imu.clear();
  }

  impl_->smoother->update(new_factors, new_values, new_timestamps);
  const gtsam::Values result = impl_->smoother->calculateEstimate();

  impl_->last_pose = result.at<gtsam::Pose3>(x_k);
  impl_->last_vel = result.at<gtsam::Vector3>(v_k);
  impl_->last_bias = result.at<gtsam::imuBias::ConstantBias>(b_k);
  impl_->last_clock = result.at<gtsam::Vector>(c_k);
  if (!impl_->bias_frozen) {
    impl_->last_clean_bias = impl_->last_bias;
  }

  // Extract joint (Pose3, Clock) marginal covariance over the active 10 s batch window.
  if (impl_->cfg.compute_marginal_covariance) {
    try {
      const gtsam::Marginals marginals(impl_->smoother->getFactors(), result);
      const gtsam::KeyVector keys{x_k, c_k};
      impl_->last_pose_clock_cov = marginals.jointMarginalCovariance(keys).fullMatrix();
      impl_->last_pose_clock_cov =
          0.5 * (impl_->last_pose_clock_cov + impl_->last_pose_clock_cov.transpose());
    } catch (...) {
      // Leave previous covariance intact if window is temporarily underdetermined.
    }
  }

  impl_->prev_obs = epoch.obs;
  impl_->last_epoch_time_s = epoch.timestamp_s;
  impl_->initialized = true;
  impl_->epoch_count = idx + 1;

  est.valid = true;
  est.epoch_index = idx;
  est.pos_enu_m = impl_->last_pose.translation();
  est.quat_body_to_enu = Eigen::Quaterniond(impl_->last_pose.rotation().matrix()).normalized();
  est.vel_enu_mps = impl_->last_vel;
  est.accel_bias = impl_->last_bias.accelerometer();
  est.gyro_bias = impl_->last_bias.gyroscope();
  est.clock_state = impl_->last_clock;
  est.num_pr_factors = n_pr;
  est.num_doppler_factors = n_dop;
  est.pose_clock_cov = impl_->last_pose_clock_cov;
  return est;
#endif
}

}  // namespace fgo
