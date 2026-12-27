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
#include <map>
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
#include <gtsam/linear/LossFunctions.h>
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

inline std::uint32_t packSatKey(const SatKey& k) {
  return (static_cast<std::uint32_t>(k.sys) << 16U) |
         (static_cast<std::uint32_t>(k.prn) << 8U) |
         static_cast<std::uint32_t>(k.signal);
}

inline double computeMedian(std::vector<double> vals) {
  if (vals.empty()) return 0.0;
  std::sort(vals.begin(), vals.end());
  const std::size_t n = vals.size();
  return (n % 2U == 1U) ? vals[n / 2U] : 0.5 * (vals[n / 2U - 1U] + vals[n / 2U]);
}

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
  std::map<std::uint32_t, int> sat_lock_counts;
  OnnxUncertaintyModel hybrid_model;
  // Causal pure-GNSS WLS position/velocity tracker for M3_hybrid online feature parity
  // with features.py::_causal_wls_update (immune to IMU drift feedback loops, zero GT).
  bool has_wls_prior{false};
  Eigen::Vector3d wls_pos_ecef{Eigen::Vector3d::Zero()};
  Eigen::Vector3d wls_vel_ecef{Eigen::Vector3d::Zero()};
  double wls_last_time_s{0.0};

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
    if (cfg.variant == FusionVariant::M3_hybrid && !cfg.hybrid.model_path.empty()) {
      hybrid_model.loadOnnxFile(cfg.hybrid.model_path);
    }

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

bool BatchFixedLagFusionEngine::isHybridModelLoaded() const noexcept {
  return impl_->hybrid_model.isLoaded();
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

    // Optional LiDAR SE(3) relative-pose factor with Hessian degeneracy gate (M03.3).
    // When lidar_enabled == false, zero factors are added (bit-identical I8).
    if (impl_->cfg.lidar_enabled && epoch.lidar_delta.valid) {
      const double lam = epoch.lidar_delta.lambda_min;
      est.lidar_min_eig = lam;
      if (!std::isfinite(lam) || lam < impl_->cfg.lidar_degen_threshold) {
        est.lidar_degenerate = true;
        est.lidar_used = false;
      } else {
        const double st = std::max(epoch.lidar_delta.sigma_trans_m > 0.0
                                       ? epoch.lidar_delta.sigma_trans_m
                                       : impl_->cfg.lidar_default_trans_sigma_m,
                                   1.0e-4);
        const double sr = std::max(epoch.lidar_delta.sigma_rot_rad > 0.0
                                       ? epoch.lidar_delta.sigma_rot_rad
                                       : impl_->cfg.lidar_default_rot_sigma_rad,
                                   1.0e-4);
        Eigen::Matrix<double, 6, 1> lidar_sigmas;
        lidar_sigmas << sr, sr, sr, st, st, st;
        const gtsam::Pose3 delta_pose(
            gtsam::Rot3(epoch.lidar_delta.delta_q.normalized().toRotationMatrix()),
            epoch.lidar_delta.delta_t_m);
        new_factors.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
            poseKey(prev_idx), x_k, delta_pose, gtsam::noiseModel::Diagonal::Sigmas(lidar_sigmas));
        est.lidar_used = true;
        est.lidar_degenerate = false;
      }
    }
  }

  // Approximate antenna ECEF position for Sagnac transit time.
  const Eigen::Vector3d p_ant_approx =
      antennaPositionEcef(impl_->cfg.origin_ecef_m, impl_->R_enu_to_ecef,
                          init_pose.rotation().matrix(), init_pose.translation(),
                          impl_->cfg.lever_arm_body_m);
  const Eigen::Vector3d omega_meas =
      epoch.has_gyro_sample ? epoch.gyro_body_radps : impl_->last_gyro_body;

  // Prepare candidate GNSS pseudorange & Doppler observation models for this epoch.
  struct PreparedGnssObs {
    PseudorangeModel pr_model;
    double sigma_pr{2.0};
    double sigma_floor{1.0};
    double p_fault{1.0e-5};
    double el_rad{0.0};
    float cn0_dbhz{0.0F};
    int lock_count{1};
    int sys_id{0};
    bool has_doppler{false};
    DopplerModel dop_model;
    double sigma_rr{0.2};
  };

  std::map<std::uint32_t, int> curr_lock_counts;
  std::vector<PreparedGnssObs> prepared;
  prepared.reserve(epoch.obs.size());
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

    const std::uint32_t sk = packSatKey(obs.key);
    const auto prev_it = impl_->sat_lock_counts.find(sk);
    const int lock = (prev_it != impl_->sat_lock_counts.end()) ? std::min(prev_it->second + 1, 60) : 1;
    curr_lock_counts[sk] = lock;

    PreparedGnssObs item;
    item.pr_model.origin_ecef_m = impl_->cfg.origin_ecef_m;
    item.pr_model.R_enu_to_ecef = impl_->R_enu_to_ecef;
    item.pr_model.lever_arm_body_m = impl_->cfg.lever_arm_body_m;
    item.pr_model.sat_pos_sagnac_ecef_m = sat_pos_sagnac;
    item.pr_model.measured_pr_m = obs.pseudorange_m;
    item.pr_model.sat_clock_bias_m = obs.sat_clock_bias_m;
    item.pr_model.iono_delay_m = obs.iono_m;
    item.pr_model.tropo_delay_m = obs.tropo_m;
    item.pr_model.sys_idx = sys_idx;
    item.pr_model.clock_dim = clock_dim;
    item.el_rad = static_cast<double>(obs.elevation_rad);
    item.cn0_dbhz = obs.cn0_dbhz;
    item.lock_count = lock;
    item.sigma_floor = elevationSigmaFloor(item.el_rad, impl_->cfg.hybrid.clamp);
    item.sigma_pr = std::max(obs.sigma_pr_m, 0.1);
    item.p_fault = impl_->cfg.araim.p_sat_default;
    item.sys_id = static_cast<int>(sys_idx);

    if (impl_->cfg.use_doppler && obs.has_range_rate && std::isfinite(obs.range_rate_mps)) {
      item.has_doppler = true;
      item.dop_model.origin_ecef_m = impl_->cfg.origin_ecef_m;
      item.dop_model.R_enu_to_ecef = impl_->R_enu_to_ecef;
      item.dop_model.lever_arm_body_m = impl_->cfg.lever_arm_body_m;
      item.dop_model.sat_pos_sagnac_ecef_m = sat_pos_sagnac;
      item.dop_model.sat_vel_ecef_mps = obs.sat_vel_ecef_mps;
      item.dop_model.omega_meas_body_radps = omega_meas;
      item.dop_model.measured_range_rate_mps = obs.range_rate_mps;
      item.dop_model.sat_clock_drift_mps = obs.sat_clock_drift_mps;
      item.dop_model.clock_dim = clock_dim;
      item.sigma_rr = std::max(obs.sigma_rr_mps, 0.02);
    }
    prepared.push_back(std::move(item));
  }

  // M3_hybrid online 10-feature extraction & monotone-clamped ONNX prediction (I3).
  if (impl_->cfg.variant == FusionVariant::M3_hybrid && !prepared.empty()) {
    constexpr double kPi = 3.14159265358979323846;
    constexpr double kMinElRad = 5.0 * kPi / 180.0;
    const std::size_t n_obs = prepared.size();

    // Causal pure-GNSS prior position/velocity matching features.py::_causal_wls_update
    // (prevents IMU-drift feedback loops into pr_prior_innov_m while remaining 100% causal).
    Eigen::Vector3d p_feat_ecef = p_ant_approx;
    Eigen::Vector3d v_feat_ecef = impl_->R_enu_to_ecef * init_vel;
    if (impl_->has_wls_prior) {
      const double dt_wls = std::clamp(epoch.timestamp_s - impl_->wls_last_time_s, 0.0, 5.0);
      p_feat_ecef = impl_->wls_pos_ecef + impl_->wls_vel_ecef * dt_wls;
      v_feat_ecef = impl_->wls_vel_ecef;
    } else {
      impl_->wls_pos_ecef = p_ant_approx;
      impl_->wls_vel_ecef = v_feat_ecef;
      impl_->wls_last_time_s = epoch.timestamp_s;
      impl_->has_wls_prior = true;
    }

    // Per-constellation prior pseudorange residuals (clock-bias & 1 ms jump invariant).
    std::vector<double> raw_pr(n_obs, 0.0);
    std::map<int, std::vector<double>> raw_pr_by_sys;
    for (std::size_t i = 0; i < n_obs; ++i) {
      const auto& pm = prepared[i].pr_model;
      const double geom = (pm.sat_pos_sagnac_ecef_m - p_feat_ecef).norm();
      raw_pr[i] = pm.measured_pr_m - (geom - pm.sat_clock_bias_m + pm.iono_delay_m + pm.tropo_delay_m);
      raw_pr_by_sys[prepared[i].sys_id].push_back(raw_pr[i]);
    }
    std::map<int, double> med_pr_by_sys;
    for (const auto& kv : raw_pr_by_sys) {
      med_pr_by_sys[kv.first] = computeMedian(kv.second);
    }

    // Per-epoch prior Doppler residuals (clock-drift invariant).
    std::vector<double> raw_dop(n_obs, 0.0);
    std::vector<double> raw_dop_valid;
    for (std::size_t i = 0; i < n_obs; ++i) {
      if (!prepared[i].has_doppler) continue;
      const auto& dm = prepared[i].dop_model;
      const Eigen::Vector3d diff = dm.sat_pos_sagnac_ecef_m - p_feat_ecef;
      const double rng = diff.norm();
      if (rng > 1.0e-6) {
        const Eigen::Vector3d u = diff / rng;
        const double srr = sagnacRangeRateMps(dm.sat_pos_sagnac_ecef_m, dm.sat_vel_ecef_mps,
                                              p_feat_ecef, v_feat_ecef);
        raw_dop[i] = dm.measured_range_rate_mps -
                     (u.dot(dm.sat_vel_ecef_mps - v_feat_ecef) + srr - dm.sat_clock_drift_mps);
        raw_dop_valid.push_back(raw_dop[i]);
      }
    }
    const double med_dop = computeMedian(raw_dop_valid);

    Eigen::MatrixXf feat(static_cast<Eigen::Index>(n_obs), kHybridFeatureDim);
    std::vector<double> el_rads(n_obs, 0.0);
    for (std::size_t i = 0; i < n_obs; ++i) {
      const auto& p = prepared[i];
      el_rads[i] = p.el_rad;
      const double el_deg = std::clamp(p.el_rad * 180.0 / kPi, 0.0, 90.0);
      const double sin_el = std::sin(std::clamp(p.el_rad, kMinElRad, 0.5 * kPi));
      const double cn0_tilde =
          std::clamp(static_cast<double>(p.cn0_dbhz) - impl_->cfg.hybrid.cn0_p95_open_sky_dbhz,
                     -40.0, 20.0);
      const double pr_innov = std::clamp(raw_pr[i] - med_pr_by_sys[p.sys_id], -200.0, 200.0);
      const double dop_innov =
          p.has_doppler ? std::clamp(raw_dop[i] - med_dop, -50.0, 50.0) : 0.0;

      const Eigen::Index r = static_cast<Eigen::Index>(i);
      feat(r, 0) = static_cast<float>(el_deg);
      feat(r, 1) = static_cast<float>(sin_el);
      feat(r, 2) = static_cast<float>(cn0_tilde);
      feat(r, 3) = static_cast<float>(pr_innov);
      feat(r, 4) = static_cast<float>(std::abs(pr_innov));
      feat(r, 5) = static_cast<float>(dop_innov);
      feat(r, 6) = static_cast<float>(std::abs(dop_innov));
      feat(r, 7) = static_cast<float>(std::clamp(p.lock_count, 1, 60));
      feat(r, 8) = static_cast<float>(p.sys_id);
      feat(r, 9) = static_cast<float>(n_obs);
    }

    if (impl_->hybrid_model.isLoaded()) {
      const auto preds =
          impl_->hybrid_model.predictClampedBatch(feat, el_rads, impl_->cfg.hybrid);
      for (std::size_t i = 0; i < n_obs; ++i) {
        prepared[i].sigma_pr = preds[i].sigma_pr_m;
        prepared[i].p_fault = preds[i].p_fault;
        prepared[i].sigma_floor = preds[i].sigma_floor_m;
        // Monotone co-inflation of Doppler noise on NLOS/faulted satellites (pure L2, D2).
        const double infl =
            std::max(1.0, prepared[i].sigma_pr / std::max(prepared[i].sigma_floor, 0.1));
        prepared[i].sigma_rr = std::min(prepared[i].sigma_rr * infl, 50.0);
      }
    } else {
      for (std::size_t i = 0; i < n_obs; ++i) {
        const auto c = clampMlPrediction(prepared[i].sigma_pr, impl_->cfg.hybrid.clamp.p_fault_min,
                                         prepared[i].el_rad, impl_->cfg.hybrid.clamp);
        prepared[i].sigma_pr = c.sigma_pr_m;
        prepared[i].p_fault = c.p_fault;
        prepared[i].sigma_floor = c.sigma_floor_m;
      }
    }

    // Update causal Huber-WLS position & velocity tracker (purely GNSS, for next epoch features).
    if (n_obs >= 4) {
      Eigen::Vector3d p_cur = p_feat_ecef;
      std::map<int, int> sys_to_col;
      for (const auto& p : prepared) {
        if (sys_to_col.find(p.sys_id) == sys_to_col.end()) {
          const int col = static_cast<int>(sys_to_col.size());
          sys_to_col[p.sys_id] = col;
        }
      }
      const int n_s = static_cast<int>(sys_to_col.size());
      const int dim = 3 + n_s;
      Eigen::VectorXd clk = Eigen::VectorXd::Zero(n_s);
      for (const auto& kv : sys_to_col) clk(kv.second) = med_pr_by_sys[kv.first];
      for (int iter = 0; iter < 5; ++iter) {
        Eigen::MatrixXd A = Eigen::MatrixXd::Zero(dim, dim);
        Eigen::VectorXd b = Eigen::VectorXd::Zero(dim);
        A.topLeftCorner<3, 3>() = Eigen::Matrix3d::Identity() * (1.0 / (25.0 * 25.0));
        b.head<3>() = (1.0 / (25.0 * 25.0)) * (p_feat_ecef - p_cur);
        for (std::size_t i = 0; i < n_obs; ++i) {
          const auto& pm = prepared[i].pr_model;
          const Eigen::Vector3d diff = pm.sat_pos_sagnac_ecef_m - p_cur;
          const double rng = diff.norm();
          if (rng < 1.0e-6) continue;
          const int sc = sys_to_col[prepared[i].sys_id];
          const double res = pm.measured_pr_m -
                             (rng + clk(sc) - pm.sat_clock_bias_m + pm.iono_delay_m + pm.tropo_delay_m);
          const double sf = std::max(prepared[i].sigma_floor, 0.5);
          const double ar = std::abs(res);
          const double hub = (ar > 5.0 * sf) ? (5.0 * sf / ar) : 1.0;
          const double w = hub / (sf * sf);
          Eigen::VectorXd h = Eigen::VectorXd::Zero(dim);
          h.head<3>() = -diff / rng;
          h(3 + sc) = 1.0;
          A.noalias() += w * (h * h.transpose());
          b.noalias() += w * res * h;
        }
        const Eigen::VectorXd dx = A.ldlt().solve(b);
        if (!dx.allFinite()) break;
        const double step = dx.head<3>().norm();
        if (step > 50.0) {
          p_cur += dx.head<3>() * (50.0 / step);
        } else {
          p_cur += dx.head<3>();
        }
        clk += dx.tail(n_s);
        if (step < 1.0e-3) break;
      }
      if ((p_cur - p_feat_ecef).norm() < 200.0) {
        impl_->wls_pos_ecef = p_cur;
      }
      if (raw_dop_valid.size() >= 4) {
        Eigen::Matrix4d Ad = Eigen::Matrix4d::Zero();
        Eigen::Vector4d bd = Eigen::Vector4d::Zero();
        Ad.topLeftCorner<3, 3>() = Eigen::Matrix3d::Identity() * 0.04;
        bd.head<3>() = 0.04 * impl_->wls_vel_ecef;
        for (std::size_t i = 0; i < n_obs; ++i) {
          if (!prepared[i].has_doppler) continue;
          const auto& dm = prepared[i].dop_model;
          const Eigen::Vector3d diff = dm.sat_pos_sagnac_ecef_m - impl_->wls_pos_ecef;
          const double rng = diff.norm();
          if (rng < 1.0e-6) continue;
          const Eigen::Vector3d u = diff / rng;
          const double srr = sagnacRangeRateMps(dm.sat_pos_sagnac_ecef_m, dm.sat_vel_ecef_mps,
                                                impl_->wls_pos_ecef, impl_->wls_vel_ecef);
          const double y = dm.measured_range_rate_mps - (u.dot(dm.sat_vel_ecef_mps) + srr - dm.sat_clock_drift_mps);
          Eigen::Vector4d h;
          h.head<3>() = -u;
          h(3) = 1.0;
          Ad.noalias() += h * h.transpose();
          bd.noalias() += y * h;
        }
        const Eigen::Vector4d vd = Ad.ldlt().solve(bd);
        if (vd.allFinite() && vd.head<3>().norm() < 60.0) {
          impl_->wls_vel_ecef = vd.head<3>();
        }
      }
      impl_->wls_last_time_s = epoch.timestamp_s;
    }
  }

  auto appendGnssFactors = [&](gtsam::NonlinearFactorGraph& graph,
                               const std::vector<bool>& fde_excluded, bool use_robust,
                               std::vector<std::size_t>& active_indices, std::size_t& out_pr,
                               std::size_t& out_dop) {
    active_indices.clear();
    out_pr = 0;
    out_dop = 0;
    const double k_pr = std::max(impl_->cfg.robust_cauchy_k, 1.0e-3);
    const double k_dop = std::max(impl_->cfg.robust_doppler_k, 1.0e-3);
    for (std::size_t i = 0; i < prepared.size(); ++i) {
      if (!fde_excluded.empty() && fde_excluded[i]) {
        continue;
      }
      const auto& p = prepared[i];
      gtsam::SharedNoiseModel pr_noise = gtsam::noiseModel::Isotropic::Sigma(1, p.sigma_pr);
      if (use_robust) {
        pr_noise = gtsam::noiseModel::Robust::Create(
            gtsam::noiseModel::mEstimator::Cauchy::Create(k_pr), pr_noise);
      }
      graph.emplace_shared<PseudorangeFactor>(x_k, c_k, p.pr_model, pr_noise);
      active_indices.push_back(i);
      ++out_pr;

      if (p.has_doppler) {
        gtsam::SharedNoiseModel dop_noise = gtsam::noiseModel::Isotropic::Sigma(1, p.sigma_rr);
        if (use_robust) {
          dop_noise = gtsam::noiseModel::Robust::Create(
              gtsam::noiseModel::mEstimator::Cauchy::Create(k_dop), dop_noise);
        }
        graph.emplace_shared<DopplerFactor>(x_k, v_k, b_k, c_k, p.dop_model, dop_noise);
        ++out_dop;
      }
    }
  };

  new_values.insert(x_k, init_pose);
  new_values.insert(v_k, init_vel);
  new_values.insert(b_k, init_bias);
  new_values.insert(c_k, init_clock);

  // Drop stale IMU samples before initialization epoch.
  if (!impl_->initialized) {
    impl_->pending_imu.clear();
  }

  std::size_t n_pr = 0;
  std::size_t n_dop = 0;
  std::size_t num_excluded_fde = 0;
  AraimResult araim_res{};
  double hpl_floor_m = 0.0;
  double vpl_floor_m = 0.0;
  double mean_sigma_pr_m = 0.0;
  double max_p_fault = 0.0;
  bool epoch_alert = false;

  const bool is_hybrid = (impl_->cfg.variant == FusionVariant::M3_hybrid);
  if (impl_->cfg.variant == FusionVariant::M2_araim || is_hybrid) {
    // M2_araim & M3_hybrid (SPEC.md §3–5 / D2): STRICTLY pure L2 Gaussian inside GTSAM,
    // iterative hard FDE exclusion on clean smoother snapshots, Woodbury SS-FDE,
    // radial ARAIM PL, monotone floor guard (I3), frozen conformal scale (I5), and
    // STATE_ALERT IMU bias freeze (D3).
    std::vector<bool> fde_excluded(prepared.size(), false);
    const int max_exclusions = std::max(0, impl_->cfg.max_fde_exclusions);
    std::unique_ptr<gtsam::BatchFixedLagSmoother> committed_smoother;
    gtsam::Values committed_result;
    Eigen::MatrixXd committed_cov = impl_->last_pose_clock_cov;

    for (int fde_iter = 0; fde_iter <= max_exclusions; ++fde_iter) {
      gtsam::NonlinearFactorGraph trial_factors = new_factors;
      std::vector<std::size_t> active_indices;
      std::size_t trial_pr = 0;
      std::size_t trial_dop = 0;
      // NEVER attach noiseModel::Robust in M2_araim or M3_hybrid (D2 invariant).
      appendGnssFactors(trial_factors, fde_excluded, /*use_robust=*/false, active_indices,
                        trial_pr, trial_dop);

      auto trial_smoother = std::make_unique<gtsam::BatchFixedLagSmoother>(*impl_->smoother);
      trial_smoother->update(trial_factors, new_values, new_timestamps);
      gtsam::Values trial_result = trial_smoother->calculateEstimate();

      const gtsam::Pose3 pose_hat = trial_result.at<gtsam::Pose3>(x_k);
      const gtsam::Vector clock_hat = trial_result.at<gtsam::Vector>(c_k);

      Eigen::MatrixXd P0_joint = impl_->last_pose_clock_cov;
      bool cov_ok = false;
      try {
        const gtsam::Marginals marginals(trial_smoother->getFactors(), trial_result);
        const gtsam::KeyVector keys{x_k, c_k};
        P0_joint = marginals.jointMarginalCovariance(keys).fullMatrix();
        P0_joint = 0.5 * (P0_joint + P0_joint.transpose());
        cov_ok = (P0_joint.rows() == 6 + clock_dim && P0_joint.cols() == 6 + clock_dim);
      } catch (...) {
        cov_ok = false;
      }

      const int m = static_cast<int>(active_indices.size());
      const int state_dim = static_cast<int>(6 + clock_dim);
      Eigen::MatrixXd H_all(m, state_dim);
      Eigen::VectorXd sigmas(m);
      Eigen::VectorXd sigmas_floor(m);
      Eigen::VectorXd p_faults_vec(m);
      Eigen::VectorXd residuals(m);
      std::vector<int> sat_systems(static_cast<std::size_t>(m), 0);

      double max_abs_z = 0.0;
      int worst_z_idx = -1;
      double sum_sig = 0.0;
      double ep_max_pf = 0.0;
      for (int r = 0; r < m; ++r) {
        const auto& p = prepared[active_indices[static_cast<std::size_t>(r)]];
        const auto pr_noise = gtsam::noiseModel::Isotropic::Sigma(1, p.sigma_pr);
        PseudorangeFactor pr_fac(x_k, c_k, p.pr_model, pr_noise);
        gtsam::Matrix H_pose;
        gtsam::Matrix H_clock;
        const gtsam::Vector err =
            pr_fac.evaluateError(pose_hat, clock_hat, detail::bindOptionalMatrix(H_pose),
                                 detail::bindOptionalMatrix(H_clock));
        H_all.block(r, 0, 1, 6) = H_pose;
        H_all.block(r, 6, 1, clock_dim) = H_clock;
        sigmas(r) = p.sigma_pr;
        sigmas_floor(r) = p.sigma_floor;
        p_faults_vec(r) = p.p_fault;
        residuals(r) = err(0);
        sat_systems[static_cast<std::size_t>(r)] = p.sys_id;
        sum_sig += p.sigma_pr;
        ep_max_pf = std::max(ep_max_pf, p.p_fault);

        const double abs_z = std::abs(residuals(r)) / std::max(sigmas(r), 1.0e-6);
        if (abs_z > max_abs_z) {
          max_abs_z = abs_z;
          worst_z_idx = r;
        }
      }
      mean_sigma_pr_m = (m > 0) ? (sum_sig / static_cast<double>(m)) : 0.0;
      max_p_fault = ep_max_pf;

      if (cov_ok) {
        araim_res = computeAraimPl(P0_joint, H_all, sigmas, residuals, pose_hat.rotation().matrix(),
                                   sat_systems, is_hybrid ? p_faults_vec : Eigen::VectorXd(),
                                   impl_->cfg.araim);
        if (is_hybrid && impl_->cfg.enforce_pl_floor && m >= 4) {
          // Exact L2 Gaussian information update for physical floor covariance:
          // Lambda_floor = P0_joint^{-1} + H^T (R_floor^{-1} - R_hat^{-1}) H (always SPD).
          Eigen::LDLT<Eigen::MatrixXd> ldlt0(P0_joint);
          if (ldlt0.info() == Eigen::Success) {
            Eigen::MatrixXd Lambda_floor =
                ldlt0.solve(Eigen::MatrixXd::Identity(state_dim, state_dim));
            for (int r = 0; r < m; ++r) {
              const double sf = std::max(sigmas_floor(r), 1.0e-6);
              const double sh = std::max(sigmas(r), sf);
              const double dw = (1.0 / (sf * sf)) - (1.0 / (sh * sh));
              if (dw > 0.0) {
                Lambda_floor.noalias() += dw * (H_all.row(r).transpose() * H_all.row(r));
              }
            }
            Lambda_floor = 0.5 * (Lambda_floor + Lambda_floor.transpose());
            Eigen::LDLT<Eigen::MatrixXd> ldlt_f(Lambda_floor);
            if (ldlt_f.info() == Eigen::Success) {
              Eigen::MatrixXd P0_floor =
                  ldlt_f.solve(Eigen::MatrixXd::Identity(state_dim, state_dim));
              P0_floor = 0.5 * (P0_floor + P0_floor.transpose());
              AraimConfig floor_cfg = impl_->cfg.araim;
              floor_cfg.conformal_scale = 1.0;
              floor_cfg.conformal_scale_h = 1.0;
              floor_cfg.conformal_scale_v = 1.0;
              const Eigen::VectorXd pf_floor =
                  Eigen::VectorXd::Constant(m, impl_->cfg.hybrid.clamp.p_fault_min);
              const AraimResult floor_res = computeAraimPl(
                  P0_floor, H_all, sigmas_floor, residuals, pose_hat.rotation().matrix(),
                  sat_systems, pf_floor, floor_cfg);
              hpl_floor_m = floor_res.hpl;
              vpl_floor_m = floor_res.vpl;
              enforceAraimPlFloor(araim_res, floor_res, impl_->cfg.araim);
            }
          }
        }
      } else {
        araim_res = AraimResult{};
        araim_res.hpl = impl_->cfg.araim.pl_max_m;
        araim_res.vpl = impl_->cfg.araim.pl_max_m;
        araim_res.hpl_unscaled = impl_->cfg.araim.pl_max_m;
        araim_res.vpl_unscaled = impl_->cfg.araim.pl_max_m;
        araim_res.pl_e = impl_->cfg.araim.pl_max_m;
        araim_res.pl_n = impl_->cfg.araim.pl_max_m;
        araim_res.pl_u = impl_->cfg.araim.pl_max_m;
        araim_res.available = false;
      }

      committed_smoother = std::move(trial_smoother);
      committed_result = std::move(trial_result);
      if (cov_ok) {
        committed_cov = std::move(P0_joint);
      }
      n_pr = trial_pr;
      n_dop = trial_dop;

      int exclude_active_idx = -1;
      if (fde_iter < max_exclusions && m > 4) {
        if (araim_res.alarm && araim_res.worst_obs_index >= 0 && araim_res.worst_obs_index < m) {
          exclude_active_idx = araim_res.worst_obs_index;
        } else if (!is_hybrid && max_abs_z > impl_->cfg.fde_single_sat_z_thresh &&
                   worst_z_idx >= 0) {
          exclude_active_idx = worst_z_idx;
        }
      }

      if (exclude_active_idx >= 0) {
        fde_excluded[active_indices[static_cast<std::size_t>(exclude_active_idx)]] = true;
        ++num_excluded_fde;
        continue;
      }
      break;
    }

    impl_->smoother = std::move(committed_smoother);
    impl_->last_pose = committed_result.at<gtsam::Pose3>(x_k);
    impl_->last_vel = committed_result.at<gtsam::Vector3>(v_k);
    impl_->last_bias = committed_result.at<gtsam::imuBias::ConstantBias>(b_k);
    impl_->last_clock = committed_result.at<gtsam::Vector>(c_k);
    impl_->last_pose_clock_cov = std::move(committed_cov);

    // STATE_ALERT IMU bias freeze (SPEC.md §2.3 / D3):
    // Freeze bias RW & attach anchor prior on alert/exclusion or HPL > AL_H;
    // release once epoch is clean (!alarm && num_excluded_fde == 0 && hpl <= al_h).
    epoch_alert = araim_res.alarm || (num_excluded_fde > 0) ||
                  (araim_res.hpl > impl_->cfg.araim.al_h_m);
    freezeBiasDuringAlert(epoch_alert);
    if (!impl_->bias_frozen) {
      impl_->last_clean_bias = impl_->last_bias;
    }
  } else {
    // M0_l2 (pure L2 Gaussian) or M1_robust (Cauchy IRLS on GNSS; never runs Woodbury).
    const bool use_robust = (impl_->cfg.variant == FusionVariant::M1_robust);
    std::vector<std::size_t> active_indices;
    appendGnssFactors(new_factors, {}, use_robust, active_indices, n_pr, n_dop);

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
  }

  impl_->prev_obs = epoch.obs;
  impl_->sat_lock_counts = std::move(curr_lock_counts);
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
  est.hpl_m = araim_res.hpl;
  est.vpl_m = araim_res.vpl;
  est.hpl_unscaled_m = araim_res.hpl_unscaled;
  est.vpl_unscaled_m = araim_res.vpl_unscaled;
  est.hpl_floor_m = hpl_floor_m;
  est.vpl_floor_m = vpl_floor_m;
  est.pl_e_m = araim_res.pl_e;
  est.pl_n_m = araim_res.pl_n;
  est.pl_u_m = araim_res.pl_u;
  est.chi2_stat = araim_res.chi2_stat;
  est.max_ss_ratio = araim_res.max_ss_ratio;
  est.mean_sigma_pr_m = mean_sigma_pr_m;
  est.max_p_fault = max_p_fault;
  est.alert = epoch_alert;
  est.available = araim_res.available;
  est.bias_frozen = impl_->bias_frozen;
  est.num_excluded_fde = num_excluded_fde;
  return est;
#endif
}

}  // namespace fgo
