#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "fgo_integrity/araim_monitor.hpp"
#include "fgo_integrity/onnx_uncertainty.hpp"
#include "fgo_integrity/types.hpp"

namespace fgo {

/// Separated ablation ladder variants (SPEC.md §3 / D2).
///  - M0_l2:     Pure L2 Gaussian (baseline, no FDE / no robust kernel).
///  - M1_robust: Cauchy IRLS robust kernel on GNSS factors (never runs Woodbury).
///  - M2_araim:  Strictly pure L2 Gaussian + Woodbury SS-FDE + ARAIM PL + bias freeze.
///  - M3_hybrid: Strictly pure L2 Gaussian + ONNX monotone-clamped sigma/p_fault
///               + Woodbury SS-FDE + radial ARAIM PL + frozen conformal scale (I3, I5).
enum class FusionVariant { M0_l2, M1_robust, M2_araim, M3_hybrid };

/// Planned M02/M04 fixed-lag smoother interface (decoupled from ROS 2).
///
/// Implementation notes locked by SPEC.md:
///   - Use gtsam::ImuFactor + explicit BetweenFactor<ConstantBias> (never
///     CombinedImuFactor + BetweenFactor, which double-counts bias RW).
///   - Keep M2_araim and M3_hybrid strictly L2-Gaussian inside GTSAM.
///   - Extract joint {X(k), C(k)} covariance via
///     smoother_.getISAM2().jointMarginalCovariance(keys) with
///     BatchFixedLagSmoother fallback.
class FixedLagFusionEngine {
 public:
  virtual ~FixedLagFusionEngine() = default;
  virtual void resetClockPrior(double bias_sigma_m) = 0;
  virtual void freezeBiasDuringAlert(bool active) = 0;
  [[nodiscard]] virtual Eigen::MatrixXd jointPoseClockCovariance() const = 0;
};

/// Configuration for the M0_l2 discrete fixed-lag GNSS/IMU smoother.
struct FusionConfig {
  double lag_window_s{10.0};  // D1/D7 escape hatch: 10 s BatchFixedLagSmoother window
  int num_systems{2};         // Number of GNSS constellations tracked in clock bias vector
  Eigen::Vector3d origin_ecef_m{Eigen::Vector3d::Zero()};
  Eigen::Vector3d lever_arm_body_m{Eigen::Vector3d::Zero()};

  bool use_imu{true};
  bool use_doppler{true};
  bool compute_marginal_covariance{true};
  bool sat_pos_is_sagnac{false};  // true if input sat_pos_ecef_m is already Sagnac-rotated

  // Continuous-time IMU noise densities (default MEMS automotive/u-blox grade)
  double gravity_mps2{9.80665};
  double accel_noise_sigma{0.15};       // m/s^2 / sqrt(Hz)
  double gyro_noise_sigma{0.01};        // rad/s / sqrt(Hz)
  double accel_bias_rw_sigma{1.0e-3};   // m/s^3 / sqrt(Hz)
  double gyro_bias_rw_sigma{1.0e-4};    // rad/s^2 / sqrt(Hz)
  double integration_sigma{1.0e-4};

  // STATE_ALERT bias protection (SPEC.md §2.3)
  double alert_bias_rw_scale{0.1};
  double alert_bias_anchor_sigma_accel{0.05};
  double alert_bias_anchor_sigma_gyro{0.005};

  // Clock process model and u-blox ±1 ms reset handler (SPEC.md §2.4)
  double clock_bias_rw_sigma_m{1.0};        // m / sqrt(s)
  double clock_drift_rw_sigma_mps{0.5};     // m/s / sqrt(s)
  double clock_reset_threshold_m{1.0e5};    // |median delta PR| > 1e5 m triggers reset
  double clock_reset_sigma_m{1.0e6};        // inflated std-dev [m] -> variance (1e6 m)^2

  // Initial state priors on epoch 0
  double init_pos_sigma_m{10.0};
  double init_rot_sigma_rad{0.25};
  double init_vel_sigma_mps{2.0};
  double init_accel_bias_sigma{0.2};
  double init_gyro_bias_sigma{0.02};
  double init_clock_bias_sigma_m{1.0e7};
  double init_clock_drift_sigma_mps{50.0};

  // Separated ablation variant & robust / ARAIM settings (SPEC.md §3–4 / D2)
  FusionVariant variant{FusionVariant::M0_l2};
  double robust_cauchy_k{2.0};
  double robust_doppler_k{2.0};
  int max_fde_exclusions{4};
  double fde_single_sat_z_thresh{4.0};
  AraimConfig araim{};
  HybridModelConfig hybrid{};
  bool enforce_pl_floor{true};  // Guarantee HPL_M3 >= HPL_floor, VPL_M3 >= VPL_floor (I3)

  // Optional LiDAR relative-pose factor & Hessian degeneracy gate (M03.3)
  bool lidar_enabled{false};
  double lidar_degen_threshold{50.0};
  double lidar_default_trans_sigma_m{0.15};
  double lidar_default_rot_sigma_rad{0.02};

  // BatchFixedLagSmoother / Levenberg-Marquardt parameters
  int max_batch_iterations{12};
  double relative_error_tol{1.0e-5};
  double absolute_error_tol{1.0e-5};
};

/// Single 6-DoF IMU sample expressed in body (`imu_link`) coordinates.
struct ImuMeasurement {
  double timestamp_s{0.0};
  Eigen::Vector3d accel_mps2{Eigen::Vector3d::Zero()};
  Eigen::Vector3d gyro_radps{Eigen::Vector3d::Zero()};
};

/// Single satellite GNSS measurement ready for tightly coupled factor insertion.
struct GnssSatMeasurement {
  SatKey key{};
  double pseudorange_m{0.0};
  double range_rate_mps{0.0};  // -lambda * doppler_hz [m/s]
  double doppler_hz{0.0};
  double wavelength_m{0.0};
  bool has_range_rate{false};

  Eigen::Vector3d sat_pos_ecef_m{Eigen::Vector3d::Zero()};
  Eigen::Vector3d sat_vel_ecef_mps{Eigen::Vector3d::Zero()};
  double sat_clock_bias_m{0.0};      // c * delta_t_s [m]
  double sat_clock_drift_mps{0.0};   // c * delta_t_dot_s [m/s]
  double iono_m{0.0};
  double tropo_m{0.0};

  double sigma_pr_m{2.0};
  double sigma_rr_mps{0.2};
  float cn0_dbhz{0.0F};
  float elevation_rad{0.0F};
  float azimuth_rad{0.0F};
  bool excluded{false};
};

/// Optional relative SE(3) LiDAR odometry delta (e.g. KISS-ICP) with degeneracy metric.
struct LidarDeltaMeasurement {
  bool valid{false};
  Eigen::Vector3d delta_t_m{Eigen::Vector3d::Zero()};
  Eigen::Quaterniond delta_q{Eigen::Quaterniond::Identity()};
  double lambda_min{0.0};
  double sigma_trans_m{0.15};
  double sigma_rot_rad{0.02};
};

/// All GNSS measurements and optional initialization hint for one keyframe epoch.
struct GnssEpochInput {
  double timestamp_s{0.0};
  std::vector<GnssSatMeasurement> obs;

  bool has_initial_guess{false};
  Eigen::Vector3d init_pos_enu_m{Eigen::Vector3d::Zero()};
  Eigen::Vector3d init_vel_enu_mps{Eigen::Vector3d::Zero()};
  Eigen::Quaterniond init_quat_body_to_enu{Eigen::Quaterniond::Identity()};
  Eigen::VectorXd init_clock_state;  // optional length num_systems + 1

  bool has_gyro_sample{false};
  Eigen::Vector3d gyro_body_radps{Eigen::Vector3d::Zero()};

  LidarDeltaMeasurement lidar_delta{};
};

/// Estimated keyframe state in the local ENU frame anchored at `origin_ecef_m`.
struct FusionEstimate {
  bool valid{false};
  std::uint64_t epoch_index{0};
  double timestamp_s{0.0};
  Eigen::Vector3d pos_enu_m{Eigen::Vector3d::Zero()};
  Eigen::Quaterniond quat_body_to_enu{Eigen::Quaterniond::Identity()};
  Eigen::Vector3d vel_enu_mps{Eigen::Vector3d::Zero()};
  Eigen::Vector3d accel_bias{Eigen::Vector3d::Zero()};
  Eigen::Vector3d gyro_bias{Eigen::Vector3d::Zero()};
  Eigen::VectorXd clock_state;  // [bias_0 .. bias_{n_sys-1} [m], drift [m/s]]
  bool clock_reset_detected{false};
  double median_delta_pr_m{0.0};
  std::size_t num_pr_factors{0};
  std::size_t num_doppler_factors{0};
  Eigen::MatrixXd pose_clock_cov;

  // M2_araim / M3_hybrid integrity telemetry (SPEC.md §4–5)
  double hpl_m{0.0};
  double vpl_m{0.0};
  double hpl_unscaled_m{0.0};
  double vpl_unscaled_m{0.0};
  double hpl_floor_m{0.0};
  double vpl_floor_m{0.0};
  double pl_e_m{0.0};
  double pl_n_m{0.0};
  double pl_u_m{0.0};
  double chi2_stat{0.0};
  double max_ss_ratio{0.0};
  double mean_sigma_pr_m{0.0};
  double max_p_fault{0.0};
  bool alert{false};
  bool available{false};
  bool bias_frozen{false};
  std::size_t num_excluded_fde{0};

  // Optional LiDAR relative-pose factor telemetry (M03.3)
  bool lidar_used{false};
  bool lidar_degenerate{false};
  double lidar_min_eig{0.0};
};

/// WGS-84 ENU -> ECEF rotation matrix at `origin_ecef_m` (Bowring approximation).
inline Eigen::Matrix3d enuToEcefRotation(const Eigen::Vector3d& origin_ecef_m) {
  constexpr double kA = 6378137.0;
  constexpr double kF = 1.0 / 298.257223563;
  constexpr double kE2 = kF * (2.0 - kF);
  constexpr double kB = kA * (1.0 - kF);
  constexpr double kEp2 = (kA * kA - kB * kB) / (kB * kB);

  const double x = origin_ecef_m.x();
  const double y = origin_ecef_m.y();
  const double z = origin_ecef_m.z();
  const double p = std::hypot(x, y);
  if (p < 1e-6) {
    return Eigen::Matrix3d::Identity();
  }
  const double lon = std::atan2(y, x);
  const double theta = std::atan2(z * kA, p * kB);
  const double st = std::sin(theta);
  const double ct = std::cos(theta);
  const double lat =
      std::atan2(z + kEp2 * kB * st * st * st, p - kE2 * kA * ct * ct * ct);

  const double sl = std::sin(lat);
  const double cl = std::cos(lat);
  const double so = std::sin(lon);
  const double co = std::cos(lon);

  Eigen::Matrix3d R;
  R << -so, -sl * co, cl * co,
        co, -sl * so, cl * so,
       0.0,       cl,      sl;
  return R;
}

/// Compute median consecutive-epoch pseudorange difference over overlapping satellites.
inline double computeMedianDeltaPseudorange(const std::vector<GnssSatMeasurement>& prev_obs,
                                            const std::vector<GnssSatMeasurement>& curr_obs,
                                            bool& has_overlap) {
  std::vector<double> deltas;
  deltas.reserve(std::min(prev_obs.size(), curr_obs.size()));
  for (const auto& cur : curr_obs) {
    if (cur.excluded || !std::isfinite(cur.pseudorange_m)) {
      continue;
    }
    for (const auto& prev : prev_obs) {
      if (prev.excluded || !std::isfinite(prev.pseudorange_m)) {
        continue;
      }
      if (prev.key == cur.key) {
        deltas.push_back(cur.pseudorange_m - prev.pseudorange_m);
        break;
      }
    }
  }
  if (deltas.empty()) {
    has_overlap = false;
    return 0.0;
  }
  has_overlap = true;
  std::sort(deltas.begin(), deltas.end());
  const std::size_t n = deltas.size();
  if ((n % 2U) == 1U) {
    return deltas[n / 2U];
  }
  return 0.5 * (deltas[n / 2U - 1U] + deltas[n / 2U]);
}

/// Detect u-blox ±1 ms clock reset (SPEC.md §2.4): |median_delta_pr| > threshold_m.
inline bool detectClockReset(const std::vector<GnssSatMeasurement>& prev_obs,
                             const std::vector<GnssSatMeasurement>& curr_obs,
                             double threshold_m = 1.0e5, double* median_delta_out = nullptr) {
  bool has_overlap = false;
  const double median_delta = computeMedianDeltaPseudorange(prev_obs, curr_obs, has_overlap);
  if (median_delta_out != nullptr) {
    *median_delta_out = median_delta;
  }
  return has_overlap && std::abs(median_delta) > threshold_m;
}

/// M0_l2 tightly coupled GNSS/IMU smoother backed by `gtsam::BatchFixedLagSmoother`.
///
/// Uses a Pimpl so consumers do not need GTSAM headers unless linking GTSAM directly.
/// When compiled without `FGO_HAS_GTSAM`, the class remains linkable and cleanly reports
/// `isGtsamEnabled() == false` while returning invalid estimates from `addGnssEpoch()`.
class BatchFixedLagFusionEngine final : public FixedLagFusionEngine {
 public:
  explicit BatchFixedLagFusionEngine(FusionConfig config = {});
  ~BatchFixedLagFusionEngine() override;

  BatchFixedLagFusionEngine(const BatchFixedLagFusionEngine&) = delete;
  BatchFixedLagFusionEngine& operator=(const BatchFixedLagFusionEngine&) = delete;
  BatchFixedLagFusionEngine(BatchFixedLagFusionEngine&&) noexcept;
  BatchFixedLagFusionEngine& operator=(BatchFixedLagFusionEngine&&) noexcept;

  void addImu(const ImuMeasurement& imu);
  FusionEstimate addGnssEpoch(const GnssEpochInput& epoch);

  void resetClockPrior(double bias_sigma_m) override;
  void freezeBiasDuringAlert(bool active) override;
  [[nodiscard]] Eigen::MatrixXd jointPoseClockCovariance() const override;

  [[nodiscard]] bool isGtsamEnabled() const noexcept;
  [[nodiscard]] bool isHybridModelLoaded() const noexcept;
  [[nodiscard]] const FusionConfig& config() const noexcept;
  [[nodiscard]] std::uint64_t epochCount() const noexcept;
  [[nodiscard]] bool lastClockResetDetected() const noexcept;
  [[nodiscard]] bool biasFrozen() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace fgo
