// Copyright 2026 Om Prakash Sahu
// SPDX-License-Identifier: Apache-2.0
//
// Integration tests for M04.1 (M1_robust) and M04.2 (M2_araim) inside
// BatchFixedLagFusionEngine (SPEC.md §3–4, D2, D3, D4).

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <vector>

#include "fgo_integrity/factors.hpp"
#include "fgo_integrity/fusion_engine.hpp"

namespace {

// Build a clean 8-satellite multi-constellation (GPS + Galileo) epoch at true_pos_enu = 0.
fgo::GnssEpochInput makeSyntheticEpoch(double t_s, const Eigen::Vector3d& origin_ecef,
                                       const Eigen::Matrix3d& R_enu_to_ecef,
                                       double clock_bias_gps_m, double clock_bias_gal_m,
                                       int fault_sat_idx = -1, double fault_bias_m = 0.0) {
  fgo::GnssEpochInput ep;
  ep.timestamp_s = t_s;
  ep.has_initial_guess = (t_s < 0.5);
  ep.init_pos_enu_m = Eigen::Vector3d::Zero();
  ep.init_vel_enu_mps = Eigen::Vector3d::Zero();
  ep.init_quat_body_to_enu = Eigen::Quaterniond::Identity();

  constexpr double kSatDist = 2.02e7;
  // 8 well-distributed azimuths and elevations across 2 constellations (sys 0 and 1).
  const double az_deg[8] = {10.0, 55.0, 100.0, 145.0, 190.0, 235.0, 280.0, 325.0};
  const double el_deg[8] = {35.0, 55.0, 40.0, 65.0, 30.0, 50.0, 45.0, 60.0};

  for (int i = 0; i < 8; ++i) {
    const double az = az_deg[i] * M_PI / 180.0;
    const double el = el_deg[i] * M_PI / 180.0;
    const Eigen::Vector3d u_enu(std::cos(el) * std::sin(az), std::cos(el) * std::cos(az),
                                std::sin(el));
    const Eigen::Vector3d sat_pos_ecef = origin_ecef + R_enu_to_ecef * (u_enu * kSatDist);

    fgo::GnssSatMeasurement obs;
    obs.key.sys = static_cast<std::uint8_t>(i % 2);
    obs.key.prn = static_cast<std::uint8_t>(i + 1);
    obs.key.signal = 0;
    obs.sat_pos_ecef_m = sat_pos_ecef;
    obs.sat_vel_ecef_mps = Eigen::Vector3d::Zero();
    obs.has_range_rate = true;
    obs.range_rate_mps = 0.0;
    obs.sigma_pr_m = 1.0;
    obs.sigma_rr_mps = 0.1;
    obs.cn0_dbhz = 45.0F;
    obs.elevation_rad = static_cast<float>(el);
    obs.azimuth_rad = static_cast<float>(az);

    const double clk = (obs.key.sys == 0) ? clock_bias_gps_m : clock_bias_gal_m;
    obs.pseudorange_m = kSatDist + clk + ((i == fault_sat_idx) ? fault_bias_m : 0.0);
    ep.obs.push_back(obs);
  }
  return ep;
}

fgo::FusionConfig makeBaseConfig(fgo::FusionVariant variant, const Eigen::Vector3d& origin_ecef) {
  fgo::FusionConfig cfg;
  cfg.variant = variant;
  cfg.num_systems = 2;
  cfg.origin_ecef_m = origin_ecef;
  cfg.sat_pos_is_sagnac = true;
  cfg.use_imu = true;
  cfg.use_doppler = true;
  cfg.araim.al_h_m = 25.0;
  cfg.araim.al_v_m = 35.0;
  cfg.robust_cauchy_k = 2.0;
  cfg.robust_doppler_k = 2.0;
  return cfg;
}

void feedStaticImu(fgo::BatchFixedLagFusionEngine& engine, double t_start, double t_end,
                   double g = 9.80665) {
  for (int step = 1; step <= 20; ++step) {
    fgo::ImuMeasurement imu;
    imu.timestamp_s = t_start + (t_end - t_start) * (static_cast<double>(step) / 20.0);
    imu.accel_mps2 = Eigen::Vector3d(0.0, 0.0, g);
    imu.gyro_radps = Eigen::Vector3d::Zero();
    engine.addImu(imu);
  }
}

}  // namespace

TEST(M04EngineTest, FaultExclusionRobustnessBiasFreezeAndReadmission) {
  // Hong Kong approximate ECEF origin.
  const Eigen::Vector3d origin_ecef(-2414266.0, 5386768.0, 2407460.0);
  const Eigen::Matrix3d R_enu_to_ecef = fgo::enuToEcefRotation(origin_ecef);

  fgo::BatchFixedLagFusionEngine eng_m0(makeBaseConfig(fgo::FusionVariant::M0_l2, origin_ecef));
  fgo::BatchFixedLagFusionEngine eng_m1(makeBaseConfig(fgo::FusionVariant::M1_robust, origin_ecef));
  fgo::BatchFixedLagFusionEngine eng_m2(makeBaseConfig(fgo::FusionVariant::M2_araim, origin_ecef));

  if (!eng_m0.isGtsamEnabled()) {
    GTEST_SKIP() << "Built without GTSAM";
  }

  fgo::FusionEstimate m0_fault{}, m1_fault{}, m2_fault{}, m2_recover{};

  for (int k = 0; k < 5; ++k) {
    const double t = static_cast<double>(k);
    if (k > 0) {
      feedStaticImu(eng_m0, t - 1.0, t);
      feedStaticImu(eng_m1, t - 1.0, t);
      feedStaticImu(eng_m2, t - 1.0, t);
    }
    // Inject a 60 m single-satellite pseudorange fault ONLY on epoch k == 2.
    const int fault_idx = (k == 2) ? 0 : -1;
    const double fault_m = (k == 2) ? 60.0 : 0.0;
    const auto ep = makeSyntheticEpoch(t, origin_ecef, R_enu_to_ecef, 150.0, 180.0, fault_idx,
                                       fault_m);

    const auto e0 = eng_m0.addGnssEpoch(ep);
    const auto e1 = eng_m1.addGnssEpoch(ep);
    const auto e2 = eng_m2.addGnssEpoch(ep);

    ASSERT_TRUE(e0.valid);
    ASSERT_TRUE(e1.valid);
    ASSERT_TRUE(e2.valid);

    // M0_l2 and M1_robust never run Woodbury ARAIM PL or FDE.
    EXPECT_EQ(e0.num_excluded_fde, 0U);
    EXPECT_EQ(e1.num_excluded_fde, 0U);
    EXPECT_DOUBLE_EQ(e1.hpl_m, 0.0);

    // M2_araim computes positive radial HPL = hypot(PL_E, PL_N) (Invariant I4).
    EXPECT_GT(e2.hpl_m, 0.0);
    EXPECT_NEAR(e2.hpl_m, std::hypot(e2.pl_e_m, e2.pl_n_m), 1e-9);
    EXPECT_GT(e2.vpl_m, 0.0);

    if (k == 2) {
      m0_fault = e0;
      m1_fault = e1;
      m2_fault = e2;
    } else if (k == 4) {
      m2_recover = e2;
    }
  }

  const double err_m0 = m0_fault.pos_enu_m.head<2>().norm();
  const double err_m1 = m1_fault.pos_enu_m.head<2>().norm();
  const double err_m2 = m2_fault.pos_enu_m.head<2>().norm();

  // M1_robust and M2_araim both strongly outperform pure L2 under the 60 m outlier.
  EXPECT_GT(err_m0, 3.0);
  EXPECT_LT(err_m1, err_m0 * 0.5);
  EXPECT_LT(err_m2, 1.0);

  // M2_araim excluded the faulted satellite and froze IMU bias during STATE_ALERT.
  EXPECT_GE(m2_fault.num_excluded_fde, 1U);
  EXPECT_TRUE(m2_fault.alert);
  EXPECT_TRUE(m2_fault.bias_frozen);

  // Clean re-admission on later fault-free epochs: all 8 sats active, bias freeze released.
  EXPECT_EQ(m2_recover.num_excluded_fde, 0U);
  EXPECT_EQ(m2_recover.num_pr_factors, 8U);
  EXPECT_FALSE(m2_recover.alert);
  EXPECT_FALSE(m2_recover.bias_frozen);
  EXPECT_TRUE(m2_recover.available);
}
