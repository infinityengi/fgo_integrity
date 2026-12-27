#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <vector>

#include "fgo_integrity/fusion_engine.hpp"

namespace {

std::vector<fgo::GnssSatMeasurement> makeOpenSkyEpoch(const Eigen::Vector3d& origin_ecef,
                                                      const Eigen::Vector3d& true_pos_enu,
                                                      double clock_bias_m,
                                                      double range_bias_all_m = 0.0) {
  const Eigen::Matrix3d R_n2e = fgo::enuToEcefRotation(origin_ecef);
  const Eigen::Vector3d p_ecef = origin_ecef + R_n2e * true_pos_enu;

  // 8 well-spaced satellites in ENU unit directions.
  const double dirs[8][2] = {
      {0.0, 1.15},   {0.8, 0.72},  {1.6, 0.55},  {2.4, 0.80},
      {3.2, 0.62},   {4.0, 0.90},  {4.8, 0.50},  {5.6, 0.75},
  };
  std::vector<fgo::GnssSatMeasurement> obs;
  for (int i = 0; i < 8; ++i) {
    const double az = dirs[i][0];
    const double el = dirs[i][1];
    const Eigen::Vector3d u_enu(std::cos(el) * std::sin(az), std::cos(el) * std::cos(az),
                                std::sin(el));
    const Eigen::Vector3d u_ecef = R_n2e * u_enu;
    const double range = 22000000.0;
    const Eigen::Vector3d sat_ecef = p_ecef + range * u_ecef;
    fgo::GnssSatMeasurement m;
    m.key = fgo::SatKey{0, static_cast<std::uint8_t>(i + 1), 0};
    m.sat_pos_ecef_m = sat_ecef;
    m.pseudorange_m = (sat_ecef - p_ecef).norm() + clock_bias_m + range_bias_all_m;
    m.sigma_pr_m = 2.0;
    m.cn0_dbhz = 40.0F;
    m.elevation_rad = static_cast<float>(el);
    m.azimuth_rad = static_cast<float>(az);
    obs.push_back(m);
  }
  return obs;
}

fgo::FusionConfig makeBaseConfig(const Eigen::Vector3d& origin_ecef, bool lidar_enabled) {
  fgo::FusionConfig cfg;
  cfg.origin_ecef_m = origin_ecef;
  cfg.num_systems = 1;
  cfg.use_imu = false;
  cfg.use_doppler = false;
  cfg.sat_pos_is_sagnac = true;
  cfg.variant = fgo::FusionVariant::M0_l2;
  cfg.init_pos_sigma_m = 0.5;
  cfg.init_rot_sigma_rad = 0.05;
  cfg.lidar_enabled = lidar_enabled;
  cfg.lidar_degen_threshold = 50.0;
  cfg.lidar_default_trans_sigma_m = 0.1;
  cfg.lidar_default_rot_sigma_rad = 0.01;
  return cfg;
}

TEST(LidarDegenTest, LidarDisabledIgnoresDeltaBitIdentical) {
  const Eigen::Vector3d origin(-2418181.5, 5385962.3, 2405305.2);
  fgo::BatchFixedLagFusionEngine eng_a(makeBaseConfig(origin, false));
  fgo::BatchFixedLagFusionEngine eng_b(makeBaseConfig(origin, false));

  for (int k = 0; k < 5; ++k) {
    fgo::GnssEpochInput ep_a;
    ep_a.timestamp_s = 100.0 + k;
    ep_a.has_initial_guess = (k == 0);
    ep_a.init_pos_enu_m = Eigen::Vector3d(k * 2.0, 0.0, 0.0);
    ep_a.obs = makeOpenSkyEpoch(origin, Eigen::Vector3d(k * 2.0, 0.0, 0.0), 1000.0);

    fgo::GnssEpochInput ep_b = ep_a;
    if (k > 0) {
      ep_b.lidar_delta.valid = true;
      ep_b.lidar_delta.delta_t_m = Eigen::Vector3d(50.0, -30.0, 10.0);
      ep_b.lidar_delta.lambda_min = 500.0;
      ep_b.lidar_delta.sigma_trans_m = 0.05;
      ep_b.lidar_delta.sigma_rot_rad = 0.005;
    }

    const auto est_a = eng_a.addGnssEpoch(ep_a);
    const auto est_b = eng_b.addGnssEpoch(ep_b);
    ASSERT_TRUE(est_a.valid && est_b.valid);
    EXPECT_FALSE(est_b.lidar_used);
    EXPECT_FALSE(est_b.lidar_degenerate);
    EXPECT_EQ(est_a.pos_enu_m, est_b.pos_enu_m);
  }
}

TEST(LidarDegenTest, DegeneracyGateRejectsCorruptTunnelDelta) {
  const Eigen::Vector3d origin(-2418181.5, 5385962.3, 2405305.2);
  fgo::BatchFixedLagFusionEngine eng(makeBaseConfig(origin, true));

  for (int k = 0; k < 6; ++k) {
    const Eigen::Vector3d true_pos(k * 2.0, 0.0, 0.0);
    fgo::GnssEpochInput ep;
    ep.timestamp_s = 100.0 + k;
    ep.has_initial_guess = (k == 0);
    ep.init_pos_enu_m = true_pos;
    ep.obs = makeOpenSkyEpoch(origin, true_pos, 1000.0);
    if (k > 0) {
      ep.lidar_delta.valid = true;
      ep.lidar_delta.delta_t_m = Eigen::Vector3d(25.0, 0.0, 0.0);  // Corrupt slip
      ep.lidar_delta.lambda_min = 5.0;  // Below threshold 50.0
      ep.lidar_delta.sigma_trans_m = 0.05;
      ep.lidar_delta.sigma_rot_rad = 0.005;
    }

    const auto est = eng.addGnssEpoch(ep);
    ASSERT_TRUE(est.valid);
    if (k > 0) {
      EXPECT_TRUE(est.lidar_degenerate);
      EXPECT_FALSE(est.lidar_used);
      EXPECT_NEAR(est.lidar_min_eig, 5.0, 1e-9);
    }
    EXPECT_LT((est.pos_enu_m - true_pos).norm(), 0.2);
  }
}

TEST(LidarDegenTest, GatedLidarBoundsPositionUnderSingleSatBias) {
  const Eigen::Vector3d origin(-2418181.5, 5385962.3, 2405305.2);
  fgo::BatchFixedLagFusionEngine eng_no_lidar(makeBaseConfig(origin, false));
  fgo::BatchFixedLagFusionEngine eng_lidar(makeBaseConfig(origin, true));

  double err_no_lidar_atk = 0.0;
  double err_lidar_atk = 0.0;
  for (int k = 0; k < 8; ++k) {
    const Eigen::Vector3d true_pos(k * 2.0, 0.0, 0.0);
    fgo::GnssEpochInput ep;
    ep.timestamp_s = 100.0 + k;
    ep.has_initial_guess = (k == 0);
    ep.init_pos_enu_m = true_pos;
    ep.obs = makeOpenSkyEpoch(origin, true_pos, 1000.0);
    // Inject strong +60 m single-satellite jump at epoch 5 while other epochs are clean.
    if (k == 5) {
      ep.obs[0].pseudorange_m += 60.0;
    }
    if (k > 0) {
      ep.lidar_delta.valid = true;
      ep.lidar_delta.delta_t_m = Eigen::Vector3d(2.0, 0.0, 0.0);
      ep.lidar_delta.lambda_min = 250.0;  // Well-conditioned
      ep.lidar_delta.sigma_trans_m = 0.08;
      ep.lidar_delta.sigma_rot_rad = 0.005;
    }

    const auto a = eng_no_lidar.addGnssEpoch(ep);
    const auto b = eng_lidar.addGnssEpoch(ep);
    ASSERT_TRUE(a.valid && b.valid);
    if (k > 0) {
      EXPECT_TRUE(b.lidar_used);
      EXPECT_FALSE(b.lidar_degenerate);
    }
    if (k == 5) {
      err_no_lidar_atk = (a.pos_enu_m - true_pos).head<2>().norm();
      err_lidar_atk = (b.pos_enu_m - true_pos).head<2>().norm();
    }
  }
  EXPECT_GT(err_no_lidar_atk, 3.0);
  EXPECT_LT(err_lidar_atk, 2.5);
  EXPECT_LT(err_lidar_atk, 0.3 * err_no_lidar_atk);
}

}  // namespace
