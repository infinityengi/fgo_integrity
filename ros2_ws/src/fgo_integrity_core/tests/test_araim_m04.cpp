// Copyright 2026 Om Prakash Sahu
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cmath>
#include <vector>

#include "fgo_integrity/araim_monitor.hpp"

namespace {

struct SyntheticGnssProblem {
  Eigen::MatrixXd Info0;
  Eigen::MatrixXd P0;
  Eigen::MatrixXd H_all;
  Eigen::VectorXd sigmas;
  Eigen::VectorXd residuals;
  Eigen::Matrix3d R_body_to_enu;
  std::vector<int> sat_systems;
};

// Build a well-conditioned 9D joint (Pose3[6], Clock[3]) problem:
// state = [rot(3), trans_body(3), clk_gps, clk_gal, clk_drift]
SyntheticGnssProblem buildPose3ClockProblem(int n_gps, int n_gal,
                                            double sigma_m = 1.2) {
  SyntheticGnssProblem prob;
  const int n = 9;
  const int m = n_gps + n_gal;

  // Non-identity attitude rotation (body -> ENU)
  prob.R_body_to_enu =
      (Eigen::AngleAxisd(0.45, Eigen::Vector3d::UnitZ()) *
       Eigen::AngleAxisd(-0.18, Eigen::Vector3d::UnitY()) *
       Eigen::AngleAxisd(0.12, Eigen::Vector3d::UnitX()))
          .toRotationMatrix();

  // Weak prior (from IMU/prior factor) so Pose3 rotation & clock drift are
  // observable, with slight rotation-translation cross-coupling.
  Eigen::MatrixXd Info_prior = Eigen::MatrixXd::Zero(n, n);
  Info_prior.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * 25.0;
  Info_prior.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * 0.25;
  Info_prior.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity() * 0.15;
  Info_prior.block<3, 3>(3, 0) = Eigen::Matrix3d::Identity() * 0.15;
  Info_prior(6, 6) = 1.0;
  Info_prior(7, 7) = 1.0;
  Info_prior(8, 8) = 10.0;

  prob.H_all = Eigen::MatrixXd::Zero(m, n);
  prob.sigmas = Eigen::VectorXd::Constant(m, sigma_m);
  prob.residuals = Eigen::VectorXd::Zero(m);
  prob.sat_systems.resize(static_cast<std::size_t>(m));

  const double pi = 3.14159265358979323846;
  for (int i = 0; i < m; ++i) {
    const bool is_gal = (i >= n_gps);
    prob.sat_systems[static_cast<std::size_t>(i)] = is_gal ? 1 : 0;

    // Well-spread azimuth & elevation geometry in ENU
    const double az = 2.0 * pi * static_cast<double>(i) / static_cast<double>(m) +
                      (is_gal ? 0.25 : 0.0);
    const double el = (0.30 + 0.55 * static_cast<double>((i * 3 + 1) % m) /
                                  static_cast<double>(m)) *
                      (pi / 2.0);
    const Eigen::Vector3d los_enu(std::cos(el) * std::sin(az),
                                  std::cos(el) * std::cos(az), std::sin(el));
    // Line-of-sight vector expressed in body frame for Pose3 translation tangent
    const Eigen::Vector3d los_body = prob.R_body_to_enu.transpose() * los_enu;

    // Pseudorange Jacobian wrt [rot(3), trans_body(3), clk_gps, clk_gal, drift]
    prob.H_all.block<1, 3>(i, 3) = -los_body.transpose();
    prob.H_all(i, is_gal ? 7 : 6) = 1.0;
  }

  Eigen::MatrixXd R_inv = Eigen::MatrixXd::Zero(m, m);
  for (int i = 0; i < m; ++i) {
    R_inv(i, i) = 1.0 / (prob.sigmas(i) * prob.sigmas(i));
  }
  prob.Info0 = Info_prior + prob.H_all.transpose() * R_inv * prob.H_all;
  prob.Info0 = 0.5 * (prob.Info0 + prob.Info0.transpose());
  prob.P0 = prob.Info0.inverse();
  prob.P0 = 0.5 * (prob.P0 + prob.P0.transpose());
  return prob;
}

}  // namespace

TEST(AraimM04Test, WoodburyJointPose3ClockExactness) {
  auto prob = buildPose3ClockProblem(/*n_gps=*/5, /*n_gal=*/5);
  const int m = static_cast<int>(prob.H_all.rows());
  const int n = static_cast<int>(prob.P0.rows());

  // Generate consistent full-set linear solve for a non-zero measurement vector
  Eigen::VectorXd z(m);
  for (int i = 0; i < m; ++i) {
    z(i) = 0.3 * std::sin(static_cast<double>(i + 1)) + (i == 2 ? 4.0 : 0.0);
  }
  Eigen::MatrixXd R_inv = Eigen::MatrixXd::Zero(m, m);
  for (int i = 0; i < m; ++i) {
    R_inv(i, i) = 1.0 / (prob.sigmas(i) * prob.sigmas(i));
  }
  const Eigen::VectorXd rhs0 = prob.H_all.transpose() * R_inv * z;
  const Eigen::VectorXd x0 = prob.P0 * rhs0;
  // Residual convention e = h(x_hat) - z
  const Eigen::VectorXd e_all = prob.H_all * x0 - z;

  // 1) Single-satellite downdate vs exact linear re-solve
  {
    const int k_sat = 2;
    Eigen::MatrixXd H_sub = prob.H_all.row(k_sat);
    Eigen::MatrixXd R_sub(1, 1);
    R_sub(0, 0) = prob.sigmas(k_sat) * prob.sigmas(k_sat);
    Eigen::VectorXd e_sub(1);
    e_sub(0) = e_all(k_sat);

    Eigen::MatrixXd P_sub;
    Eigen::VectorXd dx_sub;
    ASSERT_TRUE(fgo::woodburyDowndate(prob.P0, H_sub, R_sub, e_sub, P_sub,
                                      dx_sub, 1e-9));

    const Eigen::MatrixXd Info_exact =
        prob.Info0 - H_sub.transpose() * R_sub.inverse() * H_sub;
    const Eigen::MatrixXd P_exact = Info_exact.inverse();
    const Eigen::VectorXd rhs_sub =
        rhs0 - H_sub.transpose() * R_sub.inverse() * z.segment<1>(k_sat);
    const Eigen::VectorXd dx_exact = P_exact * rhs_sub - x0;

    EXPECT_LT((P_sub - P_exact).cwiseAbs().maxCoeff(), 1e-9);
    EXPECT_LT((dx_sub - dx_exact).cwiseAbs().maxCoeff(), 1e-9);
  }

  // 2) Constellation multi-row downdate (remove all 5 Galileo sats)
  {
    const int k = 5;
    Eigen::MatrixXd H_sub(k, n);
    Eigen::MatrixXd R_sub = Eigen::MatrixXd::Zero(k, k);
    Eigen::VectorXd e_sub(k);
    Eigen::VectorXd z_sub(k);
    for (int r = 0; r < k; ++r) {
      const int idx = 5 + r;
      H_sub.row(r) = prob.H_all.row(idx);
      R_sub(r, r) = prob.sigmas(idx) * prob.sigmas(idx);
      e_sub(r) = e_all(idx);
      z_sub(r) = z(idx);
    }

    // Verify S_k is strictly SPD
    Eigen::MatrixXd S_k = R_sub - H_sub * prob.P0 * H_sub.transpose();
    S_k = 0.5 * (S_k + S_k.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(S_k);
    ASSERT_EQ(es.info(), Eigen::Success);
    EXPECT_GT(es.eigenvalues().minCoeff(), 1e-9);

    Eigen::MatrixXd P_sub;
    Eigen::VectorXd dx_sub;
    ASSERT_TRUE(fgo::woodburyDowndate(prob.P0, H_sub, R_sub, e_sub, P_sub,
                                      dx_sub, 1e-9));

    const Eigen::MatrixXd Info_exact =
        prob.Info0 - H_sub.transpose() * R_sub.inverse() * H_sub;
    const Eigen::MatrixXd P_exact = Info_exact.inverse();
    const Eigen::VectorXd rhs_sub =
        rhs0 - H_sub.transpose() * R_sub.inverse() * z_sub;
    const Eigen::VectorXd dx_exact = P_exact * rhs_sub - x0;

    EXPECT_LT((P_sub - P_exact).cwiseAbs().maxCoeff(), 1e-9);
    EXPECT_LT((dx_sub - dx_exact).cwiseAbs().maxCoeff(), 1e-9);
  }

  // 3) Check computeAraimPl rotates translation slice [3..5] accurately
  fgo::AraimConfig cfg;
  cfg.pos_state_offset = 3;
  const auto res = fgo::computeAraimPl(prob.P0, prob.H_all, prob.sigmas, e_all,
                                       prob.R_body_to_enu, prob.sat_systems,
                                       Eigen::VectorXd(), cfg);
  EXPECT_TRUE(std::isfinite(res.hpl));
  EXPECT_TRUE(std::isfinite(res.vpl));
  EXPECT_GT(res.hpl, 0.0);
  EXPECT_GT(res.vpl, 0.0);
}

TEST(AraimM04Test, RadialHplAndConformalClamp) {
  auto prob = buildPose3ClockProblem(/*n_gps=*/6, /*n_gal=*/4);

  // Scale < 1.0 must clamp to 1.0 (Invariant I5)
  fgo::AraimConfig cfg_low;
  cfg_low.pos_state_offset = 3;
  cfg_low.conformal_scale = 0.4;
  const auto res_low = fgo::computeAraimPl(
      prob.P0, prob.H_all, prob.sigmas, prob.residuals, prob.R_body_to_enu,
      prob.sat_systems, Eigen::VectorXd(), cfg_low);

  // Radial horizontal composition HPL == hypot(PL_E, PL_N) >= max(PL_E, PL_N)
  EXPECT_NEAR(res_low.hpl, std::hypot(res_low.pl_e, res_low.pl_n), 1e-12);
  EXPECT_GE(res_low.hpl, std::max(res_low.pl_e, res_low.pl_n));
  EXPECT_GT(res_low.hpl, std::max(res_low.pl_e, res_low.pl_n));
  EXPECT_DOUBLE_EQ(res_low.hpl, res_low.hpl_unscaled);

  // Scale > 1.0 must inflate HPL/VPL proportionally
  fgo::AraimConfig cfg_hi = cfg_low;
  cfg_hi.conformal_scale = 1.35;
  const auto res_hi = fgo::computeAraimPl(
      prob.P0, prob.H_all, prob.sigmas, prob.residuals, prob.R_body_to_enu,
      prob.sat_systems, Eigen::VectorXd(), cfg_hi);

  EXPECT_NEAR(res_hi.hpl, res_hi.hpl_unscaled * 1.35, 1e-12);
  EXPECT_NEAR(res_hi.vpl, res_low.vpl * 1.35, 1e-12);
  EXPECT_NEAR(res_hi.hpl, std::hypot(res_hi.pl_e, res_hi.pl_n), 1e-12);
}

TEST(AraimM04Test, SingleSatFaultDetection) {
  auto prob = buildPose3ClockProblem(/*n_gps=*/6, /*n_gal=*/4, /*sigma_m=*/1.0);
  const int m = static_cast<int>(prob.H_all.rows());
  const int faulted_sat = 3;

  // Inject 15 m pseudorange bias on a single satellite and compute linear FGO
  // residuals e = H * x_hat - z
  Eigen::VectorXd z = Eigen::VectorXd::Zero(m);
  z(faulted_sat) = 15.0;
  Eigen::MatrixXd R_inv = Eigen::MatrixXd::Zero(m, m);
  for (int i = 0; i < m; ++i) {
    R_inv(i, i) = 1.0 / (prob.sigmas(i) * prob.sigmas(i));
  }
  const Eigen::VectorXd x0 = prob.P0 * (prob.H_all.transpose() * R_inv * z);
  const Eigen::VectorXd e_all = prob.H_all * x0 - z;

  fgo::AraimConfig cfg;
  cfg.pos_state_offset = 3;
  cfg.monitor_constellations = false;
  const auto res = fgo::computeAraimPl(prob.P0, prob.H_all, prob.sigmas, e_all,
                                       prob.R_body_to_enu, prob.sat_systems,
                                       Eigen::VectorXd(), cfg);

  EXPECT_TRUE(res.alarm);
  EXPECT_GT(res.max_ss_ratio, 1.0);
  EXPECT_EQ(res.worst_obs_index, faulted_sat);
  EXPECT_GT(res.chi2_stat, 50.0);
}

TEST(AraimM04Test, ConstellationModeSupported) {
  auto prob = buildPose3ClockProblem(/*n_gps=*/5, /*n_gal=*/5, /*sigma_m=*/1.0);

  fgo::AraimConfig cfg_single;
  cfg_single.pos_state_offset = 3;
  cfg_single.monitor_constellations = false;
  const auto res_single = fgo::computeAraimPl(
      prob.P0, prob.H_all, prob.sigmas, prob.residuals, prob.R_body_to_enu,
      prob.sat_systems, Eigen::VectorXd(), cfg_single);

  fgo::AraimConfig cfg_const = cfg_single;
  cfg_const.monitor_constellations = true;
  const auto res_const = fgo::computeAraimPl(
      prob.P0, prob.H_all, prob.sigmas, prob.residuals, prob.R_body_to_enu,
      prob.sat_systems, Eigen::VectorXd(), cfg_const);

  EXPECT_TRUE(std::isfinite(res_const.hpl));
  EXPECT_TRUE(std::isfinite(res_const.vpl));
  EXPECT_TRUE(std::isfinite(res_const.pl_e));
  EXPECT_TRUE(std::isfinite(res_const.pl_n));
  EXPECT_TRUE(std::isfinite(res_const.pl_u));
  EXPECT_GE(res_const.worst_constellation, 0);
  EXPECT_GT(res_const.hpl, res_single.hpl);
  EXPECT_GT(res_const.vpl, res_single.vpl);
}
