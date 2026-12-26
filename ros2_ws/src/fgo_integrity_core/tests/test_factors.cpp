// Copyright 2026 Om Prakash Sahu
// SPDX-License-Identifier: Apache-2.0
//
// Invariant I1 verification for Pseudorange, Doppler, and Clock factors:
// analytical vs numerical Jacobian error < 1e-6 with nonzero roll/pitch/yaw,
// nonzero lever arm l^b, and non-identity R_enu_to_ecef (Hong Kong WGS-84).
//
// Compiles in all four combinations:
//   - With/without GTest (-DFGO_USE_GTEST or auto-detected <gtest/gtest.h>)
//   - With/without GTSAM (-DFGO_HAS_GTSAM)

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>

#include "fgo_integrity/clock_factor.hpp"
#include "fgo_integrity/doppler_factor.hpp"
#include "fgo_integrity/factors.hpp"

#ifdef FGO_HAS_GTSAM
#include <gtsam/base/numericalDerivative.h>
#include <gtsam/inference/Symbol.h>
#endif

#if !defined(FGO_NO_GTEST) && (defined(FGO_USE_GTEST) || __has_include(<gtest/gtest.h>))
#ifndef FGO_USE_GTEST
#define FGO_USE_GTEST 1
#endif
#include <gtest/gtest.h>
#endif

namespace {

constexpr double kJacTol = 1e-6;  // SPEC.md Invariant I1
// At MEO range (~2.15e7 m), IEEE-754 double ULP is ~3.7e-9 m, so finite
// differences use step sizes that balance truncation vs rounding noise.
// A companion 1 km local-range test uses the GTSAM default step (1e-5)
// to verify the exact SE(3) + lever-arm + ENU/ECEF algebra to ~1e-8.
constexpr double kStepPrMeoRot = 2.5e-3;
constexpr double kStepPrMeoPos = 1e-1;
constexpr double kStepPrMeoClock = 1e-1;
constexpr double kStepLocal = 1e-5;
constexpr double kStepDop = 1e-4;
constexpr double kStepClock = 1e-4;

/// ECEF anchor near Hong Kong UrbanNav Medium-Urban-1 (~22.30 N, 114.17 E).
Eigen::Matrix3d hongKongEnuToEcef() {
  constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
  const double lat = 22.30 * kDegToRad;
  const double lon = 114.17 * kDegToRad;
  const double sl = std::sin(lat);
  const double cl = std::cos(lat);
  const double so = std::sin(lon);
  const double co = std::cos(lon);
  Eigen::Matrix3d R;
  // Columns are East, North, Up unit vectors in ECEF.
  R << -so, -sl * co, cl * co,
        co, -sl * so, cl * so,
       0.0,       cl,      sl;
  return R;
}

Eigen::Vector3d hongKongOriginEcef() {
  return Eigen::Vector3d(-2418200.0, 5386100.0, 2405200.0);
}

/// Nonzero roll, pitch, yaw rotation R_body_to_enu.
Eigen::Matrix3d testBodyToEnuRotation() {
  const double roll = 0.17;
  const double pitch = -0.23;
  const double yaw = 1.18;
  return (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
          Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
          Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()))
      .toRotationMatrix();
}

Eigen::Vector3d testLeverArmBody() {
  return Eigen::Vector3d(0.42, -0.31, 0.85);
}

struct TestScenario {
  Eigen::Vector3d origin_ecef;
  Eigen::Matrix3d R_enu_to_ecef;
  Eigen::Matrix3d R_body_to_enu;
  Eigen::Vector3d pos_enu;
  Eigen::Vector3d vel_enu;
  Eigen::Vector3d lever_arm_body;
  Eigen::Vector3d omega_meas_body;
  Eigen::Vector3d accel_bias;
  Eigen::Vector3d gyro_bias;
  Eigen::Vector3d sat_pos_tx_ecef;
  Eigen::Vector3d sat_pos_sagnac_ecef;
  Eigen::Vector3d sat_vel_ecef;
  Eigen::Vector3d clock_k;   // [GPS bias, Galileo bias, drift]
  Eigen::Vector3d clock_k1;
  double dt_s;
};

TestScenario makeScenario() {
  TestScenario s;
  s.origin_ecef = hongKongOriginEcef();
  s.R_enu_to_ecef = hongKongEnuToEcef();
  s.R_body_to_enu = testBodyToEnuRotation();
  s.pos_enu = Eigen::Vector3d(125.4, -84.2, 12.7);
  s.vel_enu = Eigen::Vector3d(8.3, -4.7, 0.6);
  s.lever_arm_body = testLeverArmBody();
  s.omega_meas_body = Eigen::Vector3d(0.12, -0.09, 0.35);
  s.accel_bias = Eigen::Vector3d(0.08, -0.05, 0.11);
  s.gyro_bias = Eigen::Vector3d(-0.004, 0.007, -0.003);
  s.sat_pos_tx_ecef = Eigen::Vector3d(-16200000.0, 14500000.0, 16100000.0);
  s.sat_pos_sagnac_ecef = fgo::sagnacRotate(s.sat_pos_tx_ecef, 0.072);
  s.sat_vel_ecef = Eigen::Vector3d(1850.0, -2100.0, 1320.0);
  s.clock_k = Eigen::Vector3d(1234.5, 1249.2, -3.4);
  s.clock_k1 = Eigen::Vector3d(1231.4, 1245.5, -3.2);
  s.dt_s = 1.0;
  return s;
}

fgo::PseudorangeModel makePrModel(const TestScenario& s, Eigen::Index sys_idx,
                                  bool local_range = false) {
  fgo::PseudorangeModel m;
  m.R_enu_to_ecef = s.R_enu_to_ecef;
  m.lever_arm_body_m = s.lever_arm_body;
  if (local_range) {
    // Same non-identity R_enu_to_ecef, yaw/pitch/roll, and lever arm at ~1 km range
    // so double precision yields ~1e-8 finite-difference accuracy at delta = 1e-5.
    m.origin_ecef_m = Eigen::Vector3d::Zero();
    m.sat_pos_sagnac_ecef_m = s.R_enu_to_ecef * (s.pos_enu + Eigen::Vector3d(420.0, -550.0, 720.0));
    m.measured_pr_m = 1000.0;
    m.sat_clock_bias_m = 12.3;
  } else {
    m.origin_ecef_m = s.origin_ecef;
    m.sat_pos_sagnac_ecef_m = s.sat_pos_sagnac_ecef;
    m.measured_pr_m = 21500000.0;
    m.sat_clock_bias_m = 123.4;
  }
  m.iono_delay_m = 4.5;
  m.tropo_delay_m = 3.2;
  m.sys_idx = sys_idx;
  m.clock_dim = 3;
  return m;
}

fgo::DopplerModel makeDopModel(const TestScenario& s) {
  fgo::DopplerModel m;
  m.origin_ecef_m = s.origin_ecef;
  m.R_enu_to_ecef = s.R_enu_to_ecef;
  m.lever_arm_body_m = s.lever_arm_body;
  m.sat_pos_sagnac_ecef_m = s.sat_pos_sagnac_ecef;
  m.sat_vel_ecef_mps = s.sat_vel_ecef;
  m.omega_meas_body_radps = s.omega_meas_body;
  m.measured_range_rate_mps = fgo::DopplerModel::rangeRateFromDopplerHz(1250.5, 0.190293672798);
  m.sat_clock_drift_mps = 0.015;
  m.clock_dim = 3;
  return m;
}

/// Perturb SE(3) pose via body-frame right retraction [dphi^b(3), drho^b(3)].
void retractPoseRight(const Eigen::Matrix3d& R0, const Eigen::Vector3d& p0, int idx, double delta,
                      Eigen::Matrix3d& R_out, Eigen::Vector3d& p_out) {
  if (idx < 3) {
    Eigen::Vector3d dphi = Eigen::Vector3d::Zero();
    dphi(idx) = delta;
    R_out = R0 * fgo::so3Exp(dphi);
    p_out = p0;
  } else {
    Eigen::Vector3d drho = Eigen::Vector3d::Zero();
    drho(idx - 3) = delta;
    R_out = R0;
    p_out = p0 + R0 * drho;
  }
}

double checkPseudorangeStandalone(bool local_range = false) {
  const TestScenario s = makeScenario();
  const double step_rot = local_range ? kStepLocal : kStepPrMeoRot;
  const double step_pos = local_range ? kStepLocal : kStepPrMeoPos;
  const double step_clk = local_range ? kStepLocal : kStepPrMeoClock;
  double max_err = 0.0;
  for (Eigen::Index sys_idx = 0; sys_idx < 2; ++sys_idx) {
    const fgo::PseudorangeModel m = makePrModel(s, sys_idx, local_range);
    const auto ana = fgo::evaluatePseudorange(m, s.R_body_to_enu, s.pos_enu, s.clock_k, true);

    // Consistency with legacy pseudorangePose3Jacobian() helper.
    const Eigen::Vector3d p_ant = fgo::antennaPositionEcef(
        m.origin_ecef_m, s.R_enu_to_ecef, s.R_body_to_enu, s.pos_enu, s.lever_arm_body);
    const Eigen::Vector3d u_los = (m.sat_pos_sagnac_ecef_m - p_ant).normalized();
    const auto H_legacy = fgo::pseudorangePose3Jacobian(
        u_los, s.R_enu_to_ecef, s.R_body_to_enu, s.lever_arm_body);
    max_err = std::max(max_err, (ana.H_pose - H_legacy).cwiseAbs().maxCoeff());

    Eigen::Matrix<double, 1, 6> H_pose_num;
    for (int i = 0; i < 6; ++i) {
      const double eps = (i < 3) ? step_rot : step_pos;
      Eigen::Matrix3d Rp, Rm;
      Eigen::Vector3d pp, pm;
      retractPoseRight(s.R_body_to_enu, s.pos_enu, i, eps, Rp, pp);
      retractPoseRight(s.R_body_to_enu, s.pos_enu, i, -eps, Rm, pm);
      const double ep = fgo::evaluatePseudorange(m, Rp, pp, s.clock_k, false).residual_m;
      const double em = fgo::evaluatePseudorange(m, Rm, pm, s.clock_k, false).residual_m;
      H_pose_num(0, i) = (ep - em) / (2.0 * eps);
    }
    max_err = std::max(max_err, (ana.H_pose - H_pose_num).cwiseAbs().maxCoeff());

    Eigen::RowVectorXd H_clk_num = Eigen::RowVectorXd::Zero(m.clock_dim);
    for (Eigen::Index i = 0; i < m.clock_dim; ++i) {
      Eigen::VectorXd cp = s.clock_k;
      Eigen::VectorXd cm = s.clock_k;
      cp(i) += step_clk;
      cm(i) -= step_clk;
      const double ep = fgo::evaluatePseudorange(m, s.R_body_to_enu, s.pos_enu, cp, false).residual_m;
      const double em = fgo::evaluatePseudorange(m, s.R_body_to_enu, s.pos_enu, cm, false).residual_m;
      H_clk_num(0, i) = (ep - em) / (2.0 * step_clk);
    }
    max_err = std::max(max_err, (ana.H_clock - H_clk_num).cwiseAbs().maxCoeff());
  }
  return max_err;
}

double checkDopplerStandalone() {
  const TestScenario s = makeScenario();
  const fgo::DopplerModel m = makeDopModel(s);
  const auto ana = fgo::evaluateDoppler(
      m, s.R_body_to_enu, s.pos_enu, s.vel_enu, s.gyro_bias, s.clock_k, true);

  double max_err = 0.0;

  // Pose3 Jacobian (right retraction).
  Eigen::Matrix<double, 1, 6> H_pose_num;
  for (int i = 0; i < 6; ++i) {
    Eigen::Matrix3d Rp, Rm;
    Eigen::Vector3d pp, pm;
    retractPoseRight(s.R_body_to_enu, s.pos_enu, i, kStepDop, Rp, pp);
    retractPoseRight(s.R_body_to_enu, s.pos_enu, i, -kStepDop, Rm, pm);
    const double ep = fgo::evaluateDoppler(m, Rp, pp, s.vel_enu, s.gyro_bias, s.clock_k, false).residual_mps;
    const double em = fgo::evaluateDoppler(m, Rm, pm, s.vel_enu, s.gyro_bias, s.clock_k, false).residual_mps;
    H_pose_num(0, i) = (ep - em) / (2.0 * kStepDop);
  }
  max_err = std::max(max_err, (ana.H_pose - H_pose_num).cwiseAbs().maxCoeff());

  // ENU velocity Jacobian.
  Eigen::Matrix<double, 1, 3> H_vel_num;
  for (int i = 0; i < 3; ++i) {
    Eigen::Vector3d vp = s.vel_enu;
    Eigen::Vector3d vm = s.vel_enu;
    vp(i) += kStepDop;
    vm(i) -= kStepDop;
    const double ep = fgo::evaluateDoppler(m, s.R_body_to_enu, s.pos_enu, vp, s.gyro_bias, s.clock_k, false).residual_mps;
    const double em = fgo::evaluateDoppler(m, s.R_body_to_enu, s.pos_enu, vm, s.gyro_bias, s.clock_k, false).residual_mps;
    H_vel_num(0, i) = (ep - em) / (2.0 * kStepDop);
  }
  max_err = std::max(max_err, (ana.H_vel - H_vel_num).cwiseAbs().maxCoeff());

  // Bias [b_a(3), b_g(3)] Jacobian.
  Eigen::Matrix<double, 1, 6> H_bias_num = Eigen::Matrix<double, 1, 6>::Zero();
  for (int i = 0; i < 3; ++i) {
    Eigen::Vector3d bgp = s.gyro_bias;
    Eigen::Vector3d bgm = s.gyro_bias;
    bgp(i) += kStepDop;
    bgm(i) -= kStepDop;
    const double ep = fgo::evaluateDoppler(m, s.R_body_to_enu, s.pos_enu, s.vel_enu, bgp, s.clock_k, false).residual_mps;
    const double em = fgo::evaluateDoppler(m, s.R_body_to_enu, s.pos_enu, s.vel_enu, bgm, s.clock_k, false).residual_mps;
    H_bias_num(0, 3 + i) = (ep - em) / (2.0 * kStepDop);
  }
  max_err = std::max(max_err, (ana.H_bias - H_bias_num).cwiseAbs().maxCoeff());

  // Clock Jacobian.
  Eigen::RowVectorXd H_clk_num = Eigen::RowVectorXd::Zero(m.clock_dim);
  for (Eigen::Index i = 0; i < m.clock_dim; ++i) {
    Eigen::VectorXd cp = s.clock_k;
    Eigen::VectorXd cm = s.clock_k;
    cp(i) += kStepDop;
    cm(i) -= kStepDop;
    const double ep = fgo::evaluateDoppler(m, s.R_body_to_enu, s.pos_enu, s.vel_enu, s.gyro_bias, cp, false).residual_mps;
    const double em = fgo::evaluateDoppler(m, s.R_body_to_enu, s.pos_enu, s.vel_enu, s.gyro_bias, cm, false).residual_mps;
    H_clk_num(0, i) = (ep - em) / (2.0 * kStepDop);
  }
  max_err = std::max(max_err, (ana.H_clock - H_clk_num).cwiseAbs().maxCoeff());

  return max_err;
}

double checkClockStandalone() {
  const TestScenario s = makeScenario();
  const auto ana = fgo::evaluateClockTransition(s.clock_k, s.clock_k1, s.dt_s, true);
  const Eigen::Index dim = s.clock_k.size();

  Eigen::MatrixXd H_prev_num = Eigen::MatrixXd::Zero(dim, dim);
  Eigen::MatrixXd H_curr_num = Eigen::MatrixXd::Zero(dim, dim);
  for (Eigen::Index i = 0; i < dim; ++i) {
    Eigen::VectorXd ckp = s.clock_k;
    Eigen::VectorXd ckm = s.clock_k;
    ckp(i) += kStepClock;
    ckm(i) -= kStepClock;
    const auto rp = fgo::evaluateClockTransition(ckp, s.clock_k1, s.dt_s, false).residual;
    const auto rm = fgo::evaluateClockTransition(ckm, s.clock_k1, s.dt_s, false).residual;
    H_prev_num.col(i) = (rp - rm) / (2.0 * kStepClock);

    Eigen::VectorXd c1p = s.clock_k1;
    Eigen::VectorXd c1m = s.clock_k1;
    c1p(i) += kStepClock;
    c1m(i) -= kStepClock;
    const auto r1p = fgo::evaluateClockTransition(s.clock_k, c1p, s.dt_s, false).residual;
    const auto r1m = fgo::evaluateClockTransition(s.clock_k, c1m, s.dt_s, false).residual;
    H_curr_num.col(i) = (r1p - r1m) / (2.0 * kStepClock);
  }

  return std::max((ana.H_prev - H_prev_num).cwiseAbs().maxCoeff(),
                  (ana.H_curr - H_curr_num).cwiseAbs().maxCoeff());
}

bool checkSagnacRangeRateConsistency(double& err_out) {
  const TestScenario s = makeScenario();
  const Eigen::Vector3d p_ant = fgo::antennaPositionEcef(
      s.origin_ecef, s.R_enu_to_ecef, s.R_body_to_enu, s.pos_enu, s.lever_arm_body);
  const Eigen::Vector3d v_ant = fgo::antennaVelocityEcef(
      s.R_enu_to_ecef, s.R_body_to_enu, s.vel_enu, s.omega_meas_body, s.gyro_bias,
      s.lever_arm_body);
  // First-order Sagnac range term from passive R_z(omega_e * tau):
  //   delta_rho_sagnac(t) = (omega_e / c) * (p_s.x(t) * p_a.y(t) - p_s.y(t) * p_a.x(t))
  auto sagnacRange = [&](double dt) {
    const Eigen::Vector3d ps = s.sat_pos_tx_ecef + dt * s.sat_vel_ecef;
    const Eigen::Vector3d pa = p_ant + dt * v_ant;
    const double tau = (ps - pa).norm() / fgo::kSpeedOfLight;
    return (fgo::sagnacRotate(ps, tau) - pa).norm() - (ps - pa).norm();
  };
  const double eps = 1e-3;
  const double rr_num = (sagnacRange(eps) - sagnacRange(-eps)) / (2.0 * eps);
  const double rr_ana = fgo::sagnacRangeRateMps(s.sat_pos_tx_ecef, s.sat_vel_ecef, p_ant, v_ant);
  err_out = std::abs(rr_ana - rr_num);
  return err_out < 1e-3;  // Exact O(omega_e*tau) match (first-order Sagnac derivative).
}

bool checkClockResetInflation() {
  const fgo::ClockProcessParams params;
  if (fgo::isClockResetDetected(500.0, params.reset_threshold_m)) return false;
  if (!fgo::isClockResetDetected(299792.458, params.reset_threshold_m)) return false;
  if (!fgo::isClockResetDetected(-299792.458, params.reset_threshold_m)) return false;

  const Eigen::MatrixXd Q_nom = fgo::clockProcessCovariance(2, 1.0, params, false);
  const Eigen::MatrixXd Q_rst = fgo::clockProcessCovariance(2, 1.0, params, true);

  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_nom(Q_nom);
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_rst(Q_rst);
  if (es_nom.info() != Eigen::Success || es_nom.eigenvalues().minCoeff() <= 0.0) return false;
  if (es_rst.info() != Eigen::Success || es_rst.eigenvalues().minCoeff() <= 0.0) return false;

  const double expected_var = 1e12;  // (1e6 m)^2 per SPEC.md §2.4
  if (std::abs(Q_rst(0, 0) - expected_var) > 1e-3) return false;
  if (std::abs(Q_rst(1, 1) - expected_var) > 1e-3) return false;
  if (Q_rst(0, 2) != 0.0 || Q_rst(1, 2) != 0.0) return false;
  if (std::abs(Q_rst(2, 2) - params.drift_psd_m2_s3) > 1e-12) return false;
  return true;
}

#ifdef FGO_HAS_GTSAM
double checkGtsamPseudorangeJacobians(bool local_range = false) {
  const TestScenario s = makeScenario();
  const gtsam::Pose3 pose(gtsam::Rot3(s.R_body_to_enu), s.pos_enu);
  const gtsam::Vector3 clock3 = s.clock_k;
  const gtsam::Vector clock = s.clock_k;
  const auto noise = gtsam::noiseModel::Isotropic::Sigma(1, 1.5);
  const double step_pose = local_range ? kStepLocal : kStepPrMeoRot;
  const double step_clk = local_range ? kStepLocal : kStepPrMeoClock;

  double max_err = 0.0;
  for (Eigen::Index sys_idx = 0; sys_idx < 2; ++sys_idx) {
    const fgo::PseudorangeFactor factor(
        gtsam::Symbol('x', 0), gtsam::Symbol('c', 0), makePrModel(s, sys_idx, local_range), noise);
    gtsam::Matrix H1_ana, H2_ana;
    (void)factor.evaluateError(pose, clock, fgo::detail::bindOptionalMatrix(H1_ana),
                               fgo::detail::bindOptionalMatrix(H2_ana));

    auto fn = [&](const gtsam::Pose3& p, const gtsam::Vector3& c) {
      return factor.evaluateError(p, gtsam::Vector(c));
    };
    const gtsam::Matrix H1_num = gtsam::numericalDerivative21<gtsam::Vector, gtsam::Pose3, gtsam::Vector3>(
        fn, pose, clock3, step_pose);
    const gtsam::Matrix H2_num = gtsam::numericalDerivative22<gtsam::Vector, gtsam::Pose3, gtsam::Vector3>(
        fn, pose, clock3, step_clk);
    max_err = std::max(max_err, (H1_ana - H1_num).cwiseAbs().maxCoeff());
    max_err = std::max(max_err, (H2_ana - H2_num).cwiseAbs().maxCoeff());
  }
  return max_err;
}

double checkGtsamDopplerJacobians() {
  const TestScenario s = makeScenario();
  const gtsam::Pose3 pose(gtsam::Rot3(s.R_body_to_enu), s.pos_enu);
  const gtsam::Vector3 vel = s.vel_enu;
  const gtsam::imuBias::ConstantBias bias(s.accel_bias, s.gyro_bias);
  const gtsam::Vector3 clock3 = s.clock_k;
  const gtsam::Vector clock = s.clock_k;
  const auto noise = gtsam::noiseModel::Isotropic::Sigma(1, 0.2);

  const fgo::DopplerFactor factor(
      gtsam::Symbol('x', 0), gtsam::Symbol('v', 0), gtsam::Symbol('b', 0), gtsam::Symbol('c', 0),
      makeDopModel(s), noise);

  gtsam::Matrix H1_ana, H2_ana, H3_ana, H4_ana;
  (void)factor.evaluateError(pose, vel, bias, clock, fgo::detail::bindOptionalMatrix(H1_ana),
                             fgo::detail::bindOptionalMatrix(H2_ana),
                             fgo::detail::bindOptionalMatrix(H3_ana),
                             fgo::detail::bindOptionalMatrix(H4_ana));

  auto fn = [&](const gtsam::Pose3& p, const gtsam::Vector3& v,
                const gtsam::imuBias::ConstantBias& b, const gtsam::Vector3& c) {
    return factor.evaluateError(p, v, b, gtsam::Vector(c));
  };
  const gtsam::Matrix H1_num = gtsam::numericalDerivative41<
      gtsam::Vector, gtsam::Pose3, gtsam::Vector3, gtsam::imuBias::ConstantBias, gtsam::Vector3>(
      fn, pose, vel, bias, clock3, 1e-5);
  const gtsam::Matrix H2_num = gtsam::numericalDerivative42<
      gtsam::Vector, gtsam::Pose3, gtsam::Vector3, gtsam::imuBias::ConstantBias, gtsam::Vector3>(
      fn, pose, vel, bias, clock3, 1e-5);
  const gtsam::Matrix H3_num = gtsam::numericalDerivative43<
      gtsam::Vector, gtsam::Pose3, gtsam::Vector3, gtsam::imuBias::ConstantBias, gtsam::Vector3>(
      fn, pose, vel, bias, clock3, 1e-5);
  const gtsam::Matrix H4_num = gtsam::numericalDerivative44<
      gtsam::Vector, gtsam::Pose3, gtsam::Vector3, gtsam::imuBias::ConstantBias, gtsam::Vector3>(
      fn, pose, vel, bias, clock3, 1e-5);

  double max_err = (H1_ana - H1_num).cwiseAbs().maxCoeff();
  max_err = std::max(max_err, (H2_ana - H2_num).cwiseAbs().maxCoeff());
  max_err = std::max(max_err, (H3_ana - H3_num).cwiseAbs().maxCoeff());
  max_err = std::max(max_err, (H4_ana - H4_num).cwiseAbs().maxCoeff());
  return max_err;
}

double checkGtsamClockJacobians() {
  const TestScenario s = makeScenario();
  const auto factor = fgo::ClockBetweenFactor::makeWithResetDetection(
      gtsam::Symbol('c', 0), gtsam::Symbol('c', 1), 2, s.dt_s, 0.0);
  const gtsam::Vector3 c0_3 = s.clock_k;
  const gtsam::Vector3 c1_3 = s.clock_k1;
  const gtsam::Vector c0 = s.clock_k;
  const gtsam::Vector c1 = s.clock_k1;

  gtsam::Matrix H1_ana, H2_ana;
  (void)factor.evaluateError(c0, c1, fgo::detail::bindOptionalMatrix(H1_ana),
                             fgo::detail::bindOptionalMatrix(H2_ana));

  auto fn = [&](const gtsam::Vector3& a, const gtsam::Vector3& b) {
    return factor.evaluateError(gtsam::Vector(a), gtsam::Vector(b));
  };
  const gtsam::Matrix H1_num = gtsam::numericalDerivative21<gtsam::Vector, gtsam::Vector3, gtsam::Vector3>(
      fn, c0_3, c1_3, 1e-5);
  const gtsam::Matrix H2_num = gtsam::numericalDerivative22<gtsam::Vector, gtsam::Vector3, gtsam::Vector3>(
      fn, c0_3, c1_3, 1e-5);
  return std::max((H1_ana - H1_num).cwiseAbs().maxCoeff(),
                  (H2_ana - H2_num).cwiseAbs().maxCoeff());
}

bool checkGtsamImuBiasTopology() {
  auto params = gtsam::PreintegrationParams::MakeSharedU(9.81);
  params->setAccelerometerCovariance(Eigen::Matrix3d::Identity() * 1e-2);
  params->setGyroscopeCovariance(Eigen::Matrix3d::Identity() * 1e-4);
  params->setIntegrationCovariance(Eigen::Matrix3d::Identity() * 1e-8);
  gtsam::PreintegratedImuMeasurements pim(params);
  pim.integrateMeasurement(Eigen::Vector3d(0.0, 0.0, 9.81), Eigen::Vector3d::Zero(), 0.1);

  const fgo::ImuBiasRwConfig rw_cfg;
  const auto nom_noise = fgo::makeBiasRandomWalkNoise(rw_cfg, 1.0, false);
  const auto alert_noise = fgo::makeBiasRandomWalkNoise(rw_cfg, 1.0, true);
  if ((alert_noise->sigmas() - nom_noise->sigmas() * rw_cfg.alert_rw_scale).cwiseAbs().maxCoeff() >
      1e-12) {
    return false;
  }

  gtsam::NonlinearFactorGraph g_nom;
  fgo::addImuAndBiasFactors(g_nom, gtsam::Symbol('x', 0), gtsam::Symbol('v', 0),
                            gtsam::Symbol('x', 1), gtsam::Symbol('v', 1),
                            gtsam::Symbol('b', 0), gtsam::Symbol('b', 1),
                            pim, rw_cfg, 1.0, false, nullptr);
  if (g_nom.size() != 2) return false;
  if (!std::dynamic_pointer_cast<gtsam::ImuFactor>(g_nom[0])) return false;
  if (!std::dynamic_pointer_cast<gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>>(g_nom[1])) {
    return false;
  }

  gtsam::NonlinearFactorGraph g_alert;
  const gtsam::imuBias::ConstantBias anchor;
  fgo::addImuAndBiasFactors(g_alert, gtsam::Symbol('x', 0), gtsam::Symbol('v', 0),
                            gtsam::Symbol('x', 1), gtsam::Symbol('v', 1),
                            gtsam::Symbol('b', 0), gtsam::Symbol('b', 1),
                            pim, rw_cfg, 1.0, true, &anchor);
  if (g_alert.size() != 3) return false;
  if (!std::dynamic_pointer_cast<gtsam::PriorFactor<gtsam::imuBias::ConstantBias>>(g_alert[2])) {
    return false;
  }
  return true;
}
#endif  // FGO_HAS_GTSAM

}  // namespace

#ifdef FGO_USE_GTEST

TEST(FactorsI1, PseudorangeLocalRangeJacobians) {
  const double err = checkPseudorangeStandalone(/*local_range=*/true);
  EXPECT_LT(err, kJacTol) << "max_err=" << err;
}

TEST(FactorsI1, PseudorangeStandaloneJacobians) {
  const double err = checkPseudorangeStandalone(/*local_range=*/false);
  EXPECT_LT(err, kJacTol) << "max_err=" << err;
}

TEST(FactorsI1, DopplerStandaloneJacobians) {
  const double err = checkDopplerStandalone();
  EXPECT_LT(err, kJacTol) << "max_err=" << err;
}

TEST(FactorsI1, DopplerSagnacRangeRateConsistency) {
  double err = 0.0;
  EXPECT_TRUE(checkSagnacRangeRateConsistency(err)) << "err=" << err;
}

TEST(FactorsI1, ClockTransitionStandaloneJacobians) {
  const double err = checkClockStandalone();
  EXPECT_LT(err, kJacTol) << "max_err=" << err;
}

TEST(ClockFactor, UbloxResetVarianceInflation) {
  EXPECT_TRUE(checkClockResetInflation());
}

#ifdef FGO_HAS_GTSAM
TEST(FactorsI1Gtsam, PseudorangeLocalRangeNumericalDerivative) {
  const double err = checkGtsamPseudorangeJacobians(/*local_range=*/true);
  EXPECT_LT(err, kJacTol) << "max_err=" << err;
}

TEST(FactorsI1Gtsam, PseudorangeNumericalDerivative) {
  const double err = checkGtsamPseudorangeJacobians(/*local_range=*/false);
  EXPECT_LT(err, kJacTol) << "max_err=" << err;
}

TEST(FactorsI1Gtsam, DopplerNumericalDerivative) {
  const double err = checkGtsamDopplerJacobians();
  EXPECT_LT(err, kJacTol) << "max_err=" << err;
}

TEST(FactorsI1Gtsam, ClockBetweenNumericalDerivative) {
  const double err = checkGtsamClockJacobians();
  EXPECT_LT(err, kJacTol) << "max_err=" << err;
}

TEST(ImuTopologyGtsam, ImuFactorPlusExplicitBetweenFactor) {
  EXPECT_TRUE(checkGtsamImuBiasTopology());
}
#endif  // FGO_HAS_GTSAM

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

#else

int main() {
  int failures = 0;
  auto check = [&](const char* name, bool ok, double err = -1.0) {
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << name;
    if (err >= 0.0) {
      std::cout << " (max_err=" << err << ")";
    }
    std::cout << "\n";
    if (!ok) ++failures;
  };

  const double pr_loc_err = checkPseudorangeStandalone(/*local_range=*/true);
  check("PseudorangeLocalRangeJacobians", pr_loc_err < kJacTol, pr_loc_err);

  const double pr_err = checkPseudorangeStandalone(/*local_range=*/false);
  check("PseudorangeStandaloneJacobians", pr_err < kJacTol, pr_err);

  const double dop_err = checkDopplerStandalone();
  check("DopplerStandaloneJacobians", dop_err < kJacTol, dop_err);

  double sag_err = 0.0;
  const bool sag_ok = checkSagnacRangeRateConsistency(sag_err);
  check("DopplerSagnacRangeRateConsistency", sag_ok, sag_err);

  const double clk_err = checkClockStandalone();
  check("ClockTransitionStandaloneJacobians", clk_err < kJacTol, clk_err);

  check("ClockFactor.UbloxResetVarianceInflation", checkClockResetInflation());

#ifdef FGO_HAS_GTSAM
  const double g_pr_loc = checkGtsamPseudorangeJacobians(/*local_range=*/true);
  check("GtsamPseudorangeLocalRangeNumericalDerivative", g_pr_loc < kJacTol, g_pr_loc);

  const double g_pr = checkGtsamPseudorangeJacobians(/*local_range=*/false);
  check("GtsamPseudorangeNumericalDerivative", g_pr < kJacTol, g_pr);

  const double g_dop = checkGtsamDopplerJacobians();
  check("GtsamDopplerNumericalDerivative", g_dop < kJacTol, g_dop);

  const double g_clk = checkGtsamClockJacobians();
  check("GtsamClockBetweenNumericalDerivative", g_clk < kJacTol, g_clk);

  check("GtsamImuFactorPlusExplicitBetweenFactor", checkGtsamImuBiasTopology());
#endif

  return failures == 0 ? 0 : 1;
}

#endif  // FGO_USE_GTEST
