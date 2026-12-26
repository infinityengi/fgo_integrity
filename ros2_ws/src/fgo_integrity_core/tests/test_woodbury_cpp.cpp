#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "fgo_integrity/safety_clamp.hpp"
#include "fgo_integrity/woodbury_monitor.hpp"

#if defined(FGO_HAS_GTEST) || __has_include(<gtest/gtest.h>)
#include <gtest/gtest.h>
#define FGO_USE_GTEST 1
#else
#define FGO_USE_GTEST 0
#endif

namespace {

// Helper: build a well-conditioned positive-definite joint (Pose3 tangent 6 + clock 2) problem
// mirroring SPEC.md §4.1-§4.2 with residual convention e = h(x_hat) - z.
struct LinearProblem {
  int dim{0};
  int num_meas{0};
  Eigen::MatrixXd Lambda_prior;
  Eigen::VectorXd x_prior;
  Eigen::MatrixXd H;
  Eigen::MatrixXd R;
  Eigen::VectorXd z;
  Eigen::MatrixXd P0;
  Eigen::VectorXd x0;
  Eigen::VectorXd res0;
};

LinearProblem makeJointPoseClockProblem(std::uint32_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::uniform_real_distribution<double> sigma_dist(0.8, 3.0);

  constexpr int kPoseDim = 6;   // [rot(3), trans(3)] body-frame right tangent
  constexpr int kClockDim = 2;  // [bias_gps, bias_gal]
  constexpr int kDim = kPoseDim + kClockDim;
  constexpr int kMeas = 12;

  LinearProblem prob;
  prob.dim = kDim;
  prob.num_meas = kMeas;

  Eigen::VectorXd prior_diag(kDim);
  prior_diag << 4.0, 4.0, 3.5, 0.5, 0.5, 0.3, 0.15, 0.15;
  prob.Lambda_prior = prior_diag.asDiagonal();

  prob.x_prior.resize(kDim);
  Eigen::VectorXd x_true(kDim);
  for (int i = 0; i < kDim; ++i) {
    prob.x_prior(i) = 0.2 * normal(rng);
    x_true(i) = 0.5 * normal(rng);
  }

  prob.H = Eigen::MatrixXd::Zero(kMeas, kDim);
  prob.R = Eigen::MatrixXd::Zero(kMeas, kMeas);
  prob.z.resize(kMeas);

  for (int i = 0; i < kMeas; ++i) {
    Eigen::Vector3d u(normal(rng), normal(rng), normal(rng));
    u.normalize();
    // Synthetic lever-arm coupling in rotation tangent + LOS in translation tangent
    const Eigen::Vector3d lever_arm(0.45, -0.25, 0.65);
    prob.H.block<1, 3>(i, 0) = (-u.cross(lever_arm)).transpose();
    prob.H.block<1, 3>(i, 3) = -u.transpose();
    // Alternating constellation clock columns (GPS / Galileo)
    const int sys = i % kClockDim;
    prob.H(i, kPoseDim + sys) = 1.0;

    const double sigma = sigma_dist(rng);
    prob.R(i, i) = sigma * sigma;
    prob.z(i) = prob.H.row(i).dot(x_true) + sigma * normal(rng);
  }

  const Eigen::MatrixXd R_inv_H = prob.R.ldlt().solve(prob.H);
  const Eigen::MatrixXd Lambda0 = prob.Lambda_prior + prob.H.transpose() * R_inv_H;
  prob.P0 = Lambda0.ldlt().solve(Eigen::MatrixXd::Identity(kDim, kDim));
  prob.P0 = 0.5 * (prob.P0 + prob.P0.transpose());
  const Eigen::VectorXd rhs0 =
      prob.Lambda_prior * prob.x_prior + prob.H.transpose() * prob.R.ldlt().solve(prob.z);
  prob.x0 = Lambda0.ldlt().solve(rhs0);
  prob.res0 = prob.H * prob.x0 - prob.z;
  return prob;
}

void exactSubsetResolve(const LinearProblem& prob, const std::vector<int>& drop_indices,
                        Eigen::MatrixXd& P_exact, Eigen::VectorXd& x_exact) {
  std::vector<bool> keep(static_cast<std::size_t>(prob.num_meas), true);
  for (int idx : drop_indices) {
    keep[static_cast<std::size_t>(idx)] = false;
  }

  int m_keep = 0;
  for (bool k : keep) {
    if (k) {
      ++m_keep;
    }
  }

  Eigen::MatrixXd Hk(m_keep, prob.dim);
  Eigen::MatrixXd Rk = Eigen::MatrixXd::Zero(m_keep, m_keep);
  Eigen::VectorXd zk(m_keep);

  int row = 0;
  for (int i = 0; i < prob.num_meas; ++i) {
    if (!keep[static_cast<std::size_t>(i)]) {
      continue;
    }
    Hk.row(row) = prob.H.row(i);
    Rk(row, row) = prob.R(i, i);
    zk(row) = prob.z(i);
    ++row;
  }

  const Eigen::MatrixXd Lambda_k = prob.Lambda_prior + Hk.transpose() * Rk.ldlt().solve(Hk);
  P_exact = Lambda_k.ldlt().solve(Eigen::MatrixXd::Identity(prob.dim, prob.dim));
  P_exact = 0.5 * (P_exact + P_exact.transpose());
  const Eigen::VectorXd rhs_k =
      prob.Lambda_prior * prob.x_prior + Hk.transpose() * Rk.ldlt().solve(zk);
  x_exact = Lambda_k.ldlt().solve(rhs_k);
}

void extractSubset(const LinearProblem& prob, const std::vector<int>& drop_indices,
                   Eigen::MatrixXd& H_sub, Eigen::MatrixXd& R_sub, Eigen::VectorXd& e_sub) {
  const int k = static_cast<int>(drop_indices.size());
  H_sub.resize(k, prob.dim);
  R_sub = Eigen::MatrixXd::Zero(k, k);
  e_sub.resize(k);
  for (int r = 0; r < k; ++r) {
    const int idx = drop_indices[static_cast<std::size_t>(r)];
    H_sub.row(r) = prob.H.row(idx);
    R_sub(r, r) = prob.R(idx, idx);
    e_sub(r) = prob.res0(idx);
  }
}

bool checkWoodburySingleDualAndConstellation(double& max_cov_err, double& max_dx_err) {
  const LinearProblem prob = makeJointPoseClockProblem(20260416U);
  max_cov_err = 0.0;
  max_dx_err = 0.0;

  // Single-satellite exclusions
  for (int i = 0; i < prob.num_meas; ++i) {
    const std::vector<int> drop{i};
    Eigen::MatrixXd H_sub, R_sub, P_exact, P_w;
    Eigen::VectorXd e_sub, x_exact, dx_w;
    extractSubset(prob, drop, H_sub, R_sub, e_sub);
    exactSubsetResolve(prob, drop, P_exact, x_exact);

    if (!fgo::woodburyDowndate(prob.P0, H_sub, R_sub, e_sub, P_w, dx_w)) {
      return false;
    }
    max_cov_err = std::max(max_cov_err, (P_w - P_exact).cwiseAbs().maxCoeff());
    max_dx_err = std::max(max_dx_err, ((prob.x0 + dx_w) - x_exact).cwiseAbs().maxCoeff());
  }

  // Dual-satellite exclusions (cross-constellation and same-constellation)
  const std::vector<std::vector<int>> multi_drops{{0, 5}, {1, 7}, {2, 4, 9}, {0, 2, 4, 6, 8}};
  for (const auto& drop : multi_drops) {
    Eigen::MatrixXd H_sub, R_sub, P_exact, P_w;
    Eigen::VectorXd e_sub, x_exact, dx_w;
    extractSubset(prob, drop, H_sub, R_sub, e_sub);
    exactSubsetResolve(prob, drop, P_exact, x_exact);

    if (!fgo::woodburyDowndate(prob.P0, H_sub, R_sub, e_sub, P_w, dx_w)) {
      return false;
    }
    max_cov_err = std::max(max_cov_err, (P_w - P_exact).cwiseAbs().maxCoeff());
    max_dx_err = std::max(max_dx_err, ((prob.x0 + dx_w) - x_exact).cwiseAbs().maxCoeff());
  }

  return max_cov_err < 1e-9 && max_dx_err < 1e-9;
}

bool checkWoodburyRejectsNonSpdMode() {
  // Unmonitorable subset: removing a measurement with zero prior information makes S singular/<=0.
  Eigen::MatrixXd P0 = Eigen::MatrixXd::Identity(4, 4) * 100.0;
  Eigen::MatrixXd H_sub(1, 4);
  H_sub << 1.0, 0.0, 0.0, 0.0;
  Eigen::MatrixXd R_sub(1, 1);
  R_sub << 1.0;  // S = 1 - 100 = -99 <= 0
  Eigen::VectorXd e_sub(1);
  e_sub << 0.5;
  Eigen::MatrixXd P_sub;
  Eigen::VectorXd dx_sub;
  return !fgo::woodburyDowndate(P0, H_sub, R_sub, e_sub, P_sub, dx_sub);
}

bool checkSafetyClampsI3I5() {
  constexpr double kPi = 3.14159265358979323846;
  const std::vector<double> elevations_deg{5.0, 15.0, 30.0, 45.0, 70.0, 90.0};

  // Floor decreases monotonically with elevation and matches zenith lower bound.
  double prev_floor = std::numeric_limits<double>::infinity();
  for (double el_deg : elevations_deg) {
    const double el_rad = el_deg * kPi / 180.0;
    const double fl = fgo::elevationSigmaFloor(el_rad);
    if (!(std::isfinite(fl) && fl > 0.0 && fl <= prev_floor + 1e-12)) {
      return false;
    }
    prev_floor = fl;

    // Invariant I3: adversarial ML sigma predictions can never drop below elevation floor.
    const std::vector<double> adversarial_sigmas{
        -100.0, -1e-6, 0.0, 1e-9, 0.1 * fl, fl, 2.5, 500.0,
        std::numeric_limits<double>::quiet_NaN(),
        -std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
    };
    for (double s_hat : adversarial_sigmas) {
      const double clamped = fgo::clampSigma(s_hat, el_rad, 100.0);
      if (!std::isfinite(clamped) || clamped < fl || clamped > std::max(100.0, fl)) {
        return false;
      }
    }
  }

  // Elevation clamping outside [5 deg, 90 deg]
  if (std::abs(fgo::elevationSigmaFloor(0.0) - fgo::elevationSigmaFloor(5.0 * kPi / 180.0)) >
      1e-12) {
    return false;
  }
  if (std::abs(fgo::elevationSigmaFloor(1.2 * kPi) - fgo::elevationSigmaFloor(0.5 * kPi)) >
      1e-12) {
    return false;
  }

  // Invariant I5: conformal inflation scale never shrinks below 1.0.
  const std::vector<double> adversarial_scales{
      -5.0, 0.0, 0.25, 0.999999, 1.0, 1.5, 10.0, 25.0,
      std::numeric_limits<double>::quiet_NaN(),
      -std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::infinity(),
  };
  for (double sc : adversarial_scales) {
    const double clamped = fgo::clampConformalScale(sc, 1.0, 10.0);
    if (!std::isfinite(clamped) || clamped < 1.0 || clamped > 10.0) {
      return false;
    }
  }
  // Even if caller passes min_scale < 1.0, clampConformalScale enforces >= 1.0.
  if (fgo::clampConformalScale(0.5, 0.2, 5.0) < 1.0) {
    return false;
  }
  return true;
}

}  // namespace

#if FGO_USE_GTEST

TEST(WoodburyInvariantI2, MatchesFullLinearResolveSingleDualAndMulti) {
  double max_cov_err = 0.0;
  double max_dx_err = 0.0;
  ASSERT_TRUE(checkWoodburySingleDualAndConstellation(max_cov_err, max_dx_err))
      << "max_cov_err=" << max_cov_err << " max_dx_err=" << max_dx_err;
  EXPECT_LT(max_cov_err, 1e-9);
  EXPECT_LT(max_dx_err, 1e-9);
}

TEST(WoodburyInvariantI2, RejectsNonSpdInnovationCovariance) {
  EXPECT_TRUE(checkWoodburyRejectsNonSpdMode());
}

TEST(SafetyClampsInvariantsI3I5, EnforcesElevationFloorAndConformalLowerBound) {
  EXPECT_TRUE(checkSafetyClampsI3I5());
}

#else

int main() {
  double max_cov_err = 0.0;
  double max_dx_err = 0.0;
  const bool ok_woodbury = checkWoodburySingleDualAndConstellation(max_cov_err, max_dx_err);
  const bool ok_non_spd = checkWoodburyRejectsNonSpdMode();
  const bool ok_clamps = checkSafetyClampsI3I5();

  std::cout << "[test_woodbury_cpp] max_cov_err=" << max_cov_err
            << " max_dx_err=" << max_dx_err
            << " woodbury_i2=" << (ok_woodbury ? "PASS" : "FAIL")
            << " non_spd_reject=" << (ok_non_spd ? "PASS" : "FAIL")
            << " clamps_i3_i5=" << (ok_clamps ? "PASS" : "FAIL") << "\n";

  return (ok_woodbury && ok_non_spd && ok_clamps) ? 0 : 1;
}

#endif
