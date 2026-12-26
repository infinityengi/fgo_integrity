#pragma once

#include <Eigen/Core>
#include <Eigen/Dense>
#include "fgo_integrity/types.hpp"

namespace fgo {

/// Subset Woodbury downdate on joint (Pose3, Clock) marginal covariance P0.
///
/// SPEC.md Errata Fix #3:
///   S     = R_sub - H_sub * P0 * H_sub^T
///   P_sub = P0 + P0 * H_sub^T * S^{-1} * H_sub * P0
///   dx    = +P_sub * H_sub^T * R_sub^{-1} * e_sub   (for e = h(x_hat) - z)
///
/// Returns false if S fails SPD check (mode unmonitorable).
inline bool woodburyDowndate(const Eigen::MatrixXd& P0, const Eigen::MatrixXd& H_sub,
                             const Eigen::MatrixXd& R_sub, const Eigen::VectorXd& residual_sub,
                             Eigen::MatrixXd& P_sub, Eigen::VectorXd& dx_sub,
                             double min_spd_eig = 1e-9) {
  const Eigen::MatrixXd P0_sym = 0.5 * (P0 + P0.transpose());
  Eigen::MatrixXd S = R_sub - H_sub * P0_sym * H_sub.transpose();
  S = 0.5 * (S + S.transpose());

  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(S);
  if (es.info() != Eigen::Success || es.eigenvalues().minCoeff() <= min_spd_eig) {
    return false;
  }

  const Eigen::MatrixXd HP0 = H_sub * P0_sym;
  P_sub = P0_sym + HP0.transpose() * S.ldlt().solve(HP0);
  P_sub = 0.5 * (P_sub + P_sub.transpose());
  dx_sub = P_sub * (H_sub.transpose() * R_sub.ldlt().solve(residual_sub));
  return true;
}

}  // namespace fgo
