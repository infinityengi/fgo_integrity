#pragma once

#include <Eigen/Core>
#include "fgo_integrity/types.hpp"

namespace fgo {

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

}  // namespace fgo
