#pragma once

#include <algorithm>
#include <cmath>

namespace fgo {

/// Physical elevation-dependent sigma floor [m] (SPEC.md Invariant I3).
inline double elevationSigmaFloor(double el_rad, double sigma0 = 1.0, double a = 0.3,
                                  double b = 0.3) {
  constexpr double kMinElRad = 5.0 * 3.14159265358979323846 / 180.0;
  constexpr double kMaxElRad = 0.5 * 3.14159265358979323846;
  const double el = std::clamp(el_rad, kMinElRad, kMaxElRad);
  const double s = std::sin(el);
  return sigma0 * std::sqrt(a * a + (b / s) * (b / s));
}

/// Monotone clamp preventing ML predictions from shrinking sigma below floor (I3).
inline double clampSigma(double sigma_hat, double el_rad, double sigma_max_m = 100.0) {
  const double floor_m = elevationSigmaFloor(el_rad);
  if (!std::isfinite(sigma_hat)) return std::max(sigma_max_m, floor_m);
  return std::clamp(sigma_hat, floor_m, std::max(sigma_max_m, floor_m));
}

/// Enforce conformal inflation scale s >= 1.0 (I5).
inline double clampConformalScale(double scale, double min_scale = 1.0, double max_scale = 10.0) {
  const double lo = std::max(1.0, min_scale);
  if (!std::isfinite(scale)) return lo;
  return std::clamp(scale, lo, std::max(lo, max_scale));
}

}  // namespace fgo
