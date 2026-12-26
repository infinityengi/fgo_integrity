// Copyright 2026 Om Prakash Sahu
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cmath>

namespace fgo {

/// Physical floor and safety-clamp parameters (SPEC.md Invariants I3, I5).
struct SafetyClampConfig {
  double sigma0{1.0};
  double a{0.3};
  double b{0.3};
  double min_el_deg{5.0};
  double sigma_max_m{100.0};
  double p_fault_min{1.0e-5};
  double p_fault_max{1.0e-2};
  double conformal_scale_min{1.0};
  double conformal_scale_max{100.0};
};

/// Monotone-clamped per-satellite uncertainty and fault prior (Invariant I3).
struct ClampedUncertainty {
  double sigma_pr_m{1.0};
  double p_fault{1.0e-5};
  double sigma_floor_m{1.0};
};

/// Physical elevation-dependent sigma floor [m] (SPEC.md Invariant I3).
inline double elevationSigmaFloor(double el_rad, double sigma0 = 1.0, double a = 0.3,
                                  double b = 0.3, double min_el_deg = 5.0) {
  constexpr double kPi = 3.14159265358979323846;
  const double min_el_rad = std::clamp(min_el_deg, 1.0, 89.0) * kPi / 180.0;
  const double max_el_rad = 0.5 * kPi;
  // Non-finite elevation conservatively falls back to horizon floor (largest sigma floor).
  const double el = std::isfinite(el_rad) ? std::clamp(el_rad, min_el_rad, max_el_rad) : min_el_rad;
  const double s = std::sin(el);
  return sigma0 * std::sqrt(a * a + (b / s) * (b / s));
}

/// Overload of elevationSigmaFloor using SafetyClampConfig.
inline double elevationSigmaFloor(double el_rad, const SafetyClampConfig& cfg) {
  return elevationSigmaFloor(el_rad, cfg.sigma0, cfg.a, cfg.b, cfg.min_el_deg);
}

/// Monotone clamp preventing ML predictions from shrinking sigma below floor (I3).
/// Non-finite inputs (NaN, +/-Inf) fall back conservatively to max(sigma_max_m, floor_m).
inline double clampSigma(double sigma_hat, double el_rad, double sigma_max_m = 100.0) {
  const double floor_m = elevationSigmaFloor(el_rad);
  const double hi = std::max(sigma_max_m, floor_m);
  if (!std::isfinite(sigma_hat)) return hi;
  return std::clamp(sigma_hat, floor_m, hi);
}

/// Monotone sigma clamp with full SafetyClampConfig (I3).
inline double clampSigma(double sigma_hat, double el_rad, const SafetyClampConfig& cfg) {
  const double floor_m = elevationSigmaFloor(el_rad, cfg);
  const double hi = std::max(cfg.sigma_max_m, floor_m);
  if (!std::isfinite(sigma_hat)) return hi;
  return std::clamp(sigma_hat, floor_m, hi);
}

/// Monotone clamp preventing ML predictions from shrinking fault prior below p_fault_min (I3).
/// Non-finite inputs (NaN, +/-Inf) fall back conservatively to p_fault_max.
inline double clampFaultPrior(double p_fault_hat, double p_fault_min = 1.0e-5,
                              double p_fault_max = 1.0e-2) {
  const double lo = std::clamp(p_fault_min, 1.0e-12, 0.5);
  const double hi = std::clamp(std::max(lo, p_fault_max), lo, 0.5);
  if (!std::isfinite(p_fault_hat)) return hi;
  return std::clamp(p_fault_hat, lo, hi);
}

/// Monotone clamp for both per-satellite sigma and fault prior (I3).
inline ClampedUncertainty clampMlPrediction(double sigma_hat, double p_fault_hat, double el_rad,
                                            const SafetyClampConfig& cfg = SafetyClampConfig{}) {
  ClampedUncertainty out;
  out.sigma_floor_m = elevationSigmaFloor(el_rad, cfg);
  out.sigma_pr_m = clampSigma(sigma_hat, el_rad, cfg);
  out.p_fault = clampFaultPrior(p_fault_hat, cfg.p_fault_min, cfg.p_fault_max);
  return out;
}

/// Numerically stable sigmoid returning NaN on non-finite NaN so caller clamps conservatively.
inline double safeSigmoid(double x) {
  if (std::isnan(x)) return x;
  if (x >= 0.0) {
    const double e = std::exp(-x);
    return 1.0 / (1.0 + e);
  }
  const double e = std::exp(x);
  return e / (1.0 + e);
}

/// Enforce conformal inflation scale s >= 1.0 (I5).
inline double clampConformalScale(double scale, double min_scale = 1.0, double max_scale = 10.0) {
  const double lo = std::max(1.0, min_scale);
  if (!std::isfinite(scale)) return lo;
  return std::clamp(scale, lo, std::max(lo, max_scale));
}

}  // namespace fgo
