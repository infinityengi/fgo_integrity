#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <vector>

namespace fgo {

struct SatKey {
  uint8_t sys{0};
  uint8_t prn{0};
  uint8_t signal{0};
  bool operator==(const SatKey&) const = default;
};

struct GnssObs {
  SatKey key{};
  double pseudorange_m{0.0};
  double doppler_hz{0.0};
  float cn0_dbhz{0.0F};
  float elevation_rad{0.0F};
  float azimuth_rad{0.0F};
  float locktime_s{0.0F};
  double sigma_pr_m{1.0};
  double sigma_dop_mps{0.2};
  double p_fault{1e-5};
  bool excluded{false};
};

struct PLResult {
  double hpl_m{0.0};
  double vpl_m{0.0};
  double pl_e_m{0.0};
  double pl_n_m{0.0};
  double hpl_gauss_m{0.0};
  double conformal_scale{1.0};
  double p_nm{0.0};
  bool alarm{false};
  bool available{false};
  int worst_idx{-1};
};

}  // namespace fgo
