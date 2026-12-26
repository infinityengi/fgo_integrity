// Copyright 2026 Om Prakash Sahu
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <Eigen/Core>
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <map>
#include <vector>

#include "fgo_integrity/safety_clamp.hpp"
#include "fgo_integrity/woodbury_monitor.hpp"

namespace fgo {

/// ARAIM risk budget, thresholds, and state-indexing configuration (SPEC.md §4).
struct AraimConfig {
  double phmi_h = 1e-5;
  double phmi_v = 1e-5;
  double p_fa_h = 1e-3;
  double p_fa_v = 1e-3;
  double p_sat_default = 1e-5;
  double p_const_default = 1e-4;
  double p_thres = 4e-6;
  double b_nom_m = 0.75;
  double al_h_m = 3.0;
  double al_v_m = 5.0;
  double conformal_scale = 1.0;        // Uniform fallback scale (>= 1.0, I5)
  double conformal_scale_h = 1.0;      // Frozen horizontal split-conformal scale (>= 1.0, I5)
  double conformal_scale_v = 1.0;      // Frozen vertical split-conformal scale (>= 1.0, I5)
  double conformal_scale_max = 100.0;  // Upper bound for conformal scale clamping
  double min_spd_eig = 1e-9;
  int max_bisect_iters = 80;
  double pl_max_m = 200.0;
  bool monitor_constellations = true;
  int pos_state_offset = 3;  // Pose3 tangent is [rot(3), trans(3)]; 0 for pos+clock
};

/// Single-satellite or multi-satellite constellation fault hypothesis.
struct FaultHypothesis {
  bool is_constellation = false;
  int sys_id = -1;
  std::vector<int> obs_indices;
  double p_fault = 0.0;
};

/// Per-epoch solution-separation ARAIM protection levels and diagnostics.
struct AraimResult {
  double hpl = 0.0;
  double vpl = 0.0;
  double pl_e = 0.0;
  double pl_n = 0.0;
  double pl_u = 0.0;
  double hpl_unscaled = 0.0;
  double vpl_unscaled = 0.0;
  double p_nm = 0.0;
  double chi2_stat = 0.0;
  double max_ss_ratio = 0.0;
  int worst_obs_index = -1;
  int worst_constellation = -1;
  bool alarm = false;
  bool available = false;
  std::vector<double> ss_ratios;
  std::vector<Eigen::Vector3d> delta_enu;
  std::vector<Eigen::Vector3d> sigma_ss_enu;
};

/// Standard normal upper-tail survival function Q(x) = 1 - Phi(x).
inline double normalTailQ(double x) {
  return 0.5 * std::erfc(x / std::sqrt(2.0));
}

/// Inverse survival function Q^{-1}(p) via 60-iteration bisection on [0, 12].
inline double normalIsf(double p) {
  if (p <= 0.0) return 12.0;
  if (p >= 1.0) return -12.0;
  if (p > 0.5) return -normalIsf(1.0 - p);
  if (p == 0.5) return 0.0;

  double lo = 0.0;
  double hi = 12.0;
  for (int iter = 0; iter < 60; ++iter) {
    const double mid = 0.5 * (lo + hi);
    if (normalTailQ(mid) > p) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return 0.5 * (lo + hi);
}

/// Solve 1D Blanch et al. (2015) ARAIM protection-level equation via bisection.
inline double solveAxisPl(double sigma_0, double b_0,
                          const std::vector<double>& sigma_k,
                          const std::vector<double>& b_k,
                          const std::vector<double>& t_k,
                          const std::vector<double>& p_fault_k,
                          double phmi_axis, int max_iters = 80,
                          double pl_max_m = 200.0) {
  auto risk = [&](double pl) -> double {
    double r = 2.0 * normalTailQ((pl - b_0) / std::max(sigma_0, 1e-12));
    const std::size_t n_modes = sigma_k.size();
    for (std::size_t k = 0; k < n_modes; ++k) {
      r += p_fault_k[k] *
           normalTailQ((pl - t_k[k] - b_k[k]) / std::max(sigma_k[k], 1e-12));
    }
    return r;
  };

  double lo = 0.0;
  double hi = std::max(pl_max_m, b_0 + 10.0 * sigma_0);
  while (risk(hi) > phmi_axis && hi < 1e4) {
    hi *= 2.0;
  }

  for (int iter = 0; iter < max_iters; ++iter) {
    const double mid = 0.5 * (lo + hi);
    if (risk(mid) > phmi_axis) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return hi;
}

/// Evaluate single-sat and optional constellation fault modes via Woodbury SS-FDE.
///
/// SPEC.md §4 & Invariants I2, I4, I5:
///  - Downdates joint (Pose3, Clock) marginal covariance P0_joint.
///  - Extracts body-frame translation at rows [pos_state_offset .. +2] and
///    rotates dP_pos = R * (P_sub_pos - P0_pos) * R^T after subtraction.
///  - Composes horizontal PL radially: HPL = hypot(PL_E, PL_N).
///  - Applies clamped conformal inflation scale >= 1.0.
inline AraimResult computeAraimPl(
    const Eigen::MatrixXd& P0_joint, const Eigen::MatrixXd& H_all,
    const Eigen::VectorXd& sigmas, const Eigen::VectorXd& residuals,
    const Eigen::Matrix3d& R_body_to_enu,
    const std::vector<int>& sat_systems = {},
    const Eigen::VectorXd& p_faults = Eigen::VectorXd(),
    const AraimConfig& cfg = AraimConfig{}) {
  AraimResult res;
  const int m = static_cast<int>(H_all.rows());
  const int n = static_cast<int>(P0_joint.rows());
  const int off = cfg.pos_state_offset;

  res.ss_ratios.assign(static_cast<std::size_t>(std::max(m, 0)), 0.0);
  res.delta_enu.assign(static_cast<std::size_t>(std::max(m, 0)),
                       Eigen::Vector3d::Zero());
  res.sigma_ss_enu.assign(static_cast<std::size_t>(std::max(m, 0)),
                          Eigen::Vector3d::Zero());

  double chi2 = 0.0;
  for (int i = 0; i < m && i < sigmas.size() && i < residuals.size(); ++i) {
    const double z = residuals(i) / std::max(sigmas(i), 1e-6);
    chi2 += z * z;
  }
  res.chi2_stat = chi2;

  auto makeUnavailable = [&]() {
    res.hpl = cfg.pl_max_m;
    res.vpl = cfg.pl_max_m;
    res.pl_e = cfg.pl_max_m;
    res.pl_n = cfg.pl_max_m;
    res.pl_u = cfg.pl_max_m;
    res.hpl_unscaled = cfg.pl_max_m;
    res.vpl_unscaled = cfg.pl_max_m;
    res.p_nm = 1.0;
    res.available = false;
    res.alarm = false;
    return res;
  };

  if (m < 4 || n <= 0 || P0_joint.cols() != n || H_all.cols() != n ||
      sigmas.size() != m || residuals.size() != m || off < 0 || off + 3 > n) {
    return makeUnavailable();
  }

  Eigen::VectorXd pf = Eigen::VectorXd::Constant(m, cfg.p_sat_default);
  if (p_faults.size() == m) {
    pf = p_faults;
  }

  Eigen::VectorXd inv_r(m);
  for (int i = 0; i < m; ++i) {
    const double s = std::max(sigmas(i), 1e-6);
    inv_r(i) = 1.0 / (s * s);
  }

  // All-in-view ENU position covariance & nominal bias projection (SPEC.md §4.3)
  const Eigen::Matrix3d P0_pos = P0_joint.block<3, 3>(off, off);
  const Eigen::Matrix3d P0_pos_enu =
      R_body_to_enu * P0_pos * R_body_to_enu.transpose();
  Eigen::Vector3d sigma_0;
  for (int q = 0; q < 3; ++q) {
    sigma_0(q) = std::sqrt(std::max(P0_pos_enu(q, q), 1e-12));
  }

  const Eigen::MatrixXd P0_pos_enu_rows =
      R_body_to_enu * P0_joint.middleRows(off, 3);
  Eigen::Vector3d b_0 = Eigen::Vector3d::Zero();
  for (int j = 0; j < m; ++j) {
    const Eigen::Vector3d s_col =
        P0_pos_enu_rows * (H_all.row(j).transpose() * inv_r(j));
    b_0 += s_col.cwiseAbs() * cfg.b_nom_m;
  }

  // Build single-sat and optional constellation fault hypotheses
  std::vector<FaultHypothesis> hyps;
  hyps.reserve(static_cast<std::size_t>(m) + 4);
  const bool has_sys = (static_cast<int>(sat_systems.size()) == m);
  for (int i = 0; i < m; ++i) {
    FaultHypothesis h;
    h.is_constellation = false;
    h.sys_id = has_sys ? sat_systems[static_cast<std::size_t>(i)] : -1;
    h.obs_indices = {i};
    h.p_fault = pf(i);
    hyps.push_back(std::move(h));
  }

  if (cfg.monitor_constellations && has_sys) {
    std::map<int, std::vector<int>> groups;
    for (int i = 0; i < m; ++i) {
      groups[sat_systems[static_cast<std::size_t>(i)]].push_back(i);
    }
    if (groups.size() >= 2) {
      for (const auto& kv : groups) {
        const int c_size = static_cast<int>(kv.second.size());
        if (c_size >= 2 && (m - c_size) >= 4) {
          FaultHypothesis h;
          h.is_constellation = true;
          h.sys_id = kv.first;
          h.obs_indices = kv.second;
          h.p_fault = cfg.p_const_default;
          hyps.push_back(std::move(h));
        }
      }
    }
  }

  const double n_hyp = static_cast<double>(hyps.size());
  const double k_fa_h = normalIsf(cfg.p_fa_h / (4.0 * n_hyp));
  const double k_fa_v = normalIsf(cfg.p_fa_v / (2.0 * n_hyp));
  const Eigen::Vector3d k_fa(k_fa_h, k_fa_h, k_fa_v);

  std::vector<double> sigma_k[3];
  std::vector<double> b_k[3];
  std::vector<double> t_k[3];
  std::vector<double> pf_k;

  int monitorable_count = 0;
  double p_nm = 0.0;
  double best_obs_ratio = -1.0;
  double best_const_ratio = -1.0;
  double max_ratio = 0.0;

  std::vector<bool> excluded(static_cast<std::size_t>(m), false);

  for (const auto& h : hyps) {
    const int k = static_cast<int>(h.obs_indices.size());
    Eigen::MatrixXd H_sub(k, n);
    Eigen::MatrixXd R_sub = Eigen::MatrixXd::Zero(k, k);
    Eigen::VectorXd e_sub(k);
    for (int r = 0; r < k; ++r) {
      const int idx = h.obs_indices[static_cast<std::size_t>(r)];
      H_sub.row(r) = H_all.row(idx);
      const double s = std::max(sigmas(idx), 1e-6);
      R_sub(r, r) = s * s;
      e_sub(r) = residuals(idx);
    }

    Eigen::MatrixXd P_sub;
    Eigen::VectorXd dx_sub;
    if (!woodburyDowndate(P0_joint, H_sub, R_sub, e_sub, P_sub, dx_sub,
                          cfg.min_spd_eig)) {
      p_nm += h.p_fault;
      continue;
    }

    ++monitorable_count;
    // Rotate dP_pos AFTER subtracting P0_pos (SPEC.md §4.2)
    const Eigen::Matrix3d dP_pos =
        R_body_to_enu * (P_sub.block<3, 3>(off, off) - P0_pos) *
        R_body_to_enu.transpose();
    Eigen::Vector3d sig_ss;
    for (int q = 0; q < 3; ++q) {
      sig_ss(q) = std::sqrt(std::max(dP_pos(q, q), 1e-12));
    }

    const Eigen::Vector3d dx_enu = R_body_to_enu * dx_sub.segment<3>(off);
    const Eigen::Vector3d t_vec = k_fa.cwiseProduct(sig_ss);

    double ratio = 0.0;
    for (int q = 0; q < 3; ++q) {
      ratio = std::max(ratio, std::abs(dx_enu(q)) / std::max(t_vec(q), 1e-9));
    }
    max_ratio = std::max(max_ratio, ratio);

    if (!h.is_constellation) {
      const int idx = h.obs_indices[0];
      res.ss_ratios[static_cast<std::size_t>(idx)] = ratio;
      res.delta_enu[static_cast<std::size_t>(idx)] = dx_enu;
      res.sigma_ss_enu[static_cast<std::size_t>(idx)] = sig_ss;
      if (ratio > best_obs_ratio) {
        best_obs_ratio = ratio;
        res.worst_obs_index = idx;
      }
    } else if (ratio > best_const_ratio) {
      best_const_ratio = ratio;
      res.worst_constellation = h.sys_id;
    }

    const Eigen::Matrix3d P_sub_pos_enu =
        R_body_to_enu * P_sub.block<3, 3>(off, off) *
        R_body_to_enu.transpose();
    const Eigen::MatrixXd P_sub_pos_enu_rows =
        R_body_to_enu * P_sub.middleRows(off, 3);

    std::fill(excluded.begin(), excluded.end(), false);
    for (int idx : h.obs_indices) {
      excluded[static_cast<std::size_t>(idx)] = true;
    }
    Eigen::Vector3d bk_vec = Eigen::Vector3d::Zero();
    for (int j = 0; j < m; ++j) {
      if (excluded[static_cast<std::size_t>(j)]) continue;
      const Eigen::Vector3d s_col =
          P_sub_pos_enu_rows * (H_all.row(j).transpose() * inv_r(j));
      bk_vec += s_col.cwiseAbs() * cfg.b_nom_m;
    }

    for (int q = 0; q < 3; ++q) {
      sigma_k[q].push_back(std::sqrt(std::max(P_sub_pos_enu(q, q), 1e-12)));
      b_k[q].push_back(bk_vec(q));
      t_k[q].push_back(t_vec(q));
    }
    pf_k.push_back(h.p_fault);
  }

  if (monitorable_count == 0) {
    return makeUnavailable();
  }

  // Second-order unmonitored pair fault mass approximation
  for (int i = 0; i < m; ++i) {
    for (int j = i + 1; j < m; ++j) {
      p_nm += pf(i) * pf(j);
    }
  }

  const double total_phmi = cfg.phmi_h + cfg.phmi_v;
  const double nm_factor =
      std::max(0.05, 1.0 - std::min(p_nm, 0.95 * total_phmi) / total_phmi);
  const double phmi_axis[3] = {0.5 * cfg.phmi_h * nm_factor,
                               0.5 * cfg.phmi_h * nm_factor,
                               cfg.phmi_v * nm_factor};

  double pl_axes[3] = {0.0, 0.0, 0.0};
  for (int q = 0; q < 3; ++q) {
    pl_axes[q] = solveAxisPl(sigma_0(q), b_0(q), sigma_k[q], b_k[q], t_k[q],
                             pf_k, phmi_axis[q], cfg.max_bisect_iters,
                             cfg.pl_max_m);
  }

  const double hpl_raw = std::hypot(pl_axes[0], pl_axes[1]);
  const double vpl_raw = pl_axes[2];
  // Effective conformal scales (I5: both s_h >= 1.0 and s_v >= 1.0).
  // Preserves backward compatibility when only cfg.conformal_scale is set.
  const double raw_h =
      (cfg.conformal_scale_h == 1.0 && cfg.conformal_scale != 1.0) ? cfg.conformal_scale
                                                                   : cfg.conformal_scale_h;
  const double raw_v =
      (cfg.conformal_scale_v == 1.0 && cfg.conformal_scale != 1.0) ? cfg.conformal_scale
                                                                   : cfg.conformal_scale_v;
  const double scale_h = clampConformalScale(raw_h, 1.0, cfg.conformal_scale_max);
  const double scale_v = clampConformalScale(raw_v, 1.0, cfg.conformal_scale_max);

  res.hpl_unscaled = hpl_raw;
  res.vpl_unscaled = vpl_raw;
  res.pl_e = pl_axes[0] * scale_h;
  res.pl_n = pl_axes[1] * scale_h;
  res.pl_u = vpl_raw * scale_v;
  res.hpl = hpl_raw * scale_h;
  res.vpl = res.pl_u;
  res.p_nm = p_nm;
  res.max_ss_ratio = max_ratio;
  res.alarm = (max_ratio > 1.0);
  res.available = (res.hpl <= cfg.al_h_m && res.vpl <= cfg.al_v_m);
  return res;
}

/// Enforce monotone PL lower bound against the physical floor ARAIM solution (I3, I4, I5).
///
/// Guarantees HPL_M3 >= HPL_floor and VPL_M3 >= VPL_floor even under arbitrary
/// heteroscedastic ML sigma inflation (where downweighting one satellite can reduce
/// its single-mode T_k), while preserving radial HPL = hypot(PL_E, PL_N) and s_h, s_v >= 1.0.
inline void enforceAraimPlFloor(AraimResult& hybrid_res, const AraimResult& floor_res,
                                const AraimConfig& cfg) {
  const double raw_h =
      (cfg.conformal_scale_h == 1.0 && cfg.conformal_scale != 1.0) ? cfg.conformal_scale
                                                                   : cfg.conformal_scale_h;
  const double raw_v =
      (cfg.conformal_scale_v == 1.0 && cfg.conformal_scale != 1.0) ? cfg.conformal_scale
                                                                   : cfg.conformal_scale_v;
  const double scale_h = clampConformalScale(raw_h, 1.0, cfg.conformal_scale_max);
  const double scale_v = clampConformalScale(raw_v, 1.0, cfg.conformal_scale_max);

  const double hyb_e_raw = hybrid_res.pl_e / scale_h;
  const double hyb_n_raw = hybrid_res.pl_n / scale_h;
  const double hyb_u_raw = hybrid_res.vpl_unscaled;

  const double flr_e_raw = floor_res.pl_e;  // floor_res computed with scale=1.0
  const double flr_n_raw = floor_res.pl_n;
  const double flr_u_raw = floor_res.vpl_unscaled;

  const double pl_e_raw = std::max(hyb_e_raw, flr_e_raw);
  const double pl_n_raw = std::max(hyb_n_raw, flr_n_raw);
  const double pl_u_raw = std::max(hyb_u_raw, flr_u_raw);
  const double hpl_raw = std::max(std::hypot(pl_e_raw, pl_n_raw), floor_res.hpl_unscaled);

  hybrid_res.hpl_unscaled = hpl_raw;
  hybrid_res.vpl_unscaled = pl_u_raw;
  hybrid_res.pl_e = pl_e_raw * scale_h;
  hybrid_res.pl_n = pl_n_raw * scale_h;
  hybrid_res.pl_u = pl_u_raw * scale_v;
  hybrid_res.hpl = std::hypot(hybrid_res.pl_e, hybrid_res.pl_n);
  hybrid_res.vpl = hybrid_res.pl_u;
  hybrid_res.available = (hybrid_res.hpl <= cfg.al_h_m && hybrid_res.vpl <= cfg.al_v_m);
}

}  // namespace fgo
