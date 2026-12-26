// Copyright 2026 Om Prakash Sahu
// SPDX-License-Identifier: Apache-2.0
//
// M05.2 C++ tests for M3_hybrid:
//  1. 1e5 adversarial monotone clamp & PL_M3 >= PL_floor checks (I3, I5)
//  2. Pure-L2 heteroscedastic Woodbury exactness < 1e-9 (I2, D2)
//  3. M3_hybrid FusionEngine integration: bias freeze (D3), radial HPL (I4),
//     conformal scale (I5), bit-identical determinism (I8)
//  4. Python-vs-C++ ONNX opset-13 parity < 1e-5 against m05_parity_vectors.json

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "fgo_integrity/araim_monitor.hpp"
#include "fgo_integrity/fusion_engine.hpp"
#include "fgo_integrity/onnx_uncertainty.hpp"
#include "fgo_integrity/safety_clamp.hpp"

namespace {

fgo::GnssEpochInput makeSyntheticEpoch(double t_s, const Eigen::Vector3d& origin_ecef,
                                       const Eigen::Matrix3d& R_enu_to_ecef, double clk0,
                                       double clk1, int fault_idx = -1, double fault_m = 0.0) {
  fgo::GnssEpochInput ep;
  ep.timestamp_s = t_s;
  ep.has_initial_guess = (t_s < 0.5);
  ep.init_pos_enu_m = Eigen::Vector3d::Zero();
  ep.init_vel_enu_mps = Eigen::Vector3d::Zero();
  ep.init_quat_body_to_enu = Eigen::Quaterniond::Identity();

  constexpr double kSatDist = 2.02e7;
  const double az_deg[8] = {10.0, 55.0, 100.0, 145.0, 190.0, 235.0, 280.0, 325.0};
  const double el_deg[8] = {35.0, 55.0, 40.0, 65.0, 30.0, 50.0, 45.0, 60.0};
  for (int i = 0; i < 8; ++i) {
    const double az = az_deg[i] * M_PI / 180.0;
    const double el = el_deg[i] * M_PI / 180.0;
    const Eigen::Vector3d u_enu(std::cos(el) * std::sin(az), std::cos(el) * std::cos(az),
                                std::sin(el));
    fgo::GnssSatMeasurement obs;
    obs.key.sys = static_cast<std::uint8_t>(i % 2);
    obs.key.prn = static_cast<std::uint8_t>(i + 1);
    obs.key.signal = 0;
    obs.sat_pos_ecef_m = origin_ecef + R_enu_to_ecef * (u_enu * kSatDist);
    obs.sat_vel_ecef_mps = Eigen::Vector3d::Zero();
    obs.has_range_rate = true;
    obs.range_rate_mps = 0.0;
    obs.sigma_pr_m = 1.0;
    obs.sigma_rr_mps = 0.1;
    obs.cn0_dbhz = 44.0F;
    obs.elevation_rad = static_cast<float>(el);
    obs.azimuth_rad = static_cast<float>(az);
    const double clk = (obs.key.sys == 0) ? clk0 : clk1;
    obs.pseudorange_m = kSatDist + clk + ((i == fault_idx) ? fault_m : 0.0);
    ep.obs.push_back(obs);
  }
  return ep;
}

void feedStaticImu(fgo::BatchFixedLagFusionEngine& engine, double t0, double t1) {
  for (int s = 1; s <= 20; ++s) {
    fgo::ImuMeasurement imu;
    imu.timestamp_s = t0 + (t1 - t0) * (static_cast<double>(s) / 20.0);
    imu.accel_mps2 = Eigen::Vector3d(0.0, 0.0, 9.80665);
    imu.gyro_radps = Eigen::Vector3d::Zero();
    engine.addImu(imu);
  }
}

std::string findRepoFile(const std::string& rel) {
  const std::vector<std::string> prefixes = {"/ws/", "./", "../", "../../", "../../../"};
  for (const auto& p : prefixes) {
    if (std::filesystem::exists(p + rel)) return p + rel;
  }
  return {};
}

// Parse a JSON scalar (supports null/NaN/Infinity tokens).
bool parseJsonScalar(const std::string& obj, const std::string& key, double& out) {
  const std::string needle = "\"" + key + "\"";
  const auto kpos = obj.find(needle);
  if (kpos == std::string::npos) return false;
  const auto cpos = obj.find(':', kpos + needle.size());
  if (cpos == std::string::npos) return false;
  size_t p = cpos + 1;
  while (p < obj.size() && std::isspace(static_cast<unsigned char>(obj[p]))) ++p;
  size_t e = p;
  while (e < obj.size() && obj[e] != ',' && obj[e] != '}' && obj[e] != '\n' && obj[e] != '\r') ++e;
  std::string tok = obj.substr(p, e - p);
  while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) tok.pop_back();
  if (tok == "null" || tok == "NaN" || tok == "\"NaN\"") {
    out = std::numeric_limits<double>::quiet_NaN();
    return true;
  }
  if (tok == "Infinity" || tok == "\"Infinity\"") {
    out = std::numeric_limits<double>::infinity();
    return true;
  }
  if (tok == "-Infinity" || tok == "\"-Infinity\"") {
    out = -std::numeric_limits<double>::infinity();
    return true;
  }
  out = std::stod(tok);
  return true;
}

std::vector<std::string> extractJsonSampleObjects(const std::string& json) {
  std::vector<std::string> out;
  const auto spos = json.find("\"samples\"");
  if (spos == std::string::npos) return out;
  const auto bpos = json.find('[', spos);
  if (bpos == std::string::npos) return out;
  int depth = 0;
  size_t start = std::string::npos;
  for (size_t i = bpos + 1; i < json.size(); ++i) {
    if (json[i] == '{') {
      if (depth == 0) start = i;
      ++depth;
    } else if (json[i] == '}') {
      --depth;
      if (depth == 0 && start != std::string::npos) {
        out.push_back(json.substr(start, i - start + 1));
        start = std::string::npos;
      }
    } else if (json[i] == ']' && depth == 0) {
      break;
    }
  }
  return out;
}

// Parse a 1D or 2D JSON numeric array (supports null/NaN/Infinity tokens).
bool parseJsonFlatNumbers(const std::string& json, const std::string& key,
                          std::vector<double>& out) {
  const std::string needle = "\"" + key + "\"";
  const auto kpos = json.find(needle);
  if (kpos == std::string::npos) return false;
  const auto bpos = json.find('[', kpos + needle.size());
  if (bpos == std::string::npos) return false;
  int depth = 0;
  size_t epos = bpos;
  for (; epos < json.size(); ++epos) {
    if (json[epos] == '[') ++depth;
    else if (json[epos] == ']') {
      --depth;
      if (depth == 0) break;
    }
  }
  if (depth != 0) return false;
  std::string body = json.substr(bpos + 1, epos - bpos - 1);
  for (char& c : body) {
    if (c == '[' || c == ']' || c == ',') c = ' ';
  }
  std::istringstream iss(body);
  out.clear();
  std::string tok;
  while (iss >> tok) {
    if (tok == "null" || tok == "NaN" || tok == "\"NaN\"") {
      out.push_back(std::numeric_limits<double>::quiet_NaN());
    } else if (tok == "Infinity" || tok == "\"Infinity\"" || tok == "+Infinity") {
      out.push_back(std::numeric_limits<double>::infinity());
    } else if (tok == "-Infinity" || tok == "\"-Infinity\"") {
      out.push_back(-std::numeric_limits<double>::infinity());
    } else {
      out.push_back(std::stod(tok));
    }
  }
  return true;
}

}  // namespace

TEST(M05HybridTest, AdversarialClamp100kAndPlFloorI3I5) {
  std::mt19937_64 rng(202605);
  std::uniform_real_distribution<double> u_el(-0.5, 2.0);
  std::uniform_real_distribution<double> u_log(-50.0, 50.0);
  std::uniform_real_distribution<double> u_lgt(-80.0, 80.0);
  std::uniform_real_distribution<double> u_scale(-10.0, 10.0);

  const fgo::HybridModelConfig hcfg{};
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  for (int i = 0; i < 100000; ++i) {
    double el = u_el(rng);
    double r0 = u_log(rng);
    double r1 = u_lgt(rng);
    if (i % 17 == 0) r0 = nan;
    if (i % 19 == 0) r0 = -inf;
    if (i % 23 == 0) r0 = inf;
    if (i % 29 == 0) r1 = nan;
    if (i % 31 == 0) r1 = -inf;
    if (i % 37 == 0) el = nan;

    const auto c = fgo::decodeAndClampOutputs(r0, r1, el, hcfg);
    const double floor_m = fgo::elevationSigmaFloor(el, hcfg.clamp);
    ASSERT_TRUE(std::isfinite(c.sigma_pr_m));
    ASSERT_TRUE(std::isfinite(c.p_fault));
    ASSERT_GE(c.sigma_pr_m, floor_m);
    ASSERT_LE(c.sigma_pr_m, std::max(hcfg.clamp.sigma_max_m, floor_m));
    ASSERT_GE(c.p_fault, hcfg.clamp.p_fault_min);
    ASSERT_LE(c.p_fault, hcfg.clamp.p_fault_max);

    const double sc = fgo::clampConformalScale((i % 13 == 0) ? nan : u_scale(rng), 1.0, 100.0);
    ASSERT_TRUE(std::isfinite(sc));
    ASSERT_GE(sc, 1.0);
  }
}

TEST(M05HybridTest, PlMonotonicityAndWoodburyExactnessI2I3I5) {
  const int n = 9;
  const int m = 8;
  const Eigen::Matrix3d R_b2n =
      (Eigen::AngleAxisd(0.35, Eigen::Vector3d::UnitZ()) *
       Eigen::AngleAxisd(-0.12, Eigen::Vector3d::UnitY()))
          .toRotationMatrix();

  Eigen::MatrixXd Info_prior = Eigen::MatrixXd::Zero(n, n);
  Info_prior.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * 25.0;
  Info_prior.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * 0.25;
  Info_prior(6, 6) = 1.0;
  Info_prior(7, 7) = 1.0;
  Info_prior(8, 8) = 10.0;

  Eigen::MatrixXd H(m, n);
  H.setZero();
  std::vector<int> sys(static_cast<size_t>(m), 0);
  Eigen::VectorXd el(m);
  Eigen::VectorXd sig_floor(m);
  for (int i = 0; i < m; ++i) {
    sys[static_cast<size_t>(i)] = i % 2;
    const double az = 2.0 * M_PI * static_cast<double>(i) / static_cast<double>(m);
    el(i) = (20.0 + 7.0 * static_cast<double>(i)) * M_PI / 180.0;
    const Eigen::Vector3d u_enu(std::cos(el(i)) * std::sin(az), std::cos(el(i)) * std::cos(az),
                                std::sin(el(i)));
    H.block<1, 3>(i, 3) = -(R_b2n.transpose() * u_enu).transpose();
    H(i, 6 + (i % 2)) = 1.0;
    sig_floor(i) = fgo::elevationSigmaFloor(el(i));
  }

  Eigen::MatrixXd Info_flr = Info_prior;
  for (int i = 0; i < m; ++i) {
    Info_flr += (1.0 / (sig_floor(i) * sig_floor(i))) * (H.row(i).transpose() * H.row(i));
  }
  const Eigen::MatrixXd P_flr = Info_flr.inverse();
  const Eigen::VectorXd res_zero = Eigen::VectorXd::Zero(m);
  fgo::AraimConfig flr_cfg;
  flr_cfg.pos_state_offset = 3;
  const auto flr_res =
      fgo::computeAraimPl(P_flr, H, sig_floor, res_zero, R_b2n, sys, Eigen::VectorXd(), flr_cfg);

  std::mt19937_64 rng(777);
  std::uniform_real_distribution<double> u_log(-20.0, 6.0);
  std::uniform_real_distribution<double> u_lgt(-30.0, 5.0);
  const fgo::HybridModelConfig hcfg{};

  for (int trial = 0; trial < 200; ++trial) {
    Eigen::VectorXd sig_hat(m);
    Eigen::VectorXd pf_hat(m);
    Eigen::MatrixXd Info_hat = Info_prior;
    for (int i = 0; i < m; ++i) {
      const auto c = fgo::decodeAndClampOutputs(u_log(rng), u_lgt(rng), el(i), hcfg);
      sig_hat(i) = c.sigma_pr_m;
      pf_hat(i) = c.p_fault;
      Info_hat += (1.0 / (sig_hat(i) * sig_hat(i))) * (H.row(i).transpose() * H.row(i));
    }
    const Eigen::MatrixXd P_hat = Info_hat.inverse();

    // Pure-L2 Woodbury exactness < 1e-9 (I2) on heteroscedastic clamped sigmas.
    if (trial < 10) {
      const int k_sat = trial % m;
      Eigen::MatrixXd H_sub = H.row(k_sat);
      Eigen::MatrixXd R_sub(1, 1);
      R_sub(0, 0) = sig_hat(k_sat) * sig_hat(k_sat);
      Eigen::VectorXd z = Eigen::VectorXd::LinSpaced(m, -1.0, 2.5);
      Eigen::MatrixXd R_inv = Eigen::MatrixXd::Zero(m, m);
      for (int j = 0; j < m; ++j) R_inv(j, j) = 1.0 / (sig_hat(j) * sig_hat(j));
      const Eigen::VectorXd rhs0 = H.transpose() * R_inv * z;
      const Eigen::VectorXd x0 = P_hat * rhs0;
      const Eigen::VectorXd e_all = H * x0 - z;
      Eigen::MatrixXd P_sub;
      Eigen::VectorXd dx_sub;
      ASSERT_TRUE(fgo::woodburyDowndate(P_hat, H_sub, R_sub, e_all.segment<1>(k_sat), P_sub, dx_sub));
      const Eigen::MatrixXd P_exact =
          (Info_hat - H_sub.transpose() * R_sub.inverse() * H_sub).inverse();
      const Eigen::VectorXd dx_exact =
          P_exact * (rhs0 - H_sub.transpose() * R_sub.inverse() * z.segment<1>(k_sat)) - x0;
      EXPECT_LT((P_sub - P_exact).cwiseAbs().maxCoeff(), 1e-9);
      EXPECT_LT((dx_sub - dx_exact).cwiseAbs().maxCoeff(), 1e-9);
    }

    fgo::AraimConfig hyb_cfg = flr_cfg;
    hyb_cfg.conformal_scale_h = (trial % 2 == 0) ? 0.4 : 1.75;
    hyb_cfg.conformal_scale_v = (trial % 2 == 0) ? -2.0 : 1.40;
    auto hyb_res = fgo::computeAraimPl(P_hat, H, sig_hat, res_zero, R_b2n, sys, pf_hat, hyb_cfg);
    fgo::enforceAraimPlFloor(hyb_res, flr_res, hyb_cfg);

    EXPECT_GE(hyb_res.hpl + 1e-9, flr_res.hpl);
    EXPECT_GE(hyb_res.vpl + 1e-9, flr_res.vpl);
    EXPECT_GE(hyb_res.hpl_unscaled + 1e-9, flr_res.hpl);
    EXPECT_GE(hyb_res.vpl_unscaled + 1e-9, flr_res.vpl);
    EXPECT_NEAR(hyb_res.hpl, std::hypot(hyb_res.pl_e, hyb_res.pl_n), 1e-9);
    if (trial % 2 == 1) {
      EXPECT_NEAR(hyb_res.hpl, hyb_res.hpl_unscaled * 1.75, 1e-9);
      EXPECT_NEAR(hyb_res.vpl, hyb_res.vpl_unscaled * 1.40, 1e-9);
    }
  }
}

TEST(M05HybridTest, EngineIntegrationBiasFreezeAndDeterminismD2D3I8) {
  const Eigen::Vector3d origin_ecef(-2414266.0, 5386768.0, 2407460.0);
  const Eigen::Matrix3d R_enu_to_ecef = fgo::enuToEcefRotation(origin_ecef);
  const std::string onnx_path = findRepoFile("artifacts/models/uncert_ublox_mit.onnx");

  auto makeCfg = [&]() {
    fgo::FusionConfig cfg;
    cfg.variant = fgo::FusionVariant::M3_hybrid;
    cfg.num_systems = 2;
    cfg.origin_ecef_m = origin_ecef;
    cfg.sat_pos_is_sagnac = true;
    cfg.use_imu = true;
    cfg.use_doppler = true;
    cfg.araim.al_h_m = 25.0;
    cfg.araim.al_v_m = 35.0;
    cfg.araim.conformal_scale_h = 1.6;
    cfg.araim.conformal_scale_v = 1.3;
    if (!onnx_path.empty()) cfg.hybrid.model_path = onnx_path;
    return cfg;
  };

  fgo::BatchFixedLagFusionEngine eng1(makeCfg());
  fgo::BatchFixedLagFusionEngine eng2(makeCfg());
  if (!eng1.isGtsamEnabled()) GTEST_SKIP() << "Built without GTSAM";

  fgo::FusionEstimate fault_est{};
  for (int k = 0; k < 5; ++k) {
    const double t = static_cast<double>(k);
    if (k > 0) {
      feedStaticImu(eng1, t - 1.0, t);
      feedStaticImu(eng2, t - 1.0, t);
    }
    const auto ep = makeSyntheticEpoch(t, origin_ecef, R_enu_to_ecef, 150.0, 180.0,
                                       (k == 2) ? 0 : -1, (k == 2) ? 60.0 : 0.0);
    const auto e1 = eng1.addGnssEpoch(ep);
    const auto e2 = eng2.addGnssEpoch(ep);
    ASSERT_TRUE(e1.valid);
    // Bit-identical determinism (I8).
    EXPECT_EQ(e1.pos_enu_m, e2.pos_enu_m);
    EXPECT_EQ(e1.hpl_m, e2.hpl_m);
    EXPECT_EQ(e1.vpl_m, e2.vpl_m);
    // Hard invariants I3, I4, I5.
    EXPECT_GE(e1.hpl_m + 1e-9, e1.hpl_floor_m);
    EXPECT_GE(e1.vpl_m + 1e-9, e1.vpl_floor_m);
    EXPECT_NEAR(e1.hpl_m, std::hypot(e1.pl_e_m, e1.pl_n_m), 1e-9);
    EXPECT_NEAR(e1.hpl_m, e1.hpl_unscaled_m * 1.6, 1e-9);
    EXPECT_NEAR(e1.vpl_m, e1.vpl_unscaled_m * 1.3, 1e-9);
    if (k == 2) fault_est = e1;
  }
  EXPECT_TRUE(fault_est.alert || fault_est.num_excluded_fde > 0);
  EXPECT_TRUE(fault_est.bias_frozen);
}

TEST(M05HybridTest, OnnxPythonVsCppParity) {
  const std::string onnx_path = findRepoFile("artifacts/models/uncert_ublox_mit.onnx");
  const std::string parity_path = findRepoFile("artifacts/models/m05_parity_vectors.json");
  if (onnx_path.empty() || parity_path.empty()) {
    GTEST_SKIP() << "Waiting for artifacts/models/uncert_ublox_mit.onnx and m05_parity_vectors.json";
  }

  fgo::OnnxUncertaintyModel model;
  ASSERT_TRUE(model.loadOnnxFile(onnx_path));
  EXPECT_EQ(model.inputDim(), fgo::kHybridFeatureDim);

  std::ifstream fp(parity_path);
  ASSERT_TRUE(fp.is_open());
  std::stringstream ss;
  ss << fp.rdbuf();
  const std::string json = ss.str();

  const auto sample_objs = extractJsonSampleObjects(json);
  ASSERT_GT(sample_objs.size(), 0U);
  const size_t n = sample_objs.size();

  Eigen::MatrixXf X(static_cast<Eigen::Index>(n), fgo::kHybridFeatureDim);
  std::vector<double> el_rad(n, 0.0);
  std::vector<double> raw_exp(n * 2U, 0.0);
  std::vector<double> sig_exp(n, 0.0);
  std::vector<double> pf_exp(n, 0.0);
  for (size_t i = 0; i < n; ++i) {
    std::vector<double> feats, rout;
    ASSERT_TRUE(parseJsonFlatNumbers(sample_objs[i], "raw_features", feats));
    ASSERT_EQ(feats.size(), static_cast<size_t>(fgo::kHybridFeatureDim));
    ASSERT_TRUE(parseJsonFlatNumbers(sample_objs[i], "raw_outputs", rout));
    ASSERT_EQ(rout.size(), 2U);
    ASSERT_TRUE(parseJsonScalar(sample_objs[i], "el_rad", el_rad[i]));
    ASSERT_TRUE(parseJsonScalar(sample_objs[i], "sigma_clamped_m", sig_exp[i]));
    ASSERT_TRUE(parseJsonScalar(sample_objs[i], "p_fault_clamped", pf_exp[i]));
    for (int j = 0; j < fgo::kHybridFeatureDim; ++j) {
      X(static_cast<Eigen::Index>(i), j) = static_cast<float>(feats[static_cast<size_t>(j)]);
    }
    raw_exp[i * 2U] = rout[0];
    raw_exp[i * 2U + 1U] = rout[1];
  }

  fgo::HybridModelConfig cfg{};
  const std::string cfg_path = findRepoFile("configs/m05_hybrid.yaml");
  if (!cfg_path.empty()) fgo::loadHybridConfigYaml(cfg_path, cfg);

  const Eigen::MatrixXf raw_got = model.predictRawBatch(X);
  const auto clamped = model.predictClampedBatch(X, el_rad, cfg);

  double max_raw_err = 0.0;
  double max_raw_rel_err = 0.0;
  double max_sig_err = 0.0;
  double max_sig_rel_err = 0.0;
  double max_pf_err = 0.0;
  for (size_t i = 0; i < n; ++i) {
    for (int c = 0; c < 2; ++c) {
      const double e = raw_exp[i * 2U + static_cast<size_t>(c)];
      const double g = static_cast<double>(raw_got(static_cast<Eigen::Index>(i), c));
      if (std::isfinite(e)) {
        ASSERT_TRUE(std::isfinite(g)) << "row=" << i << " col=" << c;
        const double abs_err = std::abs(g - e);
        const double tol = 1e-5 + 1e-5 * std::abs(e);
        max_raw_err = std::max(max_raw_err, abs_err);
        max_raw_rel_err = std::max(max_raw_rel_err, abs_err / std::max(1.0, std::abs(e)));
        EXPECT_LT(abs_err, tol) << "row=" << i << " col=" << c;
      } else {
        EXPECT_FALSE(std::isfinite(g)) << "row=" << i << " col=" << c;
      }
    }
    const double sig_err = std::abs(clamped[i].sigma_pr_m - sig_exp[i]);
    const double sig_tol = 1e-5 + 1e-5 * std::abs(sig_exp[i]);
    max_sig_err = std::max(max_sig_err, sig_err);
    max_sig_rel_err = std::max(max_sig_rel_err, sig_err / std::max(1.0, std::abs(sig_exp[i])));
    max_pf_err = std::max(max_pf_err, std::abs(clamped[i].p_fault - pf_exp[i]));
    EXPECT_LT(sig_err, sig_tol) << "row=" << i;
    EXPECT_LT(std::abs(clamped[i].p_fault - pf_exp[i]), 1e-5) << "row=" << i;
  }
  std::cout << "[M05Parity] rows=" << n << " max_raw_abs=" << max_raw_err
            << " max_raw_rel=" << max_raw_rel_err << " max_sig_abs=" << max_sig_err
            << " max_sig_rel=" << max_sig_rel_err << " max_pf_err=" << max_pf_err << "\n";
}
