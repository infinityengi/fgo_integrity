// Copyright 2026 Om Prakash Sahu
// SPDX-License-Identifier: Apache-2.0
//
// Clean-room ONNX opset-13 uncertainty & fault-prior evaluator (M05 / M3_hybrid).
// Supports optional ONNX Runtime C++ (`FGO_HAS_ONNX`) and a built-in zero-dependency
// standard ONNX protobuf float32 MLP reader/evaluator (`Gemm` + `Relu`/`Tanh`).

#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "fgo_integrity/safety_clamp.hpp"

#ifdef FGO_HAS_ONNX
#include <onnxruntime_cxx_api.h>
#endif

namespace fgo {

/// Feature count locked by M05 feature schema v1.0.
inline constexpr int kHybridFeatureDim = 10;

/// Configuration for M3_hybrid uncertainty inference & monotone safety clamping.
struct HybridModelConfig {
  std::string model_path;
  double cn0_p95_open_sky_dbhz{42.0};
  SafetyClampConfig clamp{};
  double conformal_scale_h{1.0};
  double conformal_scale_v{1.0};
  double log_sigma_clip{20.0};
  double logit_pf_clip{40.0};
  // Optional input standardization if model does not fold (x-mean)/std into layer 0.
  bool apply_input_norm{false};
  std::vector<double> feature_mean;
  std::vector<double> feature_std;
  double input_z_clip{10.0};
};

namespace detail {

struct OnnxTensor {
  std::string name;
  std::vector<int64_t> dims;
  std::vector<float> data;
};

struct OnnxNode {
  std::string op_type;
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  float alpha{1.0F};
  float beta{1.0F};
  int64_t trans_a{0};
  int64_t trans_b{0};
};

inline bool readVarint(const uint8_t* buf, size_t len, size_t& pos, uint64_t& out) {
  out = 0;
  int shift = 0;
  while (pos < len && shift < 64) {
    const uint8_t b = buf[pos++];
    out |= static_cast<uint64_t>(b & 0x7FU) << shift;
    if ((b & 0x80U) == 0) return true;
    shift += 7;
  }
  return false;
}

inline bool skipField(const uint8_t* buf, size_t len, size_t& pos, uint32_t wire) {
  uint64_t v = 0;
  if (wire == 0) return readVarint(buf, len, pos, v);
  if (wire == 1) {
    if (pos + 8 > len) return false;
    pos += 8;
    return true;
  }
  if (wire == 2) {
    if (!readVarint(buf, len, pos, v) || pos + v > len) return false;
    pos += static_cast<size_t>(v);
    return true;
  }
  if (wire == 5) {
    if (pos + 4 > len) return false;
    pos += 4;
    return true;
  }
  return false;
}

inline bool parseTensorProto(const uint8_t* buf, size_t len, OnnxTensor& t) {
  size_t pos = 0;
  int32_t data_type = 1;
  std::vector<uint8_t> raw;
  while (pos < len) {
    uint64_t tag = 0;
    if (!readVarint(buf, len, pos, tag)) return false;
    const uint32_t fn = static_cast<uint32_t>(tag >> 3);
    const uint32_t wt = static_cast<uint32_t>(tag & 7U);
    if (fn == 1 && wt == 0) {
      uint64_t d = 0;
      if (!readVarint(buf, len, pos, d)) return false;
      t.dims.push_back(static_cast<int64_t>(d));
    } else if (fn == 1 && wt == 2) {
      uint64_t sz = 0;
      if (!readVarint(buf, len, pos, sz) || pos + sz > len) return false;
      const size_t end = pos + static_cast<size_t>(sz);
      while (pos < end) {
        uint64_t d = 0;
        if (!readVarint(buf, end, pos, d)) return false;
        t.dims.push_back(static_cast<int64_t>(d));
      }
    } else if (fn == 2 && wt == 0) {
      uint64_t dt = 0;
      if (!readVarint(buf, len, pos, dt)) return false;
      data_type = static_cast<int32_t>(dt);
    } else if (fn == 4 && wt == 5) {
      if (pos + 4 > len) return false;
      float f = 0.0F;
      std::memcpy(&f, buf + pos, 4);
      pos += 4;
      t.data.push_back(f);
    } else if (fn == 4 && wt == 2) {
      uint64_t sz = 0;
      if (!readVarint(buf, len, pos, sz) || pos + sz > len || (sz % 4U) != 0U) return false;
      const size_t n = static_cast<size_t>(sz / 4U);
      const size_t old = t.data.size();
      t.data.resize(old + n);
      std::memcpy(t.data.data() + old, buf + pos, static_cast<size_t>(sz));
      pos += static_cast<size_t>(sz);
    } else if (fn == 8 && wt == 2) {
      uint64_t sz = 0;
      if (!readVarint(buf, len, pos, sz) || pos + sz > len) return false;
      t.name.assign(reinterpret_cast<const char*>(buf + pos), static_cast<size_t>(sz));
      pos += static_cast<size_t>(sz);
    } else if (fn == 9 && wt == 2) {
      uint64_t sz = 0;
      if (!readVarint(buf, len, pos, sz) || pos + sz > len) return false;
      raw.assign(buf + pos, buf + pos + sz);
      pos += static_cast<size_t>(sz);
    } else {
      if (!skipField(buf, len, pos, wt)) return false;
    }
  }
  if (!raw.empty() && t.data.empty()) {
    if (data_type == 1 && (raw.size() % 4U) == 0U) {
      t.data.resize(raw.size() / 4U);
      std::memcpy(t.data.data(), raw.data(), raw.size());
    } else if (data_type == 11 && (raw.size() % 8U) == 0U) {
      const size_t n = raw.size() / 8U;
      t.data.resize(n);
      for (size_t i = 0; i < n; ++i) {
        double v = 0.0;
        std::memcpy(&v, raw.data() + i * 8U, 8);
        t.data[i] = static_cast<float>(v);
      }
    }
  }
  return true;
}

inline bool parseAttrProto(const uint8_t* buf, size_t len, OnnxNode& node) {
  size_t pos = 0;
  std::string name;
  float f_val = 0.0F;
  int64_t i_val = 0;
  bool has_f = false;
  bool has_i = false;
  while (pos < len) {
    uint64_t tag = 0;
    if (!readVarint(buf, len, pos, tag)) return false;
    const uint32_t fn = static_cast<uint32_t>(tag >> 3);
    const uint32_t wt = static_cast<uint32_t>(tag & 7U);
    if (fn == 1 && wt == 2) {
      uint64_t sz = 0;
      if (!readVarint(buf, len, pos, sz) || pos + sz > len) return false;
      name.assign(reinterpret_cast<const char*>(buf + pos), static_cast<size_t>(sz));
      pos += static_cast<size_t>(sz);
    } else if (fn == 2 && wt == 5) {
      if (pos + 4 > len) return false;
      std::memcpy(&f_val, buf + pos, 4);
      pos += 4;
      has_f = true;
    } else if (fn == 3 && wt == 0) {
      uint64_t v = 0;
      if (!readVarint(buf, len, pos, v)) return false;
      i_val = static_cast<int64_t>(v);
      has_i = true;
    } else {
      if (!skipField(buf, len, pos, wt)) return false;
    }
  }
  if (name == "alpha" && has_f) node.alpha = f_val;
  if (name == "beta" && has_f) node.beta = f_val;
  if (name == "transA" && has_i) node.trans_a = i_val;
  if (name == "transB" && has_i) node.trans_b = i_val;
  return true;
}

inline bool parseNodeProto(const uint8_t* buf, size_t len, OnnxNode& node) {
  size_t pos = 0;
  while (pos < len) {
    uint64_t tag = 0;
    if (!readVarint(buf, len, pos, tag)) return false;
    const uint32_t fn = static_cast<uint32_t>(tag >> 3);
    const uint32_t wt = static_cast<uint32_t>(tag & 7U);
    if ((fn == 1 || fn == 2 || fn == 4) && wt == 2) {
      uint64_t sz = 0;
      if (!readVarint(buf, len, pos, sz) || pos + sz > len) return false;
      std::string s(reinterpret_cast<const char*>(buf + pos), static_cast<size_t>(sz));
      pos += static_cast<size_t>(sz);
      if (fn == 1) node.inputs.push_back(std::move(s));
      if (fn == 2) node.outputs.push_back(std::move(s));
      if (fn == 4) node.op_type = std::move(s);
    } else if (fn == 5 && wt == 2) {
      uint64_t sz = 0;
      if (!readVarint(buf, len, pos, sz) || pos + sz > len) return false;
      if (!parseAttrProto(buf + pos, static_cast<size_t>(sz), node)) return false;
      pos += static_cast<size_t>(sz);
    } else {
      if (!skipField(buf, len, pos, wt)) return false;
    }
  }
  return true;
}

inline bool parseValueInfoName(const uint8_t* buf, size_t len, std::string& out_name) {
  size_t pos = 0;
  while (pos < len) {
    uint64_t tag = 0;
    if (!readVarint(buf, len, pos, tag)) return false;
    const uint32_t fn = static_cast<uint32_t>(tag >> 3);
    const uint32_t wt = static_cast<uint32_t>(tag & 7U);
    if (fn == 1 && wt == 2) {
      uint64_t sz = 0;
      if (!readVarint(buf, len, pos, sz) || pos + sz > len) return false;
      out_name.assign(reinterpret_cast<const char*>(buf + pos), static_cast<size_t>(sz));
      return true;
    }
    if (!skipField(buf, len, pos, wt)) return false;
  }
  return false;
}

inline float reluNaNPropagating(float x) {
  return std::isnan(x) ? x : (x > 0.0F ? x : 0.0F);
}

inline std::string trimCopy(const std::string& s) {
  const auto a = s.find_first_not_of(" \t\r\n\"'");
  if (a == std::string::npos) return {};
  const auto b = s.find_last_not_of(" \t\r\n\"'");
  return s.substr(a, b - a + 1);
}

}  // namespace detail

/// Decode raw model outputs [raw_log_sigma_infl, logit_p_fault] and apply I3 clamp.
inline ClampedUncertainty decodeAndClampOutputs(double raw_log_sigma_infl, double logit_p_fault,
                                                double el_rad, const HybridModelConfig& cfg) {
  const double floor_m = elevationSigmaFloor(el_rad, cfg.clamp);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double sigma_raw =
      std::isfinite(raw_log_sigma_infl)
          ? floor_m * std::exp(std::clamp(raw_log_sigma_infl, -cfg.log_sigma_clip,
                                          cfg.log_sigma_clip))
          : nan;
  const double pf_raw =
      std::isfinite(logit_p_fault)
          ? safeSigmoid(std::clamp(logit_p_fault, -cfg.logit_pf_clip, cfg.logit_pf_clip))
          : nan;
  return clampMlPrediction(sigma_raw, pf_raw, el_rad, cfg.clamp);
}

/// Lightweight parser for configs/m05_hybrid.yaml (key: value + inline [a, b] lists).
inline bool loadHybridConfigYaml(const std::string& path, HybridModelConfig& cfg) {
  std::ifstream fp(path);
  if (!fp.is_open()) return false;
  std::string line;
  std::string section;
  while (std::getline(fp, line)) {
    const auto hash = line.find('#');
    if (hash != std::string::npos) line.erase(hash);
    if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
    const size_t indent = line.find_first_not_of(' ');
    const auto colon = line.find(':');
    if (colon == std::string::npos) continue;
    const std::string key = detail::trimCopy(line.substr(indent, colon - indent));
    const std::string val = detail::trimCopy(line.substr(colon + 1));
    if (indent == 0 && val.empty()) {
      section = key;
      continue;
    }
    if (indent == 0) section.clear();
    const std::string full = section.empty() ? key : (section + "." + key);
    auto parseDouble = [&](double& dst) {
      try {
        dst = std::stod(val);
      } catch (...) {
      }
    };
    if (key == "cn0_p95_open_sky_dbhz") parseDouble(cfg.cn0_p95_open_sky_dbhz);
    else if (key == "model_path" || key == "onnx_relpath" || full == "model.path") cfg.model_path = val;
    else if (full == "physical_floor.sigma0") parseDouble(cfg.clamp.sigma0);
    else if (full == "physical_floor.a") parseDouble(cfg.clamp.a);
    else if (full == "physical_floor.b") parseDouble(cfg.clamp.b);
    else if (full == "physical_floor.min_el_deg") parseDouble(cfg.clamp.min_el_deg);
    else if (full == "physical_floor.sigma_max_m") parseDouble(cfg.clamp.sigma_max_m);
    else if (full == "physical_floor.p_fault_min") parseDouble(cfg.clamp.p_fault_min);
    else if (full == "physical_floor.p_fault_max") parseDouble(cfg.clamp.p_fault_max);
    else if (full == "conformal.scale_h" || key == "conformal_scale_h") parseDouble(cfg.conformal_scale_h);
    else if (full == "conformal.scale_v" || key == "conformal_scale_v") parseDouble(cfg.conformal_scale_v);
    else if (full == "conformal.max_scale") parseDouble(cfg.clamp.conformal_scale_max);
    else if (key == "log_sigma_clip") parseDouble(cfg.log_sigma_clip);
    else if (key == "logit_pf_clip") parseDouble(cfg.logit_pf_clip);
  }
  return true;
}

/// ONNX opset-13 uncertainty & fault-prior predictor (ORT if FGO_HAS_ONNX, else built-in).
class OnnxUncertaintyModel {
 public:
  OnnxUncertaintyModel() = default;

  bool loadOnnxFile(const std::string& path) {
    loaded_ = false;
    nodes_.clear();
    inits_.clear();
    input_name_.clear();
    output_name_.clear();
    input_dim_ = 0;

    std::ifstream fp(path, std::ios::binary | std::ios::ate);
    if (!fp.is_open()) return false;
    const auto sz = fp.tellg();
    if (sz <= 0) return false;
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    fp.seekg(0, std::ios::beg);
    if (!fp.read(reinterpret_cast<char*>(bytes.data()), sz)) return false;

    if (!parseModelProto(bytes.data(), bytes.size())) return false;
    if (nodes_.empty() || input_name_.empty() || output_name_.empty()) return false;

    for (const auto& n : nodes_) {
      if (n.op_type == "Gemm" && n.inputs.size() >= 2) {
        const auto it = inits_.find(n.inputs[1]);
        if (it != inits_.end() && it->second.dims.size() == 2) {
          input_dim_ = static_cast<int>(n.trans_b ? it->second.dims[1] : it->second.dims[0]);
          break;
        }
      }
    }
#ifdef FGO_HAS_ONNX
    ort_env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "fgo_m3_hybrid");
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(1);
    ort_session_ = std::make_unique<Ort::Session>(*ort_env_, path.c_str(), opts);
#endif
    loaded_ = true;
    return true;
  }

  [[nodiscard]] bool isLoaded() const noexcept { return loaded_; }
  [[nodiscard]] int inputDim() const noexcept { return input_dim_; }
  [[nodiscard]] const std::string& inputName() const noexcept { return input_name_; }
  [[nodiscard]] const std::string& outputName() const noexcept { return output_name_; }

  /// Run float32 inference on [N, D] raw feature matrix -> [N, 2] raw outputs.
  [[nodiscard]] Eigen::MatrixXf predictRawBatch(const Eigen::MatrixXf& x_in) const {
    const Eigen::Index n_rows = x_in.rows();
    if (!loaded_ || n_rows == 0) return Eigen::MatrixXf::Zero(n_rows, 2);

#ifdef FGO_HAS_ONNX
    if (ort_session_) {
      std::vector<float> flat(static_cast<size_t>(x_in.size()));
      for (Eigen::Index r = 0; r < n_rows; ++r)
        for (Eigen::Index c = 0; c < x_in.cols(); ++c)
          flat[static_cast<size_t>(r * x_in.cols() + c)] = x_in(r, c);
      std::array<int64_t, 2> shape{static_cast<int64_t>(n_rows), static_cast<int64_t>(x_in.cols())};
      auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
      Ort::Value inp = Ort::Value::CreateTensor<float>(mem, flat.data(), flat.size(),
                                                       shape.data(), shape.size());
      const char* in_names[1] = {input_name_.c_str()};
      const char* out_names[1] = {output_name_.c_str()};
      auto outs = ort_session_->Run(Ort::RunOptions{nullptr}, in_names, &inp, 1, out_names, 1);
      const float* ptr = outs[0].GetTensorData<float>();
      Eigen::MatrixXf out(n_rows, 2);
      for (Eigen::Index r = 0; r < n_rows; ++r) {
        out(r, 0) = ptr[r * 2];
        out(r, 1) = ptr[r * 2 + 1];
      }
      return out;
    }
#endif

    std::unordered_map<std::string, Eigen::MatrixXf> env;
    env[input_name_] = x_in;

    for (const auto& node : nodes_) {
      if (node.op_type == "Gemm") {
        const Eigen::MatrixXf& A = env.at(node.inputs[0]);
        const auto& Wt = inits_.at(node.inputs[1]);
        const Eigen::Index rW = static_cast<Eigen::Index>(Wt.dims[0]);
        const Eigen::Index cW = static_cast<Eigen::Index>(Wt.dims[1]);
        Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
            W(Wt.data.data(), rW, cW);
        Eigen::MatrixXf Y = node.trans_b ? Eigen::MatrixXf(node.alpha * (A * W.transpose()))
                                         : Eigen::MatrixXf(node.alpha * (A * W));
        if (node.inputs.size() >= 3) {
          const auto& bt = inits_.at(node.inputs[2]);
          Eigen::Map<const Eigen::RowVectorXf> b(bt.data.data(), static_cast<Eigen::Index>(bt.data.size()));
          Y.rowwise() += node.beta * b;
        }
        env[node.outputs[0]] = std::move(Y);
      } else if (node.op_type == "Relu") {
        env[node.outputs[0]] = env.at(node.inputs[0]).unaryExpr(&detail::reluNaNPropagating);
      } else if (node.op_type == "Tanh") {
        env[node.outputs[0]] = env.at(node.inputs[0]).unaryExpr([](float v) { return std::tanh(v); });
      } else if (node.op_type == "Sigmoid") {
        env[node.outputs[0]] = env.at(node.inputs[0]).unaryExpr([](float v) {
          return static_cast<float>(safeSigmoid(static_cast<double>(v)));
        });
      } else if (node.op_type == "Identity") {
        env[node.outputs[0]] = env.at(node.inputs[0]);
      }
    }
    const auto it = env.find(output_name_);
    return (it != env.end()) ? it->second : Eigen::MatrixXf::Constant(n_rows, 2, std::numeric_limits<float>::quiet_NaN());
  }

  /// Predict and apply monotone I3 clamp for a batch of [N, D] raw features.
  [[nodiscard]] std::vector<ClampedUncertainty> predictClampedBatch(
      const Eigen::MatrixXf& x_raw, const std::vector<double>& el_rad,
      const HybridModelConfig& cfg) const {
    const Eigen::Index n = x_raw.rows();
    std::vector<ClampedUncertainty> res(static_cast<size_t>(n));
    if (n == 0) return res;
    Eigen::MatrixXf x = x_raw;
    if (cfg.apply_input_norm && static_cast<Eigen::Index>(cfg.feature_mean.size()) == x.cols() &&
        static_cast<Eigen::Index>(cfg.feature_std.size()) == x.cols()) {
      for (Eigen::Index c = 0; c < x.cols(); ++c) {
        const float mu = static_cast<float>(cfg.feature_mean[static_cast<size_t>(c)]);
        const float sd = static_cast<float>(std::max(cfg.feature_std[static_cast<size_t>(c)], 1e-6));
        const float clip = static_cast<float>(cfg.input_z_clip);
        for (Eigen::Index r = 0; r < n; ++r) {
          const float v = x(r, c);
          x(r, c) = std::isfinite(v) ? std::clamp((v - mu) / sd, -clip, clip)
                                     : std::numeric_limits<float>::quiet_NaN();
        }
      }
    }
    const Eigen::MatrixXf raw = predictRawBatch(x);
    for (Eigen::Index i = 0; i < n; ++i) {
      const double el = (static_cast<size_t>(i) < el_rad.size()) ? el_rad[static_cast<size_t>(i)] : 0.0;
      res[static_cast<size_t>(i)] = decodeAndClampOutputs(
          static_cast<double>(raw(i, 0)), static_cast<double>(raw(i, 1)), el, cfg);
    }
    return res;
  }

 private:
  bool parseGraphProto(const uint8_t* buf, size_t len) {
    size_t pos = 0;
    while (pos < len) {
      uint64_t tag = 0;
      if (!detail::readVarint(buf, len, pos, tag)) return false;
      const uint32_t fn = static_cast<uint32_t>(tag >> 3);
      const uint32_t wt = static_cast<uint32_t>(tag & 7U);
      if ((fn == 1 || fn == 5 || fn == 11 || fn == 12) && wt == 2) {
        uint64_t sz = 0;
        if (!detail::readVarint(buf, len, pos, sz) || pos + sz > len) return false;
        const size_t slen = static_cast<size_t>(sz);
        if (fn == 1) {
          detail::OnnxNode node;
          if (!detail::parseNodeProto(buf + pos, slen, node)) return false;
          nodes_.push_back(std::move(node));
        } else if (fn == 5) {
          detail::OnnxTensor t;
          if (!detail::parseTensorProto(buf + pos, slen, t)) return false;
          inits_[t.name] = std::move(t);
        } else if (fn == 11 && input_name_.empty()) {
          detail::parseValueInfoName(buf + pos, slen, input_name_);
        } else if (fn == 12 && output_name_.empty()) {
          detail::parseValueInfoName(buf + pos, slen, output_name_);
        }
        pos += slen;
      } else {
        if (!detail::skipField(buf, len, pos, wt)) return false;
      }
    }
    return true;
  }

  bool parseModelProto(const uint8_t* buf, size_t len) {
    size_t pos = 0;
    while (pos < len) {
      uint64_t tag = 0;
      if (!detail::readVarint(buf, len, pos, tag)) return false;
      const uint32_t fn = static_cast<uint32_t>(tag >> 3);
      const uint32_t wt = static_cast<uint32_t>(tag & 7U);
      if (fn == 7 && wt == 2) {
        uint64_t sz = 0;
        if (!detail::readVarint(buf, len, pos, sz) || pos + sz > len) return false;
        if (!parseGraphProto(buf + pos, static_cast<size_t>(sz))) return false;
        pos += static_cast<size_t>(sz);
      } else {
        if (!detail::skipField(buf, len, pos, wt)) return false;
      }
    }
    return true;
  }

  bool loaded_{false};
  int input_dim_{0};
  std::string input_name_;
  std::string output_name_;
  std::vector<detail::OnnxNode> nodes_;
  std::unordered_map<std::string, detail::OnnxTensor> inits_;
#ifdef FGO_HAS_ONNX
  std::unique_ptr<Ort::Env> ort_env_;
  std::unique_ptr<Ort::Session> ort_session_;
#endif
};

}  // namespace fgo
