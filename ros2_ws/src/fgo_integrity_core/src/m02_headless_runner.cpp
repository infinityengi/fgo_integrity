// Headless M0_l2 GNSS+IMU runner for fgo_integrity_core.
//
// Reads a documented CSV or JSONL GNSS+IMU trace (easy to export from mcap_io.py)
// and writes an ENU TUM trajectory (`t x y z qx qy qz qw`).
//
// CSV trace schema (`#` comments and blank lines ignored):
//   ORIGIN,ecef_x_m,ecef_y_m,ecef_z_m
//   LEVER,lx_m,ly_m,lz_m
//   SAT_FRAME,tx|sagnac        (optional; default: tx)
//   IMU,timestamp_s,ax_mps2,ay_mps2,az_mps2,gx_radps,gy_radps,gz_radps
//   INIT,timestamp_s,e,n,u,ve,vn,vu,qx,qy,qz,qw
//   OBS,timestamp_s,sys,prn,signal,pseudorange_m,range_rate_mps,sat_x_m,sat_y_m,sat_z_m,
//       sat_vx_mps,sat_vy_mps,sat_vz_mps,sat_clk_bias_m,sat_clk_drift_mps,
//       iono_m,tropo_m,sigma_pr_m,sigma_rr_mps,cn0_dbhz,el_rad,az_rad,excluded
//
// JSONL trace schema (one JSON object per line, auto-detected by `.jsonl` or `{`):
//   {"type":"origin","ecef_m":[x,y,z]}
//   {"type":"lever_arm","body_m":[lx,ly,lz]}
//   {"type":"imu","t":...,"accel":[ax,ay,az],"gyro":[gx,gy,gz]}
//   {"type":"gnss","t":...,"init_enu":[e,n,u],"init_vel":[ve,vn,vu],
//    "init_quat_xyzw":[qx,qy,qz,qw],"obs":[{"sys":0,"prn":1,"signal":0,"pr_m":...,
//    "rr_mps":...,"sat_pos":[x,y,z],"sat_vel":[vx,vy,vz],"sat_clk_m":...,
//    "sat_clk_drift_mps":...,"iono_m":...,"tropo_m":...,"sigma_pr_m":...,
//    "sigma_rr_mps":...,"cn0_dbhz":...,"el_rad":...,"az_rad":...,"excluded":false}]}

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "fgo_integrity/fusion_engine.hpp"

namespace {

struct TraceData {
  bool has_origin{false};
  Eigen::Vector3d origin_ecef_m{Eigen::Vector3d::Zero()};
  bool has_lever_arm{false};
  Eigen::Vector3d lever_arm_body_m{Eigen::Vector3d::Zero()};
  bool has_sat_frame{false};
  bool sat_pos_is_sagnac{false};
  std::vector<fgo::ImuMeasurement> imu;
  std::vector<fgo::GnssEpochInput> epochs;
};

struct CliArgs {
  std::string trace_path;
  std::string out_tum_path;
  std::string out_jsonl_path;
  std::string variant_name{"m0_l2"};
  fgo::FusionVariant variant{fgo::FusionVariant::M0_l2};
  bool has_robust_k{false};
  double robust_k{2.0};
  bool has_al_h{false};
  double al_h_m{3.0};
  bool has_al_v{false};
  double al_v_m{5.0};
  std::string hybrid_model_path;
  std::string hybrid_config_path;
  bool has_conformal_scale_h{false};
  double conformal_scale_h{1.0};
  bool has_conformal_scale_v{false};
  double conformal_scale_v{1.0};
  double lag_window_s{10.0};
  int num_systems{2};
  bool use_imu{true};
  bool use_doppler{true};
  bool compute_cov{true};
  bool has_sat_sagnac_override{false};
  bool sat_pos_is_sagnac{false};
  bool has_accel_sigma{false};
  double accel_sigma{0.15};
  bool has_gyro_sigma{false};
  double gyro_sigma{0.01};
  bool has_init_pos_sigma{false};
  double init_pos_sigma{10.0};
  bool has_init_rot_sigma{false};
  double init_rot_sigma{0.25};
  bool has_init_clock_sigma{false};
  double init_clock_sigma{1.0e7};
  bool has_origin_override{false};
  Eigen::Vector3d origin_ecef_m{Eigen::Vector3d::Zero()};
  bool has_lever_override{false};
  Eigen::Vector3d lever_arm_body_m{Eigen::Vector3d::Zero()};
  bool lidar_enabled{false};
  double lidar_degen_thresh{50.0};
  bool show_help{false};
};

void printUsage(const char* prog) {
  std::cout
      << "Usage: " << prog << " --trace <path.{csv,jsonl}> --out <traj.tum> [options]\n"
      << "Options:\n"
      << "  --variant <name>         Fusion variant: m0_l2|m1_robust|m2_araim|m3_hybrid (default: m0_l2)\n"
      << "  --out-jsonl <path>       Optional per-epoch integrity telemetry JSONL output\n"
      << "  --hybrid-model <path>    ONNX model path for m3_hybrid (uncert_ublox_mit.onnx)\n"
      << "  --hybrid-config <path>   YAML config path for m3_hybrid (configs/m05_hybrid.yaml)\n"
      << "  --conformal-scale-h <v>  Frozen horizontal conformal scale s_h >= 1.0 (I5)\n"
      << "  --conformal-scale-v <v>  Frozen vertical conformal scale s_v >= 1.0 (I5)\n"
      << "  --robust-k <double>      Cauchy kernel scale k for m1_robust (default: 2.0)\n"
      << "  --al-h <double>          Horizontal alert limit AL_H [m] (default: 3.0)\n"
      << "  --al-v <double>          Vertical alert limit AL_V [m] (default: 5.0)\n"
      << "  --lag <sec>              BatchFixedLagSmoother lag window (default: 10.0)\n"
      << "  --num-sys <N>            Number of GNSS clock bias systems (default: 2)\n"
      << "  --use-imu <0|1>          Enable IMU preintegration factors (default: 1)\n"
      << "  --use-doppler <0|1>      Enable Doppler range-rate factors (default: 1)\n"
      << "  --sat-pos-is-sagnac <0|1> Skip Sagnac rotation if input sat_pos is pre-rotated\n"
      << "  --compute-cov <0|1>      Extract joint (Pose3, Clock) marginal cov (default: 1)\n"
      << "  --accel-sigma <v>        IMU accel noise density [m/s^2/sqrt(Hz)]\n"
      << "  --gyro-sigma <v>         IMU gyro noise density [rad/s/sqrt(Hz)]\n"
      << "  --init-pos-sigma <v>     Epoch-0 position prior sigma [m]\n"
      << "  --init-rot-sigma <v>     Epoch-0 attitude prior sigma [rad]\n"
      << "  --init-clock-sigma <v>   Epoch-0 clock bias prior sigma [m]\n"
      << "  --origin-ecef x,y,z      Override WGS-84 ENU anchor origin [m]\n"
      << "  --lever-arm lx,ly,lz     Override body-frame antenna lever arm [m]\n"
      << "  --lidar-enabled <0|1>    Enable gated SE(3) LiDAR relative-pose factors (default: 0)\n"
      << "  --lidar-degen-thresh <v> Min Hessian eigenvalue gate threshold (default: 50.0)\n"
      << "  --help                   Show this message\n";
}

bool parseVec3(std::string_view text, Eigen::Vector3d& out) {
  std::string s(text);
  std::replace(s.begin(), s.end(), ',', ' ');
  std::istringstream iss(s);
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  if (!(iss >> x >> y >> z)) {
    return false;
  }
  out = Eigen::Vector3d(x, y, z);
  return true;
}

bool parseArgs(int argc, char** argv, CliArgs& args) {
  for (int i = 1; i < argc; ++i) {
    const std::string_view flag(argv[i]);
    auto needValue = [&](std::string& dst) -> bool {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << flag << "\n";
        return false;
      }
      dst = argv[++i];
      return true;
    };
    if (flag == "--help" || flag == "-h") {
      args.show_help = true;
      return true;
    }
    if (flag == "--trace") {
      if (!needValue(args.trace_path)) return false;
    } else if (flag == "--out") {
      if (!needValue(args.out_tum_path)) return false;
    } else if (flag == "--out-jsonl") {
      if (!needValue(args.out_jsonl_path)) return false;
    } else if (flag == "--variant") {
      std::string v;
      if (!needValue(v)) return false;
      std::transform(v.begin(), v.end(), v.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      args.variant_name = v;
      if (v == "m0_l2") {
        args.variant = fgo::FusionVariant::M0_l2;
      } else if (v == "m1_robust") {
        args.variant = fgo::FusionVariant::M1_robust;
      } else if (v == "m2_araim") {
        args.variant = fgo::FusionVariant::M2_araim;
      } else if (v == "m3_hybrid") {
        args.variant = fgo::FusionVariant::M3_hybrid;
      } else {
        std::cerr << "Unknown --variant '" << v
                  << "' (expected m0_l2|m1_robust|m2_araim|m3_hybrid)\n";
        return false;
      }
    } else if (flag == "--hybrid-model") {
      if (!needValue(args.hybrid_model_path)) return false;
    } else if (flag == "--hybrid-config") {
      if (!needValue(args.hybrid_config_path)) return false;
    } else if (flag == "--conformal-scale-h") {
      std::string v;
      if (!needValue(v)) return false;
      args.conformal_scale_h = std::stod(v);
      args.has_conformal_scale_h = true;
    } else if (flag == "--conformal-scale-v") {
      std::string v;
      if (!needValue(v)) return false;
      args.conformal_scale_v = std::stod(v);
      args.has_conformal_scale_v = true;
    } else if (flag == "--robust-k") {
      std::string v;
      if (!needValue(v)) return false;
      args.robust_k = std::stod(v);
      args.has_robust_k = true;
    } else if (flag == "--al-h") {
      std::string v;
      if (!needValue(v)) return false;
      args.al_h_m = std::stod(v);
      args.has_al_h = true;
    } else if (flag == "--al-v") {
      std::string v;
      if (!needValue(v)) return false;
      args.al_v_m = std::stod(v);
      args.has_al_v = true;
    } else if (flag == "--lag") {
      std::string v;
      if (!needValue(v)) return false;
      args.lag_window_s = std::stod(v);
    } else if (flag == "--num-sys") {
      std::string v;
      if (!needValue(v)) return false;
      args.num_systems = std::stoi(v);
    } else if (flag == "--use-imu") {
      std::string v;
      if (!needValue(v)) return false;
      args.use_imu = (v != "0" && v != "false");
    } else if (flag == "--use-doppler") {
      std::string v;
      if (!needValue(v)) return false;
      args.use_doppler = (v != "0" && v != "false");
    } else if (flag == "--sat-pos-is-sagnac") {
      std::string v;
      if (!needValue(v)) return false;
      args.sat_pos_is_sagnac = (v != "0" && v != "false");
      args.has_sat_sagnac_override = true;
    } else if (flag == "--compute-cov") {
      std::string v;
      if (!needValue(v)) return false;
      args.compute_cov = (v != "0" && v != "false");
    } else if (flag == "--accel-sigma") {
      std::string v;
      if (!needValue(v)) return false;
      args.accel_sigma = std::stod(v);
      args.has_accel_sigma = true;
    } else if (flag == "--gyro-sigma") {
      std::string v;
      if (!needValue(v)) return false;
      args.gyro_sigma = std::stod(v);
      args.has_gyro_sigma = true;
    } else if (flag == "--init-pos-sigma") {
      std::string v;
      if (!needValue(v)) return false;
      args.init_pos_sigma = std::stod(v);
      args.has_init_pos_sigma = true;
    } else if (flag == "--init-rot-sigma") {
      std::string v;
      if (!needValue(v)) return false;
      args.init_rot_sigma = std::stod(v);
      args.has_init_rot_sigma = true;
    } else if (flag == "--init-clock-sigma") {
      std::string v;
      if (!needValue(v)) return false;
      args.init_clock_sigma = std::stod(v);
      args.has_init_clock_sigma = true;
    } else if (flag == "--origin-ecef") {
      std::string v;
      if (!needValue(v) || !parseVec3(v, args.origin_ecef_m)) return false;
      args.has_origin_override = true;
    } else if (flag == "--lever-arm") {
      std::string v;
      if (!needValue(v) || !parseVec3(v, args.lever_arm_body_m)) return false;
      args.has_lever_override = true;
    } else if (flag == "--lidar-enabled") {
      std::string v;
      if (!needValue(v)) return false;
      args.lidar_enabled = (v != "0" && v != "false");
    } else if (flag == "--lidar-degen-thresh") {
      std::string v;
      if (!needValue(v)) return false;
      args.lidar_degen_thresh = std::stod(v);
    } else {
      std::cerr << "Unknown option: " << flag << "\n";
      return false;
    }
  }
  return true;
}

std::vector<std::string> splitCsvLine(const std::string& line) {
  std::vector<std::string> fields;
  std::stringstream ss(line);
  std::string item;
  while (std::getline(ss, item, ',')) {
    const auto start = item.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) {
      fields.emplace_back();
    } else {
      const auto end = item.find_last_not_of(" \t\r\n");
      fields.push_back(item.substr(start, end - start + 1));
    }
  }
  return fields;
}

fgo::GnssEpochInput& findOrCreateEpoch(std::vector<fgo::GnssEpochInput>& epochs, double t_s) {
  if (!epochs.empty() && std::abs(epochs.back().timestamp_s - t_s) < 1.0e-6) {
    return epochs.back();
  }
  fgo::GnssEpochInput ep;
  ep.timestamp_s = t_s;
  epochs.push_back(std::move(ep));
  return epochs.back();
}

bool parseCsvTrace(const std::string& path, TraceData& out) {
  std::ifstream fp(path);
  if (!fp.is_open()) {
    std::cerr << "Failed to open CSV trace: " << path << "\n";
    return false;
  }
  std::string line;
  std::size_t line_no = 0;
  while (std::getline(fp, line)) {
    ++line_no;
    const auto first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos || line[first] == '#') {
      continue;
    }
    const auto cols = splitCsvLine(line);
    if (cols.empty()) {
      continue;
    }
    const std::string& tag = cols[0];
    try {
      if (tag == "ORIGIN" && cols.size() >= 4) {
        out.origin_ecef_m =
            Eigen::Vector3d(std::stod(cols[1]), std::stod(cols[2]), std::stod(cols[3]));
        out.has_origin = true;
      } else if (tag == "LEVER" && cols.size() >= 4) {
        out.lever_arm_body_m =
            Eigen::Vector3d(std::stod(cols[1]), std::stod(cols[2]), std::stod(cols[3]));
        out.has_lever_arm = true;
      } else if (tag == "SAT_FRAME" && cols.size() >= 2) {
        std::string f = cols[1];
        std::transform(f.begin(), f.end(), f.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (f == "sagnac") {
          out.sat_pos_is_sagnac = true;
          out.has_sat_frame = true;
        } else if (f == "tx") {
          out.sat_pos_is_sagnac = false;
          out.has_sat_frame = true;
        } else {
          std::cerr << "Warning: unknown SAT_FRAME '" << cols[1] << "' at line " << line_no
                    << " (expected 'tx' or 'sagnac')\n";
        }
      } else if (tag == "IMU" && cols.size() >= 8) {
        fgo::ImuMeasurement imu;
        imu.timestamp_s = std::stod(cols[1]);
        imu.accel_mps2 =
            Eigen::Vector3d(std::stod(cols[2]), std::stod(cols[3]), std::stod(cols[4]));
        imu.gyro_radps =
            Eigen::Vector3d(std::stod(cols[5]), std::stod(cols[6]), std::stod(cols[7]));
        out.imu.push_back(imu);
      } else if (tag == "INIT" && cols.size() >= 12) {
        auto& ep = findOrCreateEpoch(out.epochs, std::stod(cols[1]));
        ep.has_initial_guess = true;
        ep.init_pos_enu_m =
            Eigen::Vector3d(std::stod(cols[2]), std::stod(cols[3]), std::stod(cols[4]));
        ep.init_vel_enu_mps =
            Eigen::Vector3d(std::stod(cols[5]), std::stod(cols[6]), std::stod(cols[7]));
        ep.init_quat_body_to_enu = Eigen::Quaterniond(
            std::stod(cols[11]), std::stod(cols[8]), std::stod(cols[9]), std::stod(cols[10]));
        ep.init_quat_body_to_enu.normalize();
      } else if (tag == "OBS" && cols.size() >= 19) {
        auto& ep = findOrCreateEpoch(out.epochs, std::stod(cols[1]));
        fgo::GnssSatMeasurement m;
        m.key.sys = static_cast<std::uint8_t>(std::stoi(cols[2]));
        m.key.prn = static_cast<std::uint8_t>(std::stoi(cols[3]));
        m.key.signal = static_cast<std::uint8_t>(std::stoi(cols[4]));
        m.pseudorange_m = std::stod(cols[5]);
        if (!cols[6].empty()) {
          m.range_rate_mps = std::stod(cols[6]);
          m.has_range_rate = std::isfinite(m.range_rate_mps);
        }
        m.sat_pos_ecef_m =
            Eigen::Vector3d(std::stod(cols[7]), std::stod(cols[8]), std::stod(cols[9]));
        m.sat_vel_ecef_mps =
            Eigen::Vector3d(std::stod(cols[10]), std::stod(cols[11]), std::stod(cols[12]));
        m.sat_clock_bias_m = std::stod(cols[13]);
        m.sat_clock_drift_mps = std::stod(cols[14]);
        m.iono_m = std::stod(cols[15]);
        m.tropo_m = std::stod(cols[16]);
        m.sigma_pr_m = std::stod(cols[17]);
        m.sigma_rr_mps = std::stod(cols[18]);
        if (cols.size() >= 20 && !cols[19].empty()) m.cn0_dbhz = std::stof(cols[19]);
        if (cols.size() >= 21 && !cols[20].empty()) m.elevation_rad = std::stof(cols[20]);
        if (cols.size() >= 22 && !cols[21].empty()) m.azimuth_rad = std::stof(cols[21]);
        if (cols.size() >= 23 && !cols[22].empty()) {
          m.excluded = (cols[22] == "1" || cols[22] == "true");
        }
        ep.obs.push_back(m);
      } else if (tag == "LIDAR" && cols.size() >= 12) {
        auto& ep = findOrCreateEpoch(out.epochs, std::stod(cols[1]));
        ep.lidar_delta.valid = true;
        ep.lidar_delta.delta_t_m =
            Eigen::Vector3d(std::stod(cols[2]), std::stod(cols[3]), std::stod(cols[4]));
        ep.lidar_delta.delta_q = Eigen::Quaterniond(
            std::stod(cols[8]), std::stod(cols[5]), std::stod(cols[6]), std::stod(cols[7]));
        ep.lidar_delta.delta_q.normalize();
        ep.lidar_delta.lambda_min = std::stod(cols[9]);
        ep.lidar_delta.sigma_trans_m = std::stod(cols[10]);
        ep.lidar_delta.sigma_rot_rad = std::stod(cols[11]);
      } else {
        std::cerr << "Warning: ignoring unrecognized/short row at line " << line_no << "\n";
      }
    } catch (const std::exception& exc) {
      std::cerr << "Parse error at line " << line_no << ": " << exc.what() << "\n";
      return false;
    }
  }
  return true;
}

// Minimal dependency-free JSON helpers for the documented JSONL schema.
bool findJsonKey(std::string_view obj, std::string_view key, std::size_t& val_pos) {
  const std::string needle = "\"" + std::string(key) + "\"";
  std::size_t pos = 0;
  while ((pos = obj.find(needle, pos)) != std::string_view::npos) {
    std::size_t p = pos + needle.size();
    while (p < obj.size() && std::isspace(static_cast<unsigned char>(obj[p]))) ++p;
    if (p < obj.size() && obj[p] == ':') {
      ++p;
      while (p < obj.size() && std::isspace(static_cast<unsigned char>(obj[p]))) ++p;
      val_pos = p;
      return true;
    }
    pos += needle.size();
  }
  return false;
}

bool readJsonNumber(std::string_view obj, std::string_view key, double& out) {
  std::size_t p = 0;
  if (!findJsonKey(obj, key, p)) return false;
  char* end = nullptr;
  const std::string tail(obj.substr(p));
  out = std::strtod(tail.c_str(), &end);
  return end != tail.c_str();
}

bool readJsonString(std::string_view obj, std::string_view key, std::string& out) {
  std::size_t p = 0;
  if (!findJsonKey(obj, key, p) || p >= obj.size() || obj[p] != '"') return false;
  const std::size_t end = obj.find('"', p + 1);
  if (end == std::string_view::npos) return false;
  out = std::string(obj.substr(p + 1, end - p - 1));
  return true;
}

bool readJsonBool(std::string_view obj, std::string_view key, bool& out) {
  std::size_t p = 0;
  if (!findJsonKey(obj, key, p)) return false;
  if (obj.substr(p, 4) == "true") {
    out = true;
    return true;
  }
  if (obj.substr(p, 5) == "false") {
    out = false;
    return true;
  }
  return false;
}

bool readJsonArrayDoubles(std::string_view obj, std::string_view key,
                          std::vector<double>& out) {
  std::size_t p = 0;
  if (!findJsonKey(obj, key, p) || p >= obj.size() || obj[p] != '[') return false;
  const std::size_t end = obj.find(']', p + 1);
  if (end == std::string_view::npos) return false;
  std::string body(obj.substr(p + 1, end - p - 1));
  std::replace(body.begin(), body.end(), ',', ' ');
  std::istringstream iss(body);
  out.clear();
  double v = 0.0;
  while (iss >> v) {
    out.push_back(v);
  }
  return true;
}

bool readJsonVec3(std::string_view obj, std::string_view key, Eigen::Vector3d& out) {
  std::vector<double> vals;
  if (!readJsonArrayDoubles(obj, key, vals) || vals.size() != 3) return false;
  out = Eigen::Vector3d(vals[0], vals[1], vals[2]);
  return true;
}

std::vector<std::string_view> extractJsonObsObjects(std::string_view line) {
  std::vector<std::string_view> items;
  std::size_t p = 0;
  if (!findJsonKey(line, "obs", p) || p >= line.size() || line[p] != '[') {
    return items;
  }
  int depth = 0;
  std::size_t obj_start = std::string_view::npos;
  for (std::size_t i = p + 1; i < line.size(); ++i) {
    const char c = line[i];
    if (c == '{') {
      if (depth == 0) obj_start = i;
      ++depth;
    } else if (c == '}') {
      --depth;
      if (depth == 0 && obj_start != std::string_view::npos) {
        items.push_back(line.substr(obj_start, i - obj_start + 1));
        obj_start = std::string_view::npos;
      }
    } else if (c == ']' && depth == 0) {
      break;
    }
  }
  return items;
}

bool parseJsonlTrace(const std::string& path, TraceData& out) {
  std::ifstream fp(path);
  if (!fp.is_open()) {
    std::cerr << "Failed to open JSONL trace: " << path << "\n";
    return false;
  }
  std::string line;
  while (std::getline(fp, line)) {
    const auto first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos || line[first] == '#') continue;
    const std::string_view sv(line);
    std::string type;
    if (!readJsonString(sv, "type", type)) continue;

    if (type == "origin") {
      Eigen::Vector3d ecef;
      if (readJsonVec3(sv, "ecef_m", ecef)) {
        out.origin_ecef_m = ecef;
        out.has_origin = true;
      }
    } else if (type == "lever_arm") {
      Eigen::Vector3d lever;
      if (readJsonVec3(sv, "body_m", lever)) {
        out.lever_arm_body_m = lever;
        out.has_lever_arm = true;
      }
    } else if (type == "sat_frame") {
      std::string frame;
      if (readJsonString(sv, "frame", frame)) {
        out.sat_pos_is_sagnac = (frame == "sagnac");
        out.has_sat_frame = true;
      }
    } else if (type == "imu") {
      fgo::ImuMeasurement imu;
      if (readJsonNumber(sv, "t", imu.timestamp_s) &&
          readJsonVec3(sv, "accel", imu.accel_mps2) &&
          readJsonVec3(sv, "gyro", imu.gyro_radps)) {
        out.imu.push_back(imu);
      }
    } else if (type == "gnss") {
      fgo::GnssEpochInput ep;
      if (!readJsonNumber(sv, "t", ep.timestamp_s)) continue;
      Eigen::Vector3d init_pos;
      if (readJsonVec3(sv, "init_enu", init_pos)) {
        ep.init_pos_enu_m = init_pos;
        ep.has_initial_guess = true;
      }
      readJsonVec3(sv, "init_vel", ep.init_vel_enu_mps);
      std::vector<double> q;
      if (readJsonArrayDoubles(sv, "init_quat_xyzw", q) && q.size() == 4) {
        ep.init_quat_body_to_enu = Eigen::Quaterniond(q[3], q[0], q[1], q[2]);
        ep.init_quat_body_to_enu.normalize();
      }
      for (std::string_view obj : extractJsonObsObjects(sv)) {
        fgo::GnssSatMeasurement m;
        double v = 0.0;
        if (readJsonNumber(obj, "sys", v)) m.key.sys = static_cast<std::uint8_t>(v);
        if (readJsonNumber(obj, "prn", v)) m.key.prn = static_cast<std::uint8_t>(v);
        if (readJsonNumber(obj, "signal", v)) m.key.signal = static_cast<std::uint8_t>(v);
        readJsonNumber(obj, "pr_m", m.pseudorange_m);
        if (readJsonNumber(obj, "rr_mps", m.range_rate_mps)) {
          m.has_range_rate = std::isfinite(m.range_rate_mps);
        }
        readJsonVec3(obj, "sat_pos", m.sat_pos_ecef_m);
        readJsonVec3(obj, "sat_vel", m.sat_vel_ecef_mps);
        readJsonNumber(obj, "sat_clk_m", m.sat_clock_bias_m);
        readJsonNumber(obj, "sat_clk_drift_mps", m.sat_clock_drift_mps);
        readJsonNumber(obj, "iono_m", m.iono_m);
        readJsonNumber(obj, "tropo_m", m.tropo_m);
        readJsonNumber(obj, "sigma_pr_m", m.sigma_pr_m);
        readJsonNumber(obj, "sigma_rr_mps", m.sigma_rr_mps);
        if (readJsonNumber(obj, "cn0_dbhz", v)) m.cn0_dbhz = static_cast<float>(v);
        if (readJsonNumber(obj, "el_rad", v)) m.elevation_rad = static_cast<float>(v);
        if (readJsonNumber(obj, "az_rad", v)) m.azimuth_rad = static_cast<float>(v);
        readJsonBool(obj, "excluded", m.excluded);
        ep.obs.push_back(m);
      }
      out.epochs.push_back(std::move(ep));
    }
  }
  return true;
}

bool isJsonlFile(const std::string& path) {
  if (path.size() >= 6 && path.substr(path.size() - 6) == ".jsonl") {
    return true;
  }
  std::ifstream fp(path);
  char c = 0;
  while (fp.get(c)) {
    if (!std::isspace(static_cast<unsigned char>(c))) {
      return c == '{';
    }
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  CliArgs args;
  if (!parseArgs(argc, argv, args)) {
    printUsage(argv[0]);
    return 2;
  }
  if (args.show_help) {
    printUsage(argv[0]);
    return 0;
  }
  if (args.trace_path.empty()) {
    std::cerr << "Error: --trace is required.\n";
    printUsage(argv[0]);
    return 2;
  }

  TraceData trace;
  const bool loaded = isJsonlFile(args.trace_path) ? parseJsonlTrace(args.trace_path, trace)
                                                   : parseCsvTrace(args.trace_path, trace);
  if (!loaded) {
    return 1;
  }

  // Ensure chronological order for deterministic replay (Invariant I8).
  std::sort(trace.imu.begin(), trace.imu.end(),
            [](const fgo::ImuMeasurement& a, const fgo::ImuMeasurement& b) {
              return a.timestamp_s < b.timestamp_s;
            });
  std::sort(trace.epochs.begin(), trace.epochs.end(),
            [](const fgo::GnssEpochInput& a, const fgo::GnssEpochInput& b) {
              return a.timestamp_s < b.timestamp_s;
            });

  std::size_t clock_resets_preview = 0;
  for (std::size_t i = 1; i < trace.epochs.size(); ++i) {
    if (fgo::detectClockReset(trace.epochs[i - 1].obs, trace.epochs[i].obs)) {
      ++clock_resets_preview;
    }
  }

  std::cout << "[m02_headless_runner] loaded epochs=" << trace.epochs.size()
            << " imu=" << trace.imu.size()
            << " clock_resets_detected=" << clock_resets_preview << "\n";

#ifdef FGO_HAS_GTSAM
  if (args.out_tum_path.empty()) {
    std::cerr << "Error: --out is required when GTSAM fusion is enabled.\n";
    return 2;
  }

  fgo::FusionConfig cfg;
  cfg.variant = args.variant;
  if (args.has_robust_k) {
    cfg.robust_cauchy_k = args.robust_k;
    cfg.robust_doppler_k = args.robust_k;
  }
  if (args.has_al_h) cfg.araim.al_h_m = args.al_h_m;
  if (args.has_al_v) cfg.araim.al_v_m = args.al_v_m;
  if (!args.hybrid_config_path.empty()) {
    if (!fgo::loadHybridConfigYaml(args.hybrid_config_path, cfg.hybrid)) {
      std::cerr << "Failed to load --hybrid-config: " << args.hybrid_config_path << "\n";
      return 1;
    }
    cfg.araim.conformal_scale_h = cfg.hybrid.conformal_scale_h;
    cfg.araim.conformal_scale_v = cfg.hybrid.conformal_scale_v;
  }
  if (!args.hybrid_model_path.empty()) {
    cfg.hybrid.model_path = args.hybrid_model_path;
  }
  if (args.has_conformal_scale_h) {
    cfg.araim.conformal_scale_h = args.conformal_scale_h;
  }
  if (args.has_conformal_scale_v) {
    cfg.araim.conformal_scale_v = args.conformal_scale_v;
  }
  cfg.lag_window_s = args.lag_window_s;
  cfg.num_systems = args.num_systems;
  cfg.use_imu = args.use_imu;
  cfg.use_doppler = args.use_doppler;
  cfg.compute_marginal_covariance = args.compute_cov;
  cfg.lidar_enabled = args.lidar_enabled;
  cfg.lidar_degen_threshold = args.lidar_degen_thresh;
  if (args.has_sat_sagnac_override) {
    cfg.sat_pos_is_sagnac = args.sat_pos_is_sagnac;
  } else if (trace.has_sat_frame) {
    cfg.sat_pos_is_sagnac = trace.sat_pos_is_sagnac;
  }
  if (args.has_accel_sigma) cfg.accel_noise_sigma = args.accel_sigma;
  if (args.has_gyro_sigma) cfg.gyro_noise_sigma = args.gyro_sigma;
  if (args.has_init_pos_sigma) cfg.init_pos_sigma_m = args.init_pos_sigma;
  if (args.has_init_rot_sigma) cfg.init_rot_sigma_rad = args.init_rot_sigma;
  if (args.has_init_clock_sigma) cfg.init_clock_bias_sigma_m = args.init_clock_sigma;
  if (args.has_origin_override) {
    cfg.origin_ecef_m = args.origin_ecef_m;
  } else if (trace.has_origin) {
    cfg.origin_ecef_m = trace.origin_ecef_m;
  } else {
    std::cerr << "Error: ENU origin ECEF missing (provide ORIGIN/origin or --origin-ecef).\n";
    return 2;
  }
  if (args.has_lever_override) {
    cfg.lever_arm_body_m = args.lever_arm_body_m;
  } else if (trace.has_lever_arm) {
    cfg.lever_arm_body_m = trace.lever_arm_body_m;
  }

  fgo::BatchFixedLagFusionEngine engine(cfg);
  if (cfg.variant == fgo::FusionVariant::M3_hybrid && !cfg.hybrid.model_path.empty() &&
      !engine.isHybridModelLoaded()) {
    std::cerr << "Failed to load --hybrid-model ONNX file: " << cfg.hybrid.model_path << "\n";
    return 1;
  }
  std::ofstream tum_out(args.out_tum_path);
  if (!tum_out.is_open()) {
    std::cerr << "Failed to open TUM output file: " << args.out_tum_path << "\n";
    return 1;
  }
  tum_out << "# timestamp_s tx_enu_m ty_enu_m tz_enu_m qx qy qz qw\n";
  tum_out << std::fixed;

  std::ofstream jsonl_out;
  if (!args.out_jsonl_path.empty()) {
    jsonl_out.open(args.out_jsonl_path);
    if (!jsonl_out.is_open()) {
      std::cerr << "Failed to open JSONL output file: " << args.out_jsonl_path << "\n";
      return 1;
    }
    jsonl_out << std::fixed;
  }

  const auto t_start = std::chrono::steady_clock::now();
  std::size_t imu_idx = 0;
  std::size_t written = 0;
  std::size_t total_pr = 0;
  std::size_t total_dop = 0;
  std::size_t engine_resets = 0;
  std::size_t alert_epochs = 0;
  std::size_t available_epochs = 0;
  std::size_t bias_frozen_epochs = 0;
  std::size_t total_fde_exclusions = 0;
  std::vector<double> hpl_samples;
  std::vector<double> vpl_samples;
  hpl_samples.reserve(trace.epochs.size());
  vpl_samples.reserve(trace.epochs.size());
  for (auto epoch : trace.epochs) {
    Eigen::Vector3d last_gyro = Eigen::Vector3d::Zero();
    bool has_gyro = false;
    while (imu_idx < trace.imu.size() && trace.imu[imu_idx].timestamp_s <= epoch.timestamp_s) {
      engine.addImu(trace.imu[imu_idx]);
      last_gyro = trace.imu[imu_idx].gyro_radps;
      has_gyro = true;
      ++imu_idx;
    }
    if (!epoch.has_gyro_sample && has_gyro) {
      epoch.gyro_body_radps = last_gyro;
      epoch.has_gyro_sample = true;
    }

    const fgo::FusionEstimate est = engine.addGnssEpoch(epoch);
    if (!est.valid) {
      continue;
    }
    total_pr += est.num_pr_factors;
    total_dop += est.num_doppler_factors;
    if (est.clock_reset_detected) {
      ++engine_resets;
    }
    if (est.alert) ++alert_epochs;
    if (est.available) ++available_epochs;
    if (est.bias_frozen) ++bias_frozen_epochs;
    total_fde_exclusions += est.num_excluded_fde;
    hpl_samples.push_back(est.hpl_m);
    vpl_samples.push_back(est.vpl_m);

    const Eigen::Quaterniond q = est.quat_body_to_enu.normalized();
    tum_out << std::setprecision(6) << est.timestamp_s << ' ' << est.pos_enu_m.x() << ' '
            << est.pos_enu_m.y() << ' ' << est.pos_enu_m.z() << ' ' << std::setprecision(8)
            << q.x() << ' ' << q.y() << ' ' << q.z() << ' ' << q.w() << '\n';

    if (jsonl_out.is_open()) {
      jsonl_out << std::setprecision(6)
                << "{\"t\":" << est.timestamp_s
                << ",\"epoch\":" << est.epoch_index
                << ",\"variant\":\"" << args.variant_name << "\""
                << ",\"pos_enu\":[" << est.pos_enu_m.x() << "," << est.pos_enu_m.y() << ","
                << est.pos_enu_m.z() << "]"
                << ",\"hpl_m\":" << est.hpl_m
                << ",\"vpl_m\":" << est.vpl_m
                << ",\"hpl_unscaled_m\":" << est.hpl_unscaled_m
                << ",\"vpl_unscaled_m\":" << est.vpl_unscaled_m
                << ",\"hpl_floor_m\":" << est.hpl_floor_m
                << ",\"vpl_floor_m\":" << est.vpl_floor_m
                << ",\"pl_e_m\":" << est.pl_e_m
                << ",\"pl_n_m\":" << est.pl_n_m
                << ",\"pl_u_m\":" << est.pl_u_m
                << ",\"chi2_stat\":" << est.chi2_stat
                << ",\"max_ss_ratio\":" << est.max_ss_ratio
                << ",\"mean_sigma_pr_m\":" << est.mean_sigma_pr_m
                << ",\"max_p_fault\":" << est.max_p_fault
                << ",\"alert\":" << (est.alert ? "true" : "false")
                << ",\"available\":" << (est.available ? "true" : "false")
                << ",\"bias_frozen\":" << (est.bias_frozen ? "true" : "false")
                << ",\"num_excluded_fde\":" << est.num_excluded_fde
                << ",\"num_pr\":" << est.num_pr_factors
                << ",\"num_doppler\":" << est.num_doppler_factors
                << ",\"clock_reset\":" << (est.clock_reset_detected ? "true" : "false");
      if (cfg.lidar_enabled) {
        jsonl_out << ",\"lidar_used\":" << (est.lidar_used ? "true" : "false")
                  << ",\"lidar_degenerate\":" << (est.lidar_degenerate ? "true" : "false")
                  << ",\"lidar_min_eig\":" << est.lidar_min_eig;
      }
      jsonl_out << "}\n";
    }
    ++written;
  }
  const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - t_start)
                              .count();
  auto computeStats = [](std::vector<double>& v, double& mean_out, double& p95_out) {
    if (v.empty()) {
      mean_out = 0.0;
      p95_out = 0.0;
      return;
    }
    double sum = 0.0;
    for (double x : v) sum += x;
    mean_out = sum / static_cast<double>(v.size());
    std::sort(v.begin(), v.end());
    const std::size_t idx95 = static_cast<std::size_t>(
        std::min<double>(static_cast<double>(v.size() - 1),
                         std::floor(0.95 * static_cast<double>(v.size() - 1))));
    p95_out = v[idx95];
  };
  double mean_hpl = 0.0;
  double p95_hpl = 0.0;
  double mean_vpl = 0.0;
  double p95_vpl = 0.0;
  computeStats(hpl_samples, mean_hpl, p95_hpl);
  computeStats(vpl_samples, mean_vpl, p95_vpl);

  std::cout << "[m02_headless_runner] variant=" << args.variant_name << " wrote " << written
            << " TUM poses to " << args.out_tum_path
            << " (sat_pos_is_sagnac=" << cfg.sat_pos_is_sagnac << " pr_factors=" << total_pr
            << " dop_factors=" << total_dop << " engine_clock_resets=" << engine_resets
            << " elapsed_ms=" << elapsed_ms << ")\n";
  std::cout << std::fixed << std::setprecision(3)
            << "[m02_headless_runner] integrity: mean_hpl=" << mean_hpl
            << "m p95_hpl=" << p95_hpl << "m mean_vpl=" << mean_vpl << "m p95_vpl=" << p95_vpl
            << "m alert_epochs=" << alert_epochs << "/" << written
            << " available_epochs=" << available_epochs << "/" << written
            << " bias_frozen_epochs=" << bias_frozen_epochs << "/" << written
            << " total_fde_exclusions=" << total_fde_exclusions << "\n";
  return 0;
#else
  std::cout << "[m02_headless_runner] built without GTSAM (FGO_HAS_GTSAM=0); "
               "trace validation completed without running BatchFixedLagSmoother.\n";
  return 0;
#endif
}
