#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "fgo_integrity/fusion_engine.hpp"
#include "fgo_integrity_msgs/msg/factor_graph_diagnostics.hpp"
#include "fgo_integrity_msgs/msg/gnss_obs_array.hpp"
#include "fgo_integrity_msgs/msg/integrity_status.hpp"
#include "fgo_integrity_msgs/msg/protection_level_stamped.hpp"
#include "geometry_msgs/msg/pose_with_covariance_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/lifecycle_node.hpp"
#include "sensor_msgs/msg/imu.hpp"

namespace fgo_ros {

using CallbackReturn =
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;

inline fgo::FusionVariant parseVariant(const std::string& name) {
  if (name == "m1_robust") return fgo::FusionVariant::M1_robust;
  if (name == "m2_araim") return fgo::FusionVariant::M2_araim;
  if (name == "m3_hybrid") return fgo::FusionVariant::M3_hybrid;
  return fgo::FusionVariant::M0_l2;
}

class FgoIntegrityNode final : public rclcpp_lifecycle::LifecycleNode {
 public:
  explicit FgoIntegrityNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions())
      : rclcpp_lifecycle::LifecycleNode("fgo_integrity_node", options) {
    declare_parameter<std::string>("variant", "m2_araim");
    declare_parameter<double>("lag_window_s", 10.0);
    declare_parameter<double>("al_h_m", 15.0);
    declare_parameter<double>("al_v_m", 15.0);
    declare_parameter<bool>("lidar_enabled", false);
    declare_parameter<double>("lidar_degen_threshold", 50.0);
    declare_parameter<std::string>("hybrid_model_path", "");
    declare_parameter<std::string>("hybrid_config_path", "");
    declare_parameter<std::vector<double>>("origin_ecef_m", {-2418181.5, 5385962.3, 2405305.2});
    declare_parameter<std::vector<double>>("lever_arm_body_m", {0.0, 0.86, -0.31});
  }

  CallbackReturn on_configure(const rclcpp_lifecycle::State& /*state*/) override {
    fgo::FusionConfig cfg;
    cfg.variant = parseVariant(get_parameter("variant").as_string());
    cfg.lag_window_s = get_parameter("lag_window_s").as_double();
    cfg.araim.al_h_m = get_parameter("al_h_m").as_double();
    cfg.araim.al_v_m = get_parameter("al_v_m").as_double();
    cfg.lidar_enabled = get_parameter("lidar_enabled").as_bool();
    cfg.lidar_degen_threshold = get_parameter("lidar_degen_threshold").as_double();

    const auto hybrid_cfg_path = get_parameter("hybrid_config_path").as_string();
    if (!hybrid_cfg_path.empty()) {
      fgo::loadHybridConfigYaml(hybrid_cfg_path, cfg.hybrid);
      cfg.araim.conformal_scale_h = cfg.hybrid.conformal_scale_h;
      cfg.araim.conformal_scale_v = cfg.hybrid.conformal_scale_v;
    }
    const auto model_path = get_parameter("hybrid_model_path").as_string();
    if (!model_path.empty()) {
      cfg.hybrid.model_path = model_path;
    }

    const auto origin = get_parameter("origin_ecef_m").as_double_array();
    if (origin.size() == 3) {
      cfg.origin_ecef_m = Eigen::Vector3d(origin[0], origin[1], origin[2]);
    }
    const auto lever = get_parameter("lever_arm_body_m").as_double_array();
    if (lever.size() == 3) {
      cfg.lever_arm_body_m = Eigen::Vector3d(lever[0], lever[1], lever[2]);
    }

    engine_ = std::make_unique<fgo::BatchFixedLagFusionEngine>(cfg);

    pose_pub_ = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>("/fgo/pose", 10);
    pl_pub_ = create_publisher<fgo_integrity_msgs::msg::ProtectionLevelStamped>(
        "/fgo/protection_level", 10);
    status_pub_ =
        create_publisher<fgo_integrity_msgs::msg::IntegrityStatus>("/fgo/integrity_status", 10);
    diag_pub_ = create_publisher<fgo_integrity_msgs::msg::FactorGraphDiagnostics>(
        "/fgo/diagnostics", 10);

    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
        "/imu/data", rclcpp::SensorDataQoS(),
        [this](sensor_msgs::msg::Imu::ConstSharedPtr msg) { onImu(*msg); });
    gnss_sub_ = create_subscription<fgo_integrity_msgs::msg::GnssObsArray>(
        "/gnss/obs", 10,
        [this](fgo_integrity_msgs::msg::GnssObsArray::ConstSharedPtr msg) { onGnss(*msg); });
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_activate(const rclcpp_lifecycle::State& state) override {
    LifecycleNode::on_activate(state);
    active_ = true;
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_deactivate(const rclcpp_lifecycle::State& state) override {
    active_ = false;
    LifecycleNode::on_deactivate(state);
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_cleanup(const rclcpp_lifecycle::State& /*state*/) override {
    active_ = false;
    imu_sub_.reset();
    gnss_sub_.reset();
    pose_pub_.reset();
    pl_pub_.reset();
    status_pub_.reset();
    diag_pub_.reset();
    engine_.reset();
    return CallbackReturn::SUCCESS;
  }

 private:
  void onImu(const sensor_msgs::msg::Imu& msg) {
    if (!active_ || !engine_) return;
    fgo::ImuMeasurement imu;
    imu.timestamp_s = rclcpp::Time(msg.header.stamp).seconds();
    imu.accel_mps2 = Eigen::Vector3d(msg.linear_acceleration.x, msg.linear_acceleration.y,
                                     msg.linear_acceleration.z);
    imu.gyro_radps =
        Eigen::Vector3d(msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z);
    engine_->addImu(imu);
  }

  void onGnss(const fgo_integrity_msgs::msg::GnssObsArray& msg) {
    if (!active_ || !engine_) return;
    const auto t0 = std::chrono::steady_clock::now();
    fgo::GnssEpochInput ep;
    ep.timestamp_s = rclcpp::Time(msg.header.stamp).seconds();
    ep.obs.reserve(msg.obs.size());
    for (const auto& o : msg.obs) {
      fgo::GnssSatMeasurement m;
      m.key = fgo::SatKey{o.sys, o.prn, o.signal};
      m.pseudorange_m = o.pseudorange_m;
      m.doppler_hz = o.doppler_hz;
      m.cn0_dbhz = o.cn0_dbhz;
      m.elevation_rad = o.elevation_rad;
      m.azimuth_rad = o.azimuth_rad;
      m.sigma_pr_m = std::max(0.1, static_cast<double>(o.sigma_pr_m));
      m.sigma_rr_mps = std::max(0.02, static_cast<double>(o.sigma_dop_mps));
      m.excluded = o.excluded;
      ep.obs.push_back(m);
    }
    const fgo::FusionEstimate est = engine_->addGnssEpoch(ep);
    if (!est.valid) return;
    const double solve_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    geometry_msgs::msg::PoseWithCovarianceStamped pose_msg;
    pose_msg.header = msg.header;
    pose_msg.pose.pose.position.x = est.pos_enu_m.x();
    pose_msg.pose.pose.position.y = est.pos_enu_m.y();
    pose_msg.pose.pose.position.z = est.pos_enu_m.z();
    pose_msg.pose.pose.orientation.x = est.quat_body_to_enu.x();
    pose_msg.pose.pose.orientation.y = est.quat_body_to_enu.y();
    pose_msg.pose.pose.orientation.z = est.quat_body_to_enu.z();
    pose_msg.pose.pose.orientation.w = est.quat_body_to_enu.w();
    pose_pub_->publish(pose_msg);

    fgo_integrity_msgs::msg::ProtectionLevelStamped pl_msg;
    pl_msg.header = msg.header;
    pl_msg.hpl_m = est.hpl_m;
    pl_msg.vpl_m = est.vpl_m;
    pl_msg.pl_e_m = est.pl_e_m;
    pl_msg.pl_n_m = est.pl_n_m;
    pl_msg.hpl_gauss_m = est.hpl_unscaled_m;
    pl_msg.conformal_scale = engine_->config().araim.conformal_scale_h;
    pl_msg.al_h_m = engine_->config().araim.al_h_m;
    pl_msg.al_v_m = engine_->config().araim.al_v_m;
    pl_pub_->publish(pl_msg);

    fgo_integrity_msgs::msg::IntegrityStatus st_msg;
    st_msg.header = msg.header;
    st_msg.state = est.alert ? fgo_integrity_msgs::msg::IntegrityStatus::STATE_ALERT
                             : (est.available
                                    ? fgo_integrity_msgs::msg::IntegrityStatus::STATE_NOMINAL
                                    : fgo_integrity_msgs::msg::IntegrityStatus::STATE_UNAVAILABLE);
    st_msg.chi2_stat = est.chi2_stat;
    st_msg.n_sats_used = static_cast<std::uint16_t>(est.num_pr_factors);
    st_msg.available = est.available;
    status_pub_->publish(st_msg);

    fgo_integrity_msgs::msg::FactorGraphDiagnostics diag_msg;
    diag_msg.header = msg.header;
    diag_msg.n_factors = static_cast<std::uint32_t>(est.num_pr_factors + est.num_doppler_factors);
    diag_msg.solve_ms = solve_ms;
    diag_msg.lidar_min_eig = est.lidar_min_eig;
    diag_pub_->publish(diag_msg);
  }

  bool active_{false};
  std::unique_ptr<fgo::BatchFixedLagFusionEngine> engine_;
  rclcpp_lifecycle::LifecyclePublisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr
      pose_pub_;
  rclcpp_lifecycle::LifecyclePublisher<fgo_integrity_msgs::msg::ProtectionLevelStamped>::SharedPtr
      pl_pub_;
  rclcpp_lifecycle::LifecyclePublisher<fgo_integrity_msgs::msg::IntegrityStatus>::SharedPtr
      status_pub_;
  rclcpp_lifecycle::LifecyclePublisher<fgo_integrity_msgs::msg::FactorGraphDiagnostics>::SharedPtr
      diag_pub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<fgo_integrity_msgs::msg::GnssObsArray>::SharedPtr gnss_sub_;
};

}  // namespace fgo_ros
