# `SPEC.md` — Authoritative Technical Specification (`fgo_integrity`)

> **Precedence:** This specification incorporates all **7 critical errata** from [`deep_research/02_blueprint_review_errata_and_data_plan.md`](deep_research/02_blueprint_review_errata_and_data_plan.md) and overrides `deep_research/01_blueprint_v1.md` wherever they differ.

---

## 1. System Scope & Coordinate Frames

`fgo_integrity` is a **discrete-time fixed-lag GNSS/IMU(/LiDAR) factor-graph localization and integrity-monitoring stack** with:
1. A dependency-light **Python reference & evaluation engine** (`src/fgo_integrity/`) for rapid verification of Woodbury downdating, radial ARAIM protection levels, monotone safety clamps, and synthetic spoofing experiments (`M00`).
2. A **ROS 2 Jazzy / C++20 core** (`ros2_ws/src/`) built on GTSAM 4.3+ (`fgo_integrity_core` decoupled from ROS 2 for headless HPC execution, plus thin `fgo_integrity_ros` lifecycle wrapper and `fgo_integrity_msgs`).
3. **Civil defensive scope only:** observable-level jamming/spoofing simulation and integrity monitoring. No RF generation, transmission, or certification claims.

### Coordinate Frames & State Vector
- **Global earth frame:** `ecef` (WGS-84).
- **Local navigation frame:** `enu` anchored at the first valid SPP fix $p_0^e$. Conversion: $p_a^e = p_0^e + R_n^e (p_k^n + R_{b,k}^n l^b)$.
- **Body frame:** `imu_link` with fixed antenna lever arm $l^b$ specified per dataset in `extrinsics.yaml`.
- **Keyframe state at GNSS epoch $k$ (dimension $15 + n_{\text{sys}} + 1$):**
  $$x_k = \big(T_k \in \text{SE}(3),\; v_k^n \in \mathbb{R}^3,\; b_k = [b_a; b_g] \in \mathbb{R}^6,\; c_k = [\delta t_{r,1\dots n_{\text{sys}}}; \delta\dot{t}_r] \in \mathbb{R}^{n_{\text{sys}}+1}\big)$$
  where clock bias $\delta t_{r,s}$ is in **meters** and clock drift $\delta\dot{t}_r$ is in **m/s**.

---

## 2. Exact Measurement Models & GTSAM `Pose3` Jacobians

### 2.1 Pseudorange Factor (Errata Fix #1)
With Sagnac-corrected satellite position $\tilde{p}_i^s = R_z(\omega_e \tau_i) p_i^s(t_{\text{tx}})$ ($\omega_e = 7.2921151467 \times 10^{-5}\text{ rad/s}$) and receiver-to-satellite unit LOS vector $u_i = (\tilde{p}_i^s - p_a^e)/\|\tilde{p}_i^s - p_a^e\|$:
$$h_{\rho,i}(T_k, c_k) = \|\tilde{p}_i^s - p_a^e\| + \delta t_{r,s(i)} - c\delta t_i^s + I_i + T_i, \qquad e_{\rho,i} = h_{\rho,i} - \tilde{\rho}_i$$

Because `gtsam::Pose3` uses **body-frame right retraction** $T \oplus [\delta\phi^b; \delta\rho^b]$ (`[rot(3), trans(3)]` tangent order):
$$H_{T,\rho} = -u_i^T R_n^e R_{b,k}^n \begin{bmatrix} -[l^b]_\times & I_3 \end{bmatrix} \in \mathbb{R}^{1 \times 6}$$
$$H_{c,\rho} = \begin{bmatrix} 0 \dots \underbrace{1}_{s(i)} \dots 0 & 0 \end{bmatrix} \in \mathbb{R}^{1 \times (n_{\text{sys}}+1)}$$

### 2.2 Doppler Factor with Sagnac Range-Rate (Errata Fix #1)
With measured range-rate $\tilde{\dot{\rho}}_i = -\lambda_i f_{D,i}$ and antenna velocity $v_a^e = R_n^e \big(v_k^n + R_{b,k}^n ((\tilde{\omega}_k - b_{g,k}) \times l^b)\big)$:
$$h_{\dot{\rho},i}(T_k, v_k^n, b_{g,k}, c_k) = u_i^T (v_i^s - v_a^e) + \frac{\omega_e}{c}\big(v_{i,y}^s p_{a,x}^e + p_{i,y}^s v_{a,x}^e - v_{i,x}^s p_{a,y}^e - p_{i,x}^s v_{a,y}^e\big) + \delta\dot{t}_r - c\delta\dot{t}_i^s$$

*(Verify Doppler sign convention per dataset driver on epoch 1.)*

### 2.3 IMU Factor Topology (Errata Fix #5)
**LOCK:** Use **`gtsam::ImuFactor(X_i, V_i, X_j, V_j, B_i, preintegrated)`** paired with an **explicit `gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>(B_i, B_j, zero_bias, rw_noise)`**.
- **Forbidden:** combining `gtsam::CombinedImuFactor` with a separate `BetweenFactor<ConstantBias>` (double-counts bias random walk!).
- During `STATE_ALERT`, tighten bias RW ($0.1\times$) or attach an anchor `PriorFactor<ConstantBias>(B_k, b_last_clean, tight_sigma)` so slow spoofing cannot be absorbed into $b_a$.

### 2.4 Clock Process Model & u-blox 1 ms Reset Handler
$$c_{k+1} = F c_k + w, \quad F = \begin{bmatrix} I_{n_{\text{sys}}} & \Delta t \cdot \mathbf{1} \\ 0 & 1 \end{bmatrix}$$
When $|\Delta \tilde{\rho}_{\text{median}}| > 10^5\text{ m}$ between consecutive epochs (typical u-blox $\pm 1\text{ ms} \approx \pm 299.8\text{ km}$ clock step), inflate clock-bias process variance to $(10^6\text{ m})^2$ for that step.

---

## 3. Separated Ablation Ladder (Errata Fix #2)

**Rule:** Never stack IRLS robust kernels inside a factor graph whose posterior is then downdated with **unweighted** Woodbury formulas.

| Variant | Factor Graph Noise Models | Integrity / FDE Layer | Formal PL Claim? |
| :--- | :--- | :--- | :--- |
| **`M0_l2`** | Pure L2 Gaussian ($\sigma_i^2$ from el/$C/N_0$) | None | No |
| **`M1_robust`** | Barron/Cauchy IRLS + optional epoch-local GNC | Heuristic outlier weighting | No |
| **`M2_araim`** | **Pure L2 Gaussian** (hard-exclude faulted sats) | $\chi^2$ + Woodbury SS-FDE + ARAIM (`P_sat = 1e-5`) | Analytical Gaussian (under assumptions) |
| **`M3_hybrid`** | **Pure L2 Gaussian** with clamped ONNX $\hat{\sigma}_i^2$ | Same Woodbury SS-FDE + dynamic $\hat{P}_{\text{fault},i}$ + split-conformal $s \ge 1$ | Monotone-inflated empirical aid ($\ge \text{PL}_{\text{floor}}$) |

---

## 4. Joint `(Pose3, Clock)` Woodbury Downdate & Radial ARAIM PL (Errata Fixes #3 & #4)

### 4.1 Exact Joint Marginal Extraction
Extract the joint posterior covariance $P^{(0)}$ over **both** pose and clock keys $\mathcal{K}_c = \{X(k), C(k)\}$ (include $V(k), B(k)$ when Doppler rows enter SS modes):
```cpp
gtsam::KeyVector keys = {X(k), C(k)};
gtsam::JointMarginal jm = smoother_.getISAM2().jointMarginalCovariance(keys);
// Extract explicit blocks via jm(X(k), X(k)), jm(X(k), C(k)), jm(C(k), C(k))
```
*(Escape hatch: if iSAM2 cache shows numerical drift after factor removals, fall back to `gtsam::BatchFixedLagSmoother` / `gtsam::Marginals` over the 10 s window.)*

### 4.2 Woodbury Downdate (Linearized at $\hat{x}^{(0)}$)
For residual convention $e_k(x) = h_k(x) - z_k$, subset Jacobian $H_k$, and noise covariance $R_k$:
$$S_k = R_k - H_k P^{(0)} H_k^T$$
$$P^{(k)} = P^{(0)} + P^{(0)} H_k^T S_k^{-1} H_k P^{(0)}$$
$$\delta x^{(k)} = \hat{x}^{(k)} - \hat{x}^{(0)} = +P^{(k)} H_k^T R_k^{-1} e_k(\hat{x}^{(0)})$$
Rotate the $3 \times 3$ translation block from GTSAM body tangent to ENU **after** subtracting $P^{(0)}$:
$$\Delta_{\text{ENU}}^{(k)} = R_{b,k}^n \, \delta\rho^{b,(k)}, \qquad \Sigma_{ss,\text{ENU}}^{(k)} = R_{b,k}^n \big(P_{\delta\rho\delta\rho}^{(k)} - P_{\delta\rho\delta\rho}^{(0)}\big) (R_{b,k}^n)^T$$

### 4.3 Nominal Bias Projection & Radial `HPL`
Under subset $k$ (faulted indices $\mathcal{F}_k$ removed), the ENU position sensitivity matrix to current-epoch pseudoranges is:
$$S_{\text{pos}}^{(k)} = \begin{bmatrix} 0_{3\times 3} & R_{b,k}^n & 0_{3\times(n_{\text{sys}}+1)} \end{bmatrix} P^{(k)} H_{\text{all}}^T R_{(k)}^{-1}, \qquad b_{k,q} = \sum_{i \notin \mathcal{F}_k} |(S_{\text{pos}}^{(k)})_{q,i}| b_{\text{nom},i}$$
Solve 1D bisection for $\text{PL}_E, \text{PL}_N, \text{PL}_U$ with $\text{PHMI}_E = \text{PHMI}_N = \frac{1}{2}\text{PHMI}_H$:
$$2Q\!\left(\frac{\text{PL}_q - b_{0,q}}{\sigma_{0,q}}\right) + \sum_{k=1}^{N_{\text{modes}}} P_{f,k}\, Q\!\left(\frac{\text{PL}_q - T_{k,q} - b_{k,q}}{\sigma_{k,q}}\right) = \text{PHMI}_q \left(1 - \frac{P_{\text{NM}}}{\text{PHMI}_H + \text{PHMI}_V}\right)$$
Combine horizontally via Euclidean norm (**never** $\max(\text{PL}_E, \text{PL}_N)$):
$$\text{HPL} = \sqrt{\text{PL}_E^2 + \text{PL}_N^2}, \qquad \text{VPL} = \text{PL}_U$$

---

## 5. Regularized Differentiable Gauss–Newton & Ground-Truth Labeling (Errata Fixes #6 & #7)

- **Damped Prior-Conditioned diff-GN:** $\tilde{\Lambda}_k(\theta) = \Lambda_{\text{prior},k} + J_k^T W(\theta) J_k + 10^{-6} I$, solved via `torch.linalg.cholesky_ex` to prevent `NaN` gradients in deep urban canyons when $n_{\text{sat}} < 4$.
- **GT Clock Offset Estimation:** NovAtel SPAN-CPT GT does not expose the u-blox clock offset; estimate $\hat{\delta t}_{r,s}^{\text{GT}}$ per epoch using a weighted median / Huber fit on open-sky anchor satellites ($\text{el} > 35^\circ$, $C/N_0 > 40\text{ dB-Hz}$) before labeling multipath/NLOS residuals $r_i^{\text{GT}}$.
- **Receiver-Normalized $C/N_0$:** Use $\widetilde{C/N_0}_i = C/N_{0,i} - P_{95,\text{open-sky}}(C/N_0)_{\text{rx}}$ to bridge smartphone (GSDC) and u-blox receivers. Maintain separate checkpoints: `uncert_ublox_mit.onnx` (MIT/Apache-2.0 clean) vs. `uncert_multi_nc.onnx` (research NC-licensed).
- **Conformal Honesty:** Split-conformal inflation $s_{\text{off}} \ge 1$ is frozen at deployment. Online ACI requires ground truth and is used strictly as an offline replay drift diagnostic.

---

## 6. Hard System Invariants (`I1–I8`)

| ID | Invariant | Verification Gate |
| :--- | :--- | :--- |
| **`I1`** | Analytical vs numerical Jacobian error $< 10^{-6}$ | `gtest` (`gtsam::numericalDerivative*`) in M02 |
| **`I2`** | Woodbury vs full linear re-solve error $< 10^{-9}$ and $S_k \succ 0$ | `tests/test_woodbury_exactness.py` (M00) + `gtest` (M04) |
| **`I3`** | Monotone ML clamp: $\hat{\sigma}_i \ge \sigma_{\text{floor}}(\text{el}_i)$, $\hat{P}_{\text{fault},i} \ge P_{\text{sat,min}} \implies \text{PL}_{\text{M3}} \ge \text{PL}_{\text{floor}}$ | `tests/test_safety_clamps.py` (M00) + `gtest` (M05) |
| **`I4`** | Radial HPL: $\text{HPL} = \sqrt{\text{PL}_E^2 + \text{PL}_N^2} \ge \max(\text{PL}_E, \text{PL}_N)$ | `tests/test_araim_pl.py` (M00) |
| **`I5`** | Conformal scale $s \ge 1.0$ (never shrinks analytical PL) | `tests/test_safety_clamps.py` (M00) |
| **`I6`** | Zero geographic train/test leakage ($\ge 500\text{ m}$ geofence; Mong Kok held out) | `data/DATASETS.yaml` & `splits.yaml` audit (M01/M05) |
| **`I7`** | Zero GPL or `gnssFGO` code in repository or linked binaries | License audit table + CI check (M00–M07) |
| **`I8`** | Deterministic reproducibility given fixed seed | `tests/test_synthetic_smoke.py` (M00) + manifest hash (M06) |
