# `fgo_integrity` — Blueprint Technical Review, Critical Errata & Phase-0 Data Plan

**Companion to:** `fgo_integrity_ Research and Engineering Blueprint for GNSS_IMU Factor Graph Integrity Monitoring.md` (v1.0, 26 Dec 2026)  
**Purpose:** Fix mathematical, GTSAM C++ API, ARAIM, ML-training, and dataset-preprocessing bugs in the v1.0 Deep Research Blueprint **before** locking `SPEC.md` and collecting datasets. Treat **this document as authoritative** wherever it overrides v1.0.

---

## Executive Assessment of Blueprint v1.0

Blueprint v1.0 is **~85% strong**:
- **What it nailed:** Clean-room architectural separation from RWTH IRT's continuous-time `gnssFGO`; strict GPL quarantine (`GVINS`, `gnss_comm`, `IC-GVINS`, `FAST-LIO2`, `evo` kept out of linked C++ binaries; Foxglove 2.0 replaced with MPL-2.0 Lichtblick + MIT/Apache-2.0 Rerun); honest framing of Conformal Prediction (`ACI` requires online ground truth, so runtime uses split-conformal inflation $s \ge 1$); and anchoring on **Hu et al. (2026, `arXiv:2610.32259`)** + **CredibleDFGO (Qian et al., 2026, `arXiv:2605.06100`)** + **FGI Jammertest 2025**.
- **What is broken or missing (would cause solver/test failures during coding):** **7 technical bugs** in Lie-group Jacobians, IRLS-vs-Woodbury matrix definiteness, GTSAM 4.3 joint marginal extraction, ARAIM radial `HPL` + bias projection math, `CombinedImuFactor` graph topology, differentiable Gauss–Newton singularity, and dataset clock/frame/license traps.

---

## Part 1 — Seven Critical Math & C++ Bugs (Must Fix Before Coding)

### Bug 1: GTSAM `Pose3` Right-Tangent Jacobian & Missing Lever-Arm Rotation (§2c, Line 62)

- **What v1.0 wrote:** $\partial \rho / \partial p = -u_i^T R_n^e$ (world-frame position derivative, zero rotation block).
- **Why it fails:** `gtsam::Pose3` uses **body-frame right retraction** by default:
  $$T \oplus \xi = T \operatorname{Exp}\!\left(\begin{bmatrix}\delta\phi^b \\ \delta\rho^b\end{bmatrix}\right) \implies R_b^n \leftarrow R_b^n \operatorname{Exp}(\delta\phi^b), \quad p^n \leftarrow p^n + R_b^n \delta\rho^b$$
  Blueprint §2a (Line 48) correctly noted that `Pose3` translation covariance is in the body frame ($P_p^n = R_b^n P_{\text{trans}} (R_b^n)^T$), **but §2c wrote the Jacobian in the ENU frame and dropped the lever-arm rotation derivative**. Implementing Line 62 inside a `gtsam::NoiseModelFactorN<gtsam::Pose3, gtsam::Vector>` will immediately fail `gtsam::numericalDerivative` whenever vehicle yaw $\neq 0$ or lever arm $l^b \neq 0$.
- **Authoritative Fix (Pseudorange Factor):**
  Define GTSAM residual $e_{\rho,i}(T_k, c_k) = h_{\rho,i}(T_k, c_k) - \tilde{\rho}_i$, where $p_a^e(T_k) = p_0^e + R_n^e (p_k^n + R_{b,k}^n l^b)$ and unit LOS vector $u_i = \frac{\tilde{p}_i^s - p_a^e}{\|\tilde{p}_i^s - p_a^e\|}$ points from receiver to satellite.
  - $1 \times 6$ Jacobian w.r.t. `Pose3` tangent $\xi = [\delta\phi^b; \delta\rho^b]$:
    $$H_{T, \rho} = -u_i^T R_n^e R_{b,k}^n \begin{bmatrix} -[l^b]_\times & I_3 \end{bmatrix}$$
  - $1 \times (n_{\text{sys}} + 1)$ Jacobian w.r.t. clock state $c_k = [\delta t_{r,1\dots n_{\text{sys}}}; \delta\dot{t}_r]$ (in meters and m/s):
    $$H_{c, \rho} = \begin{bmatrix} 0 \dots \underbrace{1}_{s(i)} \dots 0 & 0 \end{bmatrix}$$
- **Authoritative Fix (Doppler Factor & Sagnac Range-Rate Term):**
  Define measured range-rate $\tilde{\dot{\rho}}_i = -\lambda_i f_{D,i}$ *(verify sign convention per receiver driver on epoch 1; standard RINEX positive $f_D$ = approaching = negative $\dot{\rho}$)*.
  Include the **Earth-rotation Sagnac range-rate correction** (omitting it creates up to $0.1\text{–}0.3\text{ m/s}$ systematic error, exceeding `doppler_sigma = 0.2` m/s):
  $$h_{\dot{\rho}, i}(T_k, v_k^n, b_{g,k}, c_k) = u_i^T \left(v_i^s - v_a^e\right) + \frac{\omega_e}{c}\left(v_{i,y}^s p_{a,x}^e + p_{i,y}^s v_{a,x}^e - v_{i,x}^s p_{a,y}^e - p_{i,x}^s v_{a,y}^e\right) + \delta\dot{t}_r - c\delta\dot{t}_i^s$$
  where $v_a^e = R_n^e \left(v_k^n + R_{b,k}^n ((\tilde{\omega}_k - b_{g,k}) \times l^b)\right)$.
  Connect the Doppler factor to `(X_k, V_k, B_k, C_k)` (4-way factor) so orientation and gyro-bias lever-arm Jacobians are exact (or explicitly set $l^b$-rate compensation fixed when $\|l^b\| < 0.3\text{ m}$ and test against numerical derivatives).

---

### Bug 2: Stacking `M1` (IRLS Robust Kernel) Inside `M2`/`M3` (Woodbury ARAIM) Causes Non-Positive-Definite Covariances (§1 Line 22, §2f Line 87)

- **What v1.0 wrote:** Ladder `M0 -> M1 (+Barron/GNC) -> M2 (+Woodbury SS-ARAIM)` stacks `M2` on top of `M1`, then downdates $\Lambda_c$ via $P^{(k)} = (\Lambda_c - H_k^T R_k^{-1} H_k)^{-1}$.
- **Why it blows up:**
  1. If `M1` applies an IRLS weight $w_k \in (0, 1)$ (via Barron, Cauchy, or GNC) to measurement $k$, GTSAM adds **only** $w_k H_k^T R_k^{-1} H_k$ to $\Lambda_c$.
  2. If `SolutionSeparationMonitor` then subtracts the **unweighted** $H_k^T R_k^{-1} H_k$, it subtracts *more* information than exists in $\Lambda_c$! Consequently, $S_k = R_k - H_k P^{(0)} H_k^T$ becomes **indefinite/negative**, $P^{(k)}$ loses positive-definiteness, and $\sigma_{ss,k,q}^2 < 0$ (`NaN` thresholds!).
  3. Furthermore, ARAIM's $Q(\cdot)$ tail bounds require linear-Gaussian error propagation on fault-free subsets; non-convex M-estimators distort tail Gaussianity.
- **Authoritative Fix (Clean Ladder Separation):**
  - **`M0` (L2 Baseline):** Tightly coupled GNSS + IMU (+ optional LiDAR) with standard L2 Gaussian factors ($\sigma_i^2$ from elevation/$C/N_0$ model), no FDE.
  - **`M1` (Robust Heuristic FGO):** `M0` + Barron robust kernel / epoch-local GNC (standard robotics outlier rejection baseline; **no** formal ARAIM PL claim).
  - **`M2` (Analytical Integrity FGO):** `M0` (**pure L2 Gaussian noise models in GTSAM**, NO hidden IRLS downweighting!) + $\chi^2$/Solution-Separation FDE + Woodbury ARAIM `HPL`/`VPL` using static $P_{\text{sat}} = 10^{-5}$. Faulty satellites are **hard-excluded** (`removeFactorIndices`), keeping remaining factors strictly Gaussian.
  - **`M3` (Grey-Box Hybrid Integrity FGO):** `M2` (**pure L2 Gaussian noise models in GTSAM**) where the Gaussian variance itself is predicted by the clamped ONNX network ($R_{i} = \hat{\sigma}_i^2 \ge \sigma_{\text{floor}}^2(\text{el}_i)$) alongside dynamic fault priors $\hat{P}_{\text{fault}, i} \ge P_{\text{sat,min}}$, using the **exact same** $R_i$ in GTSAM and in Woodbury, followed by split-conformal scaling $s \ge 1$.

---

### Bug 3: Woodbury Downdate Requires Joint `(Pose3, Clock)` Marginal Covariance & Valid GTSAM 4.3 APIs (§2f Line 87, §7 Line 343, §8.3 Line 390)

- **What v1.0 wrote:** `gtsam::Matrix currentInformation() const;` on `IncrementalFixedLagSmoother`, and $3 \times 3$ / $6 \times 6$ position-only $P_0$ intuition.
- **Two bugs here:**
  1. **Math bug:** Pseudorange Jacobian $H_k$ has nonzero columns for **both** `Pose3` $X_k$ **and** `Clock` $C_k$. If $P^{(0)}$ omits the clock block and the position–clock cross-covariance $P_{XC}^{(0)}$, Woodbury downdating assumes the receiver clock offset is perfectly known when a satellite is dropped—massively underestimating $\sigma_{ss}$ and `VPL`/`HPL` (especially since vertical position and receiver clock bias are $\sim 80\text{–}90\%$ correlated!).
  2. **GTSAM 4.3 C++ API bug:** `IncrementalFixedLagSmoother` has **neither** `.currentInformation()` **nor** `.jointMarginalCovariance(...)`. Also note: in GTSAM 4.3.0 builds, check header availability for both `<gtsam/nonlinear/IncrementalFixedLagSmoother.h>` and `<gtsam_unstable/nonlinear/IncrementalFixedLagSmoother.h>` via CMake `check_include_file_cxx` (and link `gtsam_unstable` if required by the distro/tag).
- **Authoritative Fix:**
  1. Query the **joint marginal covariance** over current pose and clock keys $\mathcal{K}_c = \{X(k), C(k)\}$ (dimension $d_c = 6 + n_{\text{sys}} + 1$; include $V(k), B(k)$ of full dim $15 + n_{\text{sys}} + 1$ if Doppler is included in solution separation):
     ```cpp
     gtsam::KeyVector keys = {X(k), C(k)};
     gtsam::JointMarginal jm = smoother_.getISAM2().jointMarginalCovariance(keys);
     Eigen::MatrixXd P0_joint = jm.fullMatrix(); // (6 + n_sys + 1) x (6 + n_sys + 1)
     ```
     *(Verify `jm` block ordering via `jm(X(k), C(k))` accessor instead of assuming key sort order!)*
  2. Transform the $3 \times 3$ translation block from GTSAM body frame to ENU **after** computing $P^{(k)} - P^{(0)}$ and $\delta x^{(k)}$:
     $$\Delta_{\text{ENU}}^{(k)} = R_{b,k}^n \, \delta\rho^{b,(k)}, \qquad \Sigma_{ss,\text{ENU}}^{(k)} = R_{b,k}^n \left(P_{\delta\rho\delta\rho}^{(k)} - P_{\delta\rho\delta\rho}^{(0)}\right) (R_{b,k}^n)^T$$
  3. **Sign check on mean shift:** With GTSAM error $e_k(x) = h_k(\hat{x}^{(0)}) - z_k$ and innovation $v_k = z_k - h_k(\hat{x}^{(0)}) = -e_k(\hat{x}^{(0)})$, removing subset $k$ shifts the state by:
     $$\delta x^{(k)} = \hat{x}^{(k)} - \hat{x}^{(0)} = -P^{(k)} H_k^T R_k^{-1} v_k = +P^{(k)} H_k^T R_k^{-1} e_k(\hat{x}^{(0)})$$
     Enforce unit test `ctest -R WoodburyExact`: assert $\|\Delta_{\text{ENU}}^{\text{Woodbury}} - \Delta_{\text{ENU}}^{\text{BatchReSolve}}\| < 10^{-8}$ on a fixed linear `GaussianFactorGraph`!

---

### Bug 4: Missing Radial `HPL` Composition & Nominal Bias Projection $b_{k,q}$ (§2f Line 90)

- **What v1.0 missed:** Line 90 writes scalar bisection for $PL_q$ ($q \in \{E, N, U\}$) using $b_{0,q}$ and $b_{k,q}$, but never defines how $PL_E, PL_N$ combine into scalar `HPL`, nor how `b_nom = 0.75` m maps into state-space bias $b_{k,q}$ inside a factor graph!
- **Authoritative Fix (Blanch et al., 2015 Baseline ARAIM adapted to FGO):**
  1. **Integrity Risk Split & Radial `HPL`:**
     Allocate $\text{PHMI}_E = \text{PHMI}_N = \frac{1}{2}\text{PHMI}_H$ (e.g., $5 \times 10^{-6}$ each when $\text{PHMI}_H = 10^{-5}$). Solve 1D bisection for $\text{PL}_E$, $\text{PL}_N$, and $\text{PL}_U$ (with $\text{PHMI}_V = 10^{-5}$), then form the conservative radial horizontal bound:
     $$\text{HPL} = \sqrt{\text{PL}_E^2 + \text{PL}_N^2}, \qquad \text{VPL} = \text{PL}_U$$
     *(Never use $\max(\text{PL}_E, \text{PL}_N)$, which underbounds $45^\circ$ diagonal errors by up to $\sqrt{2}$!)*
  2. **Exact Nominal Bias Projection $b_{k,q}$:**
     Under subset $k$ (with faulted indices $\mathcal{F}_k$ zeroed out in $R_{(k)}^{-1}$), the effective linear sensitivity of current ENU position to current-epoch pseudoranges is:
     $$S_{\text{pos}}^{(k)} = \begin{bmatrix} 0_{3\times 3} & R_{b,k}^n & 0_{3\times(n_{\text{sys}}+1)} \end{bmatrix} P^{(k)} H_{\text{all}}^T R_{(k)}^{-1} \in \mathbb{R}^{3 \times m}$$
     The worst-case projected nominal pseudorange bias on axis $q \in \{E, N, U\}$ is:
     $$b_{k, q} = \sum_{i \notin \mathcal{F}_k} \left|\left(S_{\text{pos}}^{(k)}\right)_{q, i}\right| b_{\text{nom}, i} + b_{\text{prior}, q}$$
     where $b_{\text{prior}, q} = 0$ nominally (or inflated if `contaminated_prior` is active).

---

### Bug 5: Double-Counting IMU Bias Random Walk with `CombinedImuFactor` (§2b Line 58 vs §7b Line 252 & §8.4 Line 407)

- **What v1.0 wrote:** Uses `gtsam::CombinedImuFactor` (§2b Line 58), draws separate `B0 --RW--> B1` factors (§7b Line 252), and says "shrink bias random walk to $0.1\times$ while in ALERT" (§8.4 Line 407).
- **Why that's a GTSAM bug:**
  - `gtsam::CombinedImuFactor(X_i, V_i, X_j, V_j, B_i, B_j, preintegrated)` **already incorporates the bias random-walk constraint** between $B_i$ and $B_j$ inside its $15 \times 15$ preintegrated covariance (`PreintegrationCombinedParams::biasAccCovariance`, `biasOmegaCovariance`)! Adding an extra `BetweenFactor<imuBias::ConstantBias>(B_i, B_j, ...)` **double-counts bias information** (artificially halving bias variance!).
  - Conversely, if you want modular control over bias random-walk Factors (e.g., shrinking RW during `STATE_ALERT`), use **`gtsam::ImuFactor(X_i, V_i, X_j, V_j, B_i, preintegrated)` + explicit `gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>(B_i, B_j, zero_bias, rw_noise)`**!
- **Authoritative Lock:** Use **`gtsam::ImuFactor` + explicit `BetweenFactor<ConstantBias>`** (cleanest for dynamically tightening bias RW during `STATE_ALERT` and adding an anchor prior `PriorFactor<ConstantBias>(B_k, b_last_clean, tight_sigma)` so slow spoofing cannot drag accelerometer bias!).

---

### Bug 6: Differentiable Gauss–Newton Singularity When $n_{\text{sat}} < 4$ & Snapshot-vs-FGO Prior Mismatch (§2g Line 94, §7c Line 262)

- **What v1.0 wrote:** $\delta = (J^T W J)^{-1} J^T W r$, $\hat{\Sigma}_{EN} = [(J^T W J)^{-1}]_{EN}$.
- **Why training will crash with `NaN`:**
  1. In UrbanNav Mong Kok / Deep-Urban and GSDC urban canyons, epochs routinely drop below $3 + n_{\text{sys}}$ visible satellites or suffer rank-deficient geometry ($\text{cond}(J^T W J) > 10^{12}$), causing `torch.linalg.solve` and `ln det` to emit `NaN` gradients on epoch 1.
  2. Snapshot covariance $(J^T W J)^{-1}$ ignores the smoother's propagated prior information $\Lambda_{\text{prior}, k}$, training $\hat{\sigma}_i^2$ for the wrong Fisher information regime.
- **Authoritative Fix:**
  - Dump cached one-step propagated prior pairs $(\bar{x}_k^-, \Lambda_{\text{prior}, k})$ from `M0` on training traces (plus a diagonal fallback regularizer $\Lambda_{\text{reg}} = \operatorname{diag}(\sigma_{\text{reg}}^{-2})$ for pure snapshot pretraining on GSDC).
  - Form the regularized precision matrix $\tilde{\Lambda}_k(\theta) = \Lambda_{\text{prior}, k} + J_k^T W(\theta) J_k + 10^{-6} I$, factorize via `L, info = torch.linalg.cholesky_ex(Lambda_tilde)`, compute $\delta_k = \text{cholesky\_solve}(J_k^T W(\theta) r_k, L)$, extract the $2 \times 2$ EN covariance $\hat{\Sigma}_{EN}$ via `cholesky_inverse(L)`, and compute $\ln\det \hat{\Sigma}_{EN} = 2\sum \ln \operatorname{diag}(L_{EN})$.

---

### Bug 7: Ground-Truth Residual Labeling (`res_GT`) & Smartphone-to-u-blox Domain Gap (§6 Line 215, §8.5 Line 410)

- **Two hidden ML traps in v1.0:**
  1. **Unknown GT Receiver Clock Bias:** NovAtel SPAN-CPT ground truth provides true 6-DOF pose/velocity $p^{\text{GT}}(t)$, **not** the u-blox receiver's internal oscillator clock offset $\delta t_{r,s}(t)$! Computing raw `ρ̃_i - ‖p̃_i^s - p_a^GT‖ + c δt_i^s - I_i - T_i` leaves a $10^3\text{–}10^6\text{ m}$ clock offset!
     - *Fix:* At each training epoch and for each constellation $s$, estimate the reference receiver clock bias $\hat{\delta t}_{r,s}^{\text{GT}}$ via **weighted median / Huber M-estimator** over open-sky anchor satellites ($\text{el}_i > 35^\circ$, $C/N_{0,i} > 40\text{ dB-Hz}$) before computing true multipath/NLOS residual $r_{i}^{\text{GT}}$! If $< 2$ anchor satellites exist in an epoch, interpolate $\hat{\delta t}_{r,s}^{\text{GT}}$ from adjacent epochs via Doppler clock drift.
  2. **GSDC Phone vs. u-blox Antenna Shift:** Smartphone $C/N_0$ is $8\text{–}15\text{ dB-Hz}$ lower than u-blox M8T/ZED-F9P and exhibits duty-cycling carrier slips.
     - *Fix:* Replace raw $C/N_0$ feature with **receiver-calibrated normalized $C/N_0$**: $\widetilde{C/N_0}_i = C/N_{0,i} - P_{95,\text{open-sky}}(C/N_0)_{\text{rx}}$ (and elevation-expected deficit $C/N_{0,i} - \mu_{C/N_0,\text{rx}}(\text{el}_i)$). Train two model checkpoints for ablation:
       - `uncert_ublox_mit.onnx` (trained **exclusively** on MIT-licensed UrbanNav-Medium + synthetic Jammertest attacks — **100% commercially clean Apache-2.0 distributable!**)
       - `uncert_multi_nc.onnx` (pretrained on GSDC + fine-tuned on UrbanNav-Medium + GVINS — tagged **Research / Non-Commercial** due to GSDC/GVINS `CC-BY-NC-SA` terms).

---

## Part 2 — Resolved `[UNVERIFIED]` Citations from §3 & §17

Blueprint v1.0 left 11 foundational references marked `[UNVERIFIED]` and missed Joerger & Pervan (2016). All are now verified:

| Paper | Authors & Year | Venue | Verified Identifier |
| :--- | :--- | :--- | :--- |
| *Factor Graphs for Robot Perception* | F. Dellaert, M. Kaess (2017) | *Foundations and Trends in Robotics*, 6(1–2), 1–139 | `DOI: 10.1561/2300000043` |
| *iSAM2: Incremental Smoothing and Mapping Using the Bayes Tree* | M. Kaess et al. (2012) | *IJRR*, 31(2), 216–235 | `DOI: 10.1177/0278364911430419` |
| *On-Manifold Preintegration for Real-Time Visual-Inertial Odometry* | C. Forster, L. Carlone, F. Dellaert, D. Scaramuzza (2017) | *IEEE T-RO*, 33(1), 1–21 | `DOI: 10.1109/TRO.2016.2597321` · `arXiv:1512.02363` |
| *LIO-SAM: Tightly-coupled Lidar Inertial Odometry via Smoothing and Mapping* | T. Shan et al. (2020) | *IEEE/RSJ IROS* | `arXiv:2007.00258` |
| *FAST-LIO2: Fast Direct LiDAR-Inertial Odometry* | W. Xu, Y. Cai, D. He, J. Lin, F. Zhang (2022) | *IEEE T-RO*, 38(4), 2053–2073 | `arXiv:2107.06829` |
| *Switchable Constraints for Robust Pose Graph SLAM* | N. Sünderhauf, P. Protzel (2012) | *IEEE/RSJ IROS* | `DOI: 10.1109/IROS.2012.6385590` |
| *A General and Adaptive Robust Loss Function* | J. T. Barron (2019) | *IEEE/CVF CVPR* | `arXiv:1701.03077` |
| *Graduated Non-Convexity for Robust Spatial Perception* | H. Yang, P. Antonante, V. Tzoumas, L. Carlone (2020) | *IEEE RA-L*, 5(2), 1127–1134 | `arXiv:1909.08605` |
| *Baseline Advanced RAIM User Algorithm and Possible Improvements* | J. Blanch et al. (2015) | *IEEE TAES*, 51(1), 713–732 | `DOI: 10.1109/TAES.2014.130739` |
| *Solution Separation Versus Residual-Based RAIM* | M. Joerger, F.-C. Chan, B. Pervan (2014) | *NAVIGATION*, 61(4), 273–291 | `DOI: 10.1002/navi.71` |
| *Fault Detection and Exclusion Using Solution Separation and Chi-Squared ARAIM* | M. Joerger, B. Pervan (2016) | *IEEE TAES*, 52(2), 726–742 | `DOI: 10.1109/TAES.2016.140892` *(missed by v1.0)* |
| *PyPose: A Library for Robot Learning with Physics-based Optimization* | C. Wang et al. (2023) | *IEEE/CVF CVPR* | `arXiv:2209.15428` |
| *Theseus: A Library for Differentiable Nonlinear Optimization* | L. Pineda et al. (2022) | *NeurIPS* | `arXiv:2207.09442` |

---

## Part 3 — Data-Collection Traps & Phase-0 Data Acquisition Plan

Before downloading anything, lock these **four dataset-specific engineering rules** so your `.mcap` conversion pipeline does not silently corrupt timestamps or frames:

### Four Dataset Traps Nobody Tells You About
1. **u-blox 1 ms Receiver Clock Resets in RINEX (`UrbanNav`):**
   u-blox M8T/ZED-F9P receivers keep internal clock bias within $\pm 1\text{ ms}$ by injecting discrete $\pm 1\text{ ms}$ steps into both the RINEX epoch reception timestamp and the raw pseudorange ($\approx \pm 299,792.458\text{ m}$). In `rinex2mcap`, always evaluate satellite transmission time $t_{\text{tx}} = t_{\text{rx,RINEX}} - \tilde{\rho}_i / c$ consistently, and trigger a **clock-bias variance reset** (large process noise $Q_{\text{reset}} = (10^6\text{ m})^2$ on `BetweenFactor` of $C_k$) whenever $|\Delta\tilde{\rho}_{\text{median}}| > 10^5\text{ m}$ between consecutive epochs!
2. **NovAtel SPAN-CPT Azimuth Convention (`UrbanNav` & `UrbanLoco`):**
   NovAtel `INSPVAX` / IE ground-truth files report azimuth **clockwise from North** (NED convention: $0^\circ = \text{North}, 90^\circ = \text{East}$), whereas ROS 2 `ENU` yaw is **counter-clockwise from East** ($0^\circ = \text{East}, 90^\circ = \text{North}$):
   $$\psi_{\text{ENU}} = \operatorname{wrapToPi}\!\left(\frac{\pi}{2} - \psi_{\text{NovAtel}}\right)$$
   Getting this wrong rotates the antenna lever arm $R_b^n l^b$ by up to $180^\circ$ ($0.5\text{–}1.5\text{ m}$ systematic position error during turns!). Always plot the first 50 m of `gt2tum` velocity heading $\operatorname{atan2}(v_N, v_E)$ against $\psi_{\text{ENU}}$ as an automated sanity check!
3. **GVINS Ground-Truth Dropout Masking (`GVINS-Dataset`):**
   In `complex_environment` (and brief segments of `urban_driving`), `/ublox_driver/receiver_pvt` loses RTK Fixed integer status under overpasses/foliage. Only treat epochs with RTK fixed flag (`carr_soln == 2` / horizontal accuracy $< 0.05\text{ m}$) as valid ground truth for ATE, Stanford diagrams, and ML supervision!
4. **License Hygiene on Disk & Git (`CC-BY-NC-SA` vs `Apache-2.0`):**
   - **Never commit** dataset bags/RINEX files to Git (`.gitignore` `data/`, `bags/`, `*.mcap`, `*.bag`, `*.obs`, `*.nav`, `*.sbf`, `*.ubx`), except one **100% synthetic 15-second `.mcap` fixture** generated from analytical circular trajectory equations for GitHub Actions CI.
   - Keep raw downloads under `/home/om/projects/personal/fgo_integrity/data/raw/` (or a symlinked external/workstation drive) with SHA-256 manifest verification.

### Recommended Download Order & Disk Budget (Start Small, Validate End-to-End First!)

Do **NOT** download 500 GB of raw I/Q (`Tuni2025` / `TEXBAT`) in Phase 0—you do not need an SDR receiver for v1.0! Download in **3 waves** (~45–70 GB total):

| Wave | Dataset & Specific Sequences | Est. Size | Where to Get It | Immediate Validation Check |
| :--- | :--- | :--- | :--- | :--- |
| **Wave 1 (MVP & Pipeline Bring-up)** | **1. GVINS `sports_field`** *(open-sky + clean 10 Hz raw code/Doppler + 200 Hz IMU)*<br>**2. UrbanNav-HK `Medium-Urban-1`** *(RINEX + Xsens 400 Hz + Velodyne 10 Hz + SPAN GT)* | ~8–12 GB | [HKUST GVINS-Dataset (GitHub / HuggingFace)](https://github.com/HKUST-Aerial-Robotics/GVINS-Dataset)<br>[IPNL-POLYU UrbanNavDataset](https://github.com/IPNL-POLYU/UrbanNavDataset) | Verify `gvins2mcap` & `rinex2mcap`: SPP least-squares open-sky error $< 3\text{ m}$; `gt2tum` heading matches $\operatorname{atan2}(v_N, v_E)$ within $2^\circ$. |
| **Wave 2 (Attack Calibration & Core Test)** | **3. FGI Jammertest 2025** *(Septentrio PolaRx5 RINEX + GT logs: jam, spoof, meaconing)*<br>**4. Jammertest 2024 UBX/RINEX** *(Zenodo `15911359` / `15911589`)*<br>**5. UrbanNav-HK `Harsh-Urban-1` (Mong Kok) & `Deep-Urban`** | ~15–25 GB | [Fairdata FGI Jammertest 2025](https://etsin.fairdata.fi/dataset/095782a8-4e31-456e-8719-7021b4c96362)<br>[Zenodo Jammertest 2024](https://zenodo.org/records/15911359)<br>[IPNL-POLYU UrbanNavDataset](https://github.com/IPNL-POLYU/UrbanNavDataset) | Extract empirical $\Delta C/N_0(t)$, loss-of-lock thresholds, and pull-off slopes into `config/interference/jt25_*.yaml`; lock Mong Kok untouched in `test` split. |
| **Wave 3 (LiDAR Stress Test & Optional ML Pretrain)** | **6. UrbanLoco-HK** *(1–2 canyon/tunnel sequences for LiDAR degeneracy + spoofing failure-mode test)*<br>**7. GSDC 2023–2024 Train Subset** *(optional; only if training `uncert_multi_nc.onnx`)* | ~20–35 GB | [weisongwen/UrbanLoco](https://github.com/weisongwen/UrbanLoco)<br>[Kaggle GSDC 2023](https://www.kaggle.com/competitions/smartphone-decimeter-2023/data) | Verify `KISS-ICP` minimum Hessian eigenvalue $\lambda_{\min}$ drops in featureless corridors; verify geofence manifest (`splits.yaml`). |

---

## Part 4 — Recommended Next Steps to Kick Off Project Planning

1. **Initialize Repo Skeleton & Lock `SPEC.md` + `AGENTS.md`:** Incorporate the 7 fixes above directly into `SPEC.md` (especially the `Pose3` right-tangent Jacobian formula, joint `(X_k, C_k)` Woodbury extraction, `ImuFactor` + `BetweenFactor<ConstantBias>`, radial $\text{HPL} = \sqrt{\text{PL}_E^2 + \text{PL}_N^2}$, and separated `M1` vs `M2` noise models) so no coding agent accidentally implements the buggy v1.0 equations.
2. **Wave-1 Data Collection & Inspection Script (`fgo-data inspect`):** Create `data/raw/` and `data/mcap/`, fetch **GVINS `sports_field`** + **UrbanNav-HK `Medium-Urban-1`**, and run an automated topic/timestamp/RINEX-header inspector before writing any C++ GTSAM code.
