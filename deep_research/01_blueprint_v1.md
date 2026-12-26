# `fgo_integrity` — Research & Engineering Blueprint (v1.0, 26 Dec 2026)

**Bottom line:** Build `fgo_integrity` as a discrete-time GTSAM 4.3 fixed-lag GNSS/IMU(/LiDAR) smoother. Its integrity layer computes solution-separation ARAIM protection levels by Woodbury downdating the current-state marginal. Treat the ML and conformal parts as *calibration aids that can only inflate a physically floored PL*, never as a certified integrity guarantee. That framing is technically correct and distinct from IRT's continuous-time `gnssFGO`.

**TL;DR**
- Both 2026 anchor papers exist and match the brief. arXiv:2610.32259 is Hu, Wang, Wen, Meng, Wang & Wang on Woodbury-based ARAIM PLs on a fixed-lag GNSS/IMU FGO posterior; it reports 100 % empirical bounding and a 65.2 % solve-time cut.\[1\] arXiv:2605.06100 is Qian, Yan, Xu & Hsu's CredibleDFGO, trained on NLL/Energy Score through a differentiable Gauss-Newton step.\[2\] Frame M2/M3 as an open GTSAM re-implementation and extension of these papers, not as inventions.
- Four premises in the brief need correcting. "Tuni2025" is an in-lab raw-I/Q spoofing dataset (Tampere University; 8 Galileo E1 + 9 GPS L1 scenarios), not an over-the-air field test.\[3\]\[4\] TEXBAT and Tuni2025 both need a software receiver before observable-level use.\[5\]\[6\] ACI gives only long-run average coverage and needs online ground truth.\[7\] Rank-1 downdating is exact only at a fixed linearization and cannot remove already-marginalized faults.
- Licences: GVINS, gnss_comm, IC-GVINS and evo are GPL-3.0, FAST-LIO2 is GPL-2.0, and GLIO has no stated licence but builds on GPL code.\[8\]\[9\]\[10\]\[11\] Keep all of these out of the repo. Ship Apache-2.0 code on GTSAM (BSD), KISS-ICP (MIT), ONNX Runtime, PyPose and Rerun.\[12\]\[13\]\[14\] Calibrate interference against the FGI Jammertest 2025 (RINEX/SBF) and Jammertest 2024 (UBX/RINEX) releases.

---

## 1. Executive Summary & Design Locks

**Minimum lovable demo:** replay UrbanNav-HK Harsh-Urban (Mong Kok) with a Jammertest-calibrated slow pull-off spoof injected at observable level. M0 drifts. M2 alarms with a Gaussian HPL. M3 alarms earlier with a tighter but still bounding HPL. In Rerun the HPL ellipse turns amber then red, and excluded satellites go grey.

**Four locks**
1. **L1 Discrete fixed-lag, keyframed at GNSS epochs (1–10 Hz), lag L = 10 s,** using `gtsam::IncrementalFixedLagSmoother` (GTSAM ≥ 4.3).\[15\] There is no continuous-time GP prior, which is the clean-room distinction from `gnssFGO`.\[16\]
2. **L2 Tightly coupled raw pseudorange + Doppler**, with a per-constellation clock bias and a common drift random walk. No RTK in v1.
3. **L3 Integrity = current-state solution separation via Woodbury downdate** (Hu et al. 2026), plus a windowed χ² gate and the ARAIM baseline PL equation (Blanch et al. 2015).\[1\]
4. **L4 Monotone-safe ML.** ONNX outputs are clamped so that σ̂ᵢ ≥ σ_min(elᵢ) and P̂_fault,i ≥ P_sat,min. The conformal scale s ≥ 1. Hence PL_M3 ≥ PL_floor.

**Ladder:** `M0` L2 TC-FGO → `M1` +Barron/Cauchy + epoch-local GNC → `M2` +χ²/SS-FDE + ARAIM HPL/VPL (static P_sat = 1e-5) → `M3` +ONNX σ̂ᵢ²/P̂_fault,i + conformal-scaled PL.

**Target metrics (engineering estimates):**
- M3 horizontal ATE ≤ 0.8× M0 on UrbanNav-HK test.
- Nominal HPL bounding ≥ 99.9 % with zero HMI events, at median HPL ≤ 0.85× M2.
- Detection delay ≤ 5 s for a 0.5 m/s pull-off.
- Clean P_FA ≤ 1e-3 per epoch.
- PL computation ≤ 5 ms per epoch on the laptop.

> **Assumptions & Design Locks**
> - Frames: local ENU anchored at the first valid SPP fix p₀ᵉ; GNSS factors evaluate in ECEF via pᵉ = p₀ᵉ + R_nᵉpⁿ. Body = `imu_link`; antenna lever arm lᵇ is fixed from dataset calibration.
> - Single-frequency L1/E1/B1 code + Doppler, broadcast ephemeris, Klobuchar + Saastamoinen. GPS + Galileo + BeiDou (GLONASS off by default because of FDMA ISBs).
> - Illustrative integrity budget, not a standard: PHMI_H = PHMI_V = 1e-5/epoch, P_FA = 1e-3, P_sat = 1e-5, P_const = 1e-4, P_THRES = 4e-6, AL_H = 3 m, AL_V = 5 m.
> - Apache-2.0 project licence. No code from GPL repos or from `gnssFGO`.
> - Effort hours, costs and metric targets are estimates.
> - Toolchain: `uv` for Python; GTSAM 4.3.0, ONNX Runtime 1.3x and Rerun 0.46 for C++.

---

## 2. Mathematical Foundations

**State per keyframe k (dim 15 + n_sys + 1):** xₖ = (Rₖ∈SO(3), pₖ, vₖ∈ℝ³, bₖ = [b_a; b_g]∈ℝ⁶, cₖ = [δt_{r,1..n_sys}; δṫ_r] in metres and m/s).

**(a) MAP, linearization, marginalization.** X* = argmin Σⱼ ρⱼ(‖hⱼ(X) − zⱼ‖²_{Σⱼ}).
Linearize at X̄ (X = X̄ ⊞ δ): Jδ ≈ r. Then Λ = JᵀΣ⁻¹J (n×n), η = JᵀΣ⁻¹r, and δ = Λ⁻¹η.
Marginalizing old block o leaves remaining block c with Λ̃_cc = Λ_cc − Λ_coΛ_oo⁻¹Λ_oc and η̃_c = η_c − Λ_coΛ_oo⁻¹η_o.
Current-state covariance: P_c = Λ̃_cc⁻¹. GTSAM's `marginalCovariance(key)` returns the Pose3 block in [rot, trans] tangent order. Position in ENU is P_p = R P_trans Rᵀ.

**(b) Preintegration (Forster et al. 2017).**
ΔR̃ᵢⱼ = ΠExp((ω̃ₖ − b_g)Δt), Δṽᵢⱼ = ΣΔR̃ᵢₖ(ãₖ − b_a)Δt, Δp̃ᵢⱼ = Σ[ΔṽᵢₖΔt + ½ΔR̃ᵢₖ(ãₖ − b_a)Δt²].
Residuals with δb = b − b̄:
- r_ΔR = Log((ΔR̃ᵢⱼExp(∂ΔR/∂b_g δb_g))ᵀRᵢᵀRⱼ)
- r_Δv = Rᵢᵀ(vⱼ − vᵢ − gΔt) − (Δṽ + ∂Δv/∂b_g δb_g + ∂Δv/∂b_a δb_a)
- r_Δp = Rᵢᵀ(pⱼ − pᵢ − vᵢΔt − ½gΔt²) − (Δp̃ + ∂Δp/∂b δb)

Noise propagation: Σₖ₊₁ = AΣₖAᵀ + BΣ_ηBᵀ (9×9). Bias random walk: bⱼ − bᵢ ~ N(0, Σ_rw Δt). GTSAM: `CombinedImuFactor`.

**(c) Tightly coupled GNSS.** Antenna position p_aᵉ = p₀ᵉ + R_nᵉ(p + Rlᵇ). Sagnac-corrected satellite position p̃ˢ = R_z(ω_eτᵢ)pˢ(t_tx), with τᵢ = ‖pˢ − p_a‖/c.
Pseudorange: ρ̃ᵢ = ‖p̃ˢᵢ − p_aᵉ‖ + δt_{r,s(i)} − cδtˢᵢ + Iᵢ + Tᵢ + εᵢ, with εᵢ ~ N(0, σᵢ²).
Doppler: −λᵢf_{D,i} = uᵢᵀ(vˢᵢ − v_aᵉ) + δṫ_r − cδṫˢᵢ + ε_d, with uᵢ = (p̃ˢᵢ − p_aᵉ)/‖·‖ and v_a = R_nᵉ(v + R(ω×lᵇ)).
Jacobians: ∂ρ/∂p = −uᵢᵀR_nᵉ, ∂ρ/∂δt = 1.
Clock: cₖ₊₁ = Fcₖ + w, F = [[I, Δt·1],[0, 1]], with per-system Q = [[q_bΔt + q_dΔt³/3, q_dΔt²/2],[q_dΔt²/2, q_dΔt]].
Corrections: Saastamoinen × 1/sin(el); Klobuchar scaled by (f_L1/f)².
Weighting: σᵢ² = σ₀²(a² + b²/sin²elᵢ) + σ_c²·10^{−(C/N0ᵢ−45)/10}.

**(d) Robustness.** IRLS weight w = ρ′(r)/r.
- Huber: ρ = r²/2 if |r| ≤ k, else k|r| − k²/2.
- Cauchy: ρ = (c²/2)ln(1 + r²/c²).
- Barron: ρ = (|α−2|/α)[((r/c)²/|α−2| + 1)^{α/2} − 1].

Switchable constraints: min Σ‖sᵢ(hᵢ − zᵢ)‖² + Σ(1 − sᵢ)²/ξ², with sᵢ ∈ [0, 1]. Xia et al. 2024 add a χ²-test factor.\[17\]
GNC anneals a surrogate ρ_μ while re-solving the *whole* problem. **Why it breaks in incremental fixed-lag smoothing:**
- (i) Marginalized factors freeze their current weight into Λ̃ irreversibly.
- (ii) iSAM2 relinearizes only variables whose δ exceeds a threshold, so weight changes need factor remove/re-add.
- (iii) Each μ-step would be a window re-solve.

**Lock:** run GNC on the current epoch's GNSS factors with the propagated prior fixed, then commit the converged weights.

**(e) Tests.**
- Global: q = r̂ᵀΣ⁻¹r̂ ~ χ²(m − n) under H₀.
- Local: wᵢ = r̂ᵢ/√(Σ_r)ᵢᵢ, with Σ_r = Σ − JΛ⁻¹Jᵀ.
- Innovation: νᵀS⁻¹ν, with S = HP⁻Hᵀ + R.
- Solution separation for mode k and axis q ∈ {E, N, U}: Δ_{k,q} = e_qᵀ(x̂^{(k)} − x̂^{(0)}), σ²_{ss,k,q} = e_qᵀ(P^{(k)} − P^{(0)})e_q, threshold T_{k,q} = Q⁻¹(P_{FA,q}/(2N_modes))·σ_{ss,k,q}, with Q = 1 − Φ.

**(f) Sliding-window ARAIM PL.** Current-epoch pseudoranges enter only the current-state block (Hu et al. 2026).\[1\] Excluding the rows H_k, R_k of mode k:
P^{(k)} = (Λ_c − H_kᵀR_k⁻¹H_k)⁻¹ = P^{(0)} + P^{(0)}H_kᵀ(R_k − H_kP^{(0)}H_kᵀ)⁻¹H_kP^{(0)}
x̂^{(k)} = x̂^{(0)} − P^{(k)}H_kᵀR_k⁻¹(z_k − H_kx̂^{(0)}) (exact for the linearized model).
Solve PL_q by bisection on:
2Q((PL_q − b_{0,q})/σ_{0,q}) + Σ_k P_{f,k}Q((PL_q − T_{k,q} − b_{k,q})/σ_{k,q}) = PHMI_q(1 − P_NM/(PHMI_H + PHMI_V)).
Fault priors: P_{f,i} = P̂_fault,i (M3) or P_sat (M2), and P_{f,ij} = P̂ᵢP̂ⱼ. Modes are added until P_NM ≤ P_THRES.
**IMU temporal correlation:** a ramp on satellite i over [t₀, t] has already biased b_a and v through earlier factors. The current-epoch SS vector then underestimates the separation. The correct hypothesis stacks all window rows of satellite i (block downdate on the window joint information). Faults older than t − L are irrecoverable (§8.3).

**(g) Scoring and conformal.** The network outputs σ̂ᵢ²(θ); W = diag(σ̂ᵢ⁻²); δ = (JᵀWJ)⁻¹JᵀWr (differentiable via `torch.linalg.solve`); Σ̂_EN = [(JᵀWJ)⁻¹]_EN; e = p̂ − p^GT.
- NLL: L = ½(eᵀΣ̂⁻¹e + ln det Σ̂ + 2ln2π).
- ES = (1/M)Σ‖y⁽ᵐ⁾ − p^GT‖ − (1/2M²)Σ_{m,m′}‖y⁽ᵐ⁾ − y⁽ᵐ′⁾‖, with y⁽ᵐ⁾ = p̂ + L_Σξ.
- Total loss: L_NLL + λ_ES·ES + λ_floor·Σrelu(σ_min − σ̂ᵢ)².

ACI (Gibbs & Candès 2021): α_{t+1} = α_t + γ(α − err_t). It guarantees |(1/T)Σerr_t − α| ≤ (max(α₁, 1−α₁) + γ)/(γT), i.e. **long-run average coverage only**, and it needs err_t (ground truth) online.\[7\]
**Correct use:**
- Offline split-conformal scale s = Quantile_{⌈(n+1)(1−α_c)⌉/n}{‖eᵢ‖/PLᵢ} at α_c ≈ 1e-2.
- Online ACI only in replay with GT, as a drift diagnostic.

A finite conformal quantile needs n ≥ 1/α − 1 exchangeable points, so certifying 1e-5 is **not claimed**.

**Five derivations for the 6-page report:** (a) Schur; (c) TC models; (e) SS thresholds; (f) Woodbury PL plus the persistent-fault limit; (g) NLL-through-GN with the honest conformal guarantee.

---

## 3. Verified Literature Review (2012–2026)

| Grp | Title | Authors | Year | Venue | Link/ID | Mechanism | Reuse/contrast |
|---|---|---|---|---|---|---|---|
| A | Factor Graphs for Robot Perception | Dellaert, Kaess | 2017 | FnT Robotics | DOI 10.1561/2300000043 [UNVERIFIED] | FG elimination | Notation |
| A | iSAM2 | Kaess et al. | 2012 | IJRR 31(2) | DOI 10.1177/0278364911430419 [UNVERIFIED] | Bayes tree | IFLS backend |
| A | On-Manifold Preintegration for Real-Time VIO | Forster, Carlone, Dellaert, Scaramuzza | 2017 | T-RO | arXiv:1512.02363 [UNVERIFIED] | Preintegration | §2b |
| B | GNSS/Multi-Sensor Fusion Using Continuous-Time FGO (gnssFGO) | H. Zhang, C.-C. Chen, H. Vallery, T. D. Barfoot | 2024 | T-RO 40 | arXiv:2309.11134 | GP continuous-time | **Contrast** |
| B | GVINS | Cao, Lu, Shen | 2022 | T-RO | arXiv:2103.07899 | TC ρ/Doppler+VIO | Data only |
| B | IC-GVINS | Niu, Tang, Zhang, Fan, Liu | 2023 | RA-L 8(1) | DOI 10.1109/LRA.2022.3224367 | INS-centric | Concept |
| B | GLIO | Liu, Wen, Hsu | 2024 | T-IV 9(1) | github XikunLiu-huskit/GLIO | TC GNSS/LiDAR/IMU | Baseline numbers |
| B | LIO-SAM | Shan et al. | 2020 | IROS | arXiv:2007.00258 [UNVERIFIED] | LIO smoothing | Contrast |
| B | KISS-ICP | Vizzo et al. | 2023 | RA-L 8(2) | arXiv:2209.15397 | P2P ICP | LiDAR factor |
| B | FAST-LIO2 | Xu et al. | 2022 | T-RO | arXiv:2107.06829 [UNVERIFIED] | iEKF | External option |
| B | Open-Source FGO Package for GNSS (gtsam_gnss) | T. Suzuki | 2025 | arXiv | arXiv:2502.08158 | GTSAM GNSS factors | Reference |
| C | Switchable Constraints | Sünderhauf, Protzel | 2012 | IROS | DOI 10.1109/IROS.2012.6385590 [UNVERIFIED] | Switches | M1 option |
| C | A General and Adaptive Robust Loss Function | Barron | 2019 | CVPR | arXiv:1701.03077 [UNVERIFIED] | Barron loss | M1 |
| C | Graduated Non-Convexity | Yang, Antonante, Tzoumas, Carlone | 2020 | RA-L 5(2) | arXiv:1909.08605 [UNVERIFIED] | GNC | Epoch GNC |
| D | Baseline ARAIM User Algorithm | Blanch et al. | 2015 | IEEE TAES 51(1) | DOI 10.1109/TAES.2014.130739 [UNVERIFIED] | MHSS PL | PL eq. |
| D | Solution Separation Versus Residual-Based RAIM | Joerger, Chan, Pervan | 2014 | NAVIGATION 61(4) | DOI 10.1002/navi.71 [UNVERIFIED] | SS optimality | Q5 |
| D | Integrity-Constrained FGO in Urban Canyons | Xia, Wen, Hsu | 2024 | NAVIGATION 71(3) | DOI 10.33012/navi.660 | Switch + χ² factor PL | M2 comparison |
| D | Incremental-Smoothing-Based ARAIM PLs for TC GNSS/IMU | Hu, X. Wang, Wen, Meng, J. Wang, S. Wang | 2026 | arXiv | arXiv:2610.32259 | Woodbury SS | **Core M2** |
| E | CredibleDFGO | Qian, Yan, Xu, Hsu | 2026 | arXiv | arXiv:2605.06100 | NLL/ES via diff-GN | **Core M3** |
| E | PyPose | C. Wang et al. | 2023 | CVPR | arXiv:2209.15428 [UNVERIFIED] | Diff. Lie opt. | Training |
| E | Theseus | Pineda et al. | 2022 | NeurIPS | arXiv:2207.09442 | Diff. NLLS | Alternative |
| E | Adaptive Conformal Inference Under Distribution Shift | Gibbs, Candès | 2021 | NeurIPS | arXiv:2106.00170 | Online α | §2g |
| E | JaGNet | (arXiv) | 2025 | arXiv | arXiv:2509.14000 | Jamming detection on Jammertest 2024 | Features |
| E | Trends & Challenges in GNSS Interference Mgmt | (arXiv) | 2025 | arXiv | arXiv:2510.27576 | Jammertest 2024 data, legal context | Context |
| E | Tuni2025 GNSS Spoofing Datasets (descriptor) | S. M. Ur Rahman et al. | 2025 | IEEE Data Descr. | DOI 10.1109/IEEEDATA.2025.3627116 | Raw I/Q spoofing | Optional |
| E | Texas Spoofing Test Battery | Humphreys, Bhatti, Shepard, Wesson | 2012 | ION GNSS | radionavlab.ae.utexas.edu/texbat | Raw I/Q spoofing | Optional |
| E | Learning Context-conditioned Gaussian Overbounds | (arXiv) | 2026 | arXiv | arXiv:2605.15789 | Learned overbounds | Related M3 |

**Corrections:**
- gnssFGO's first author is Haoming Zhang (with Barfoot), in T-RO 40.\[16\]
- I could not verify "Joerger & Pervan 2016"; the verified SS-vs-RAIM reference is Joerger, Chan & Pervan 2014.
- On "ION GNSS+ conformal PL works": the ION GNSS+ 2026 conformal abstract I found concerns semantic segmentation and explicitly does *not* claim navigation-integrity guarantees.\[18\] I found no peer-reviewed conformal-ARAIM PL paper, so M3's conformal layer is exploratory.

---

## 4. Trade-Off Matrix & Method Decisions

| Decision | A | B | C | **Winner** |
|---|---|---|---|---|
| Coupling | Loose SPP: simple, no per-sat FDE | **Tight ρ+Doppler**: per-sat FDE, works <4 sats | RTK: cm, ambiguity integrity is its own thesis | **B** |
| Backend | `ISAM2`: unbounded | **`IncrementalFixedLagSmoother`**: bounded, Bayes-tree marginals (reworked in 4.3) | `BatchFixedLagSmoother`: full LM each update, robust relinearization under spoofing, slow | **B online; C offline oracle** |
| LiDAR | **KISS-ICP SE(3) delta** (MIT) | FAST-LIO2 (GPL-2.0), degeneracy-aware, filter-correlated | — | **A** + ICP-Hessian degeneracy gate |
| Robustness | **Barron/Cauchy IRLS** | Switchable constraints (extra vars, marginalization issues) | Windowed GNC | **A + epoch-local C** |
| Integrity | χ² slope RAIM | **SS-ARAIM on FGO (Woodbury)** | Conformal-scaled ARAIM (empirical) | **B; C inflate-only** |
| ML | LightGBM→ONNX (tabular, monotone constraints) | **Temporal MLP + NLL via diff-GN →ONNX** | — | **B**; A as ablation |
| Injection | **Observable level, Jammertest-calibrated** | Raw I/Q via software receiver (replay of published IQ only) | — | **A** |

---

## 5. Open-Source Stack & License Audit

| Tool | Repo | License | Jazzy | 2025/26 status | Install | Clean-room rule |
|---|---|---|---|---|---|---|
| GTSAM | borglab/gtsam | BSD | source | **4.3.0**: IFLS in `gtsam/nonlinear`, C++17, Boost out of public API\[14\]\[19\] | cmake, tag 4.3.0 | Link |
| gtsam_gnss | taroz/gtsam_gnss | MIT | n/a | updated May 2026\[20\] | read | Attribute any reuse |
| RTKLIB demo5 | rtklibexplorer/RTKLIB | BSD-2 + clauses (indirect)\[21\] | n/a | active | `make` | CLI tools only |
| gnss_lib_py | Stanford-NavLab/gnss_lib_py | MIT (1.2.0)\[22\] | n/a | active | `uv pip install gnss-lib-py` | Use |
| gnss_comm | HKUST-Aerial-Robotics/gnss_comm | **GPL-3.0**\[11\] | ROS 1 | legacy | — | No link/copy; parse bag msgdefs |
| KISS-ICP | PRBonn/kiss-icp | MIT\[12\] | ROS 2 wrapper | active | pip/colcon | Use |
| FAST-LIO2 | hku-mars/FAST_LIO | **GPL-2.0** (package.xml says BSD, wrongly)\[23\] | ROS2 branch | active | separate container | Topic boundary only |
| gnssFGO | rwth-irt/gnssFGO | BSD-3-Clause | ROS 2 | rwth-irt copy EOL Aug 2024\[24\]\[25\] | — | Don't read code during dev; cite paper only |
| GLIO | XikunLiu-huskit/GLIO | **none stated**; GPL deps | ROS 1 | static | — | Numbers only |
| GVINS | HKUST-Aerial-Robotics/GVINS | **GPL-3.0**\[9\] | ROS 1 | static | — | Dataset only |
| PyPose / Theseus | pypose/pypose; facebookresearch/theseus | Apache-2.0 / MIT\[13\]\[26\] | n/a | active | uv | Use |
| ONNX Runtime | microsoft/onnxruntime | MIT (LICENSE file: "MIT License, Copyright (c) Microsoft Corporation") | n/a | v1.32.0 | prebuilt | Link |
| evo | MichaelGrupp/evo | **GPL-3.0+** | ROS 2 bags | active | `uv tool install evo` | CLI only\[27\]\[28\] |
| Foxglove | foxglove.dev | proprietary since 2.0 (last OSS 1.87.0, MPL-2.0)\[29\] | — | — | — | Use **Lichtblick** (MPL-2.0)\[30\]\[31\]\[32\] |
| Rerun | rerun-io/rerun | MIT or Apache-2.0, dual-licensed (per Rerun docs) | n/a | 0.46.1 | `uv pip install rerun-sdk` | Use |

**GPL rule:** linking or deriving from GPL code forces GPL on distribution. A separately distributed GPL node talking over topics is usually treated as aggregation, but that is a grey zone. Use separate containers and never vendor GPL code.

---

## 6. Datasets, Preprocessing & Real-Data Attack Calibration

| Dataset | Raw GNSS? | Format/topics | Licence | Role |
|---|---|---|---|---|
| UrbanNav-HK (Medium-Urban-1, Harsh-Urban-1 Mong Kok, Deep-Urban) | **RINEX 3.02 files** (u-blox, NovAtel), 1 Hz — not ROS msgs | ROS1 bag: LiDAR, Xsens MTi-10 400 Hz, `/zed2/camera/left/image_raw`; GT SPAN-CPT file; other topic names: check with `ros2 bag info` [UNVERIFIED] | MIT (repo-reported) | Primary eval\[33\]\[34\]\[35\] |
| UrbanNav-TK (Odaiba is Tokyo, not HK) | RINEX + base | `/velodyne_packets` | MIT | Optional\[36\] |
| GVINS Dataset | **ROS msgs** | `/ublox_driver/range_meas` (gnss_comm/GnssMeasMsg, 10 Hz), `/ublox_driver/ephem`, `/glo_ephem`, `/iono_params`, `/imu0` 200 Hz, `/cam0,/cam1/image_raw`, RTK `/ublox_driver/receiver_pvt`; 3 bags, now on Hugging Face | CC-BY-NC-SA-4.0\[37\] | Clock/Doppler validation\[37\] |
| UrbanLoco-HK | u-blox M8T pseudorange/Doppler; `/GNSS`; GT `/nmea_sentence` | ROS1 | CC BY-NC-SA 4.0 | LiDAR degeneracy\[38\]\[39\]\[40\] |
| GSDC 2023-24 | GnssLogger + RINEX + IMU | 156 train traces with GT; 20 public + 20 private test traces without GT (ION GNSS+ 2023 workshop slides) | CC BY-NC-SA 3.0 IGO + rules | ML pre-training only |
| Jammertest 2024 (Zenodo) | UBX + RINEX | DOI 10.5281/zenodo.15911589 (secondary)\[41\]\[42\] | per record | Calibration |
| FGI Jammertest 2025 (Fairdata) | Septentrio PolaRx5 SBF + RINEX, HAS, GT | 2 unintentional, 5 jam, 6 spoof, 2 meaconing, 5 combined | per record | **Primary calibration + replay**\[43\] |
| Tuni2025 | **raw I/Q only** (~30 GB/scenario at 50 MSps per the descriptor; one GPS file is 40 GB; Zenodo labels the samples 32-bit float, but a third party reports int16, so check before parsing) | 8 Galileo E1 + 9 GPS L1, in-lab; FGI-GSRx readable | CC BY (descriptor) | Optional via SDR |
| TEXBAT (USA, not European) | **raw I/Q only**, GPS L1 C/A; six spoofing scenarios plus two clean sets, each ≈ 420 s (Humphreys et al. 2012) | time/position push | research use | Optional via SDR |

```bash
uv run rosbags-convert --src UrbanNav-HK_Harsh.bag --dst bags/hk_harsh   # then ros2 bag convert -> mcap
uv run fgo-data rinex2mcap --obs ublox.obs --nav ublox.nav --out bags/hk_gnss.mcap --topic /gnss/obs
uv run fgo-data gvins2mcap --bag sports_field.bag --out bags/gvins_sf.mcap   # bag-embedded msgdef, no gnss_comm code
uv run fgo-data gt2tum --span gt.txt --frame enu --origin auto --out gt/hk_harsh.tum
uv run fgo-data split --geofence 500 --manifest splits.yaml
```
Verify the `rosbags-convert` storage flags with `--help`.

**Frames and time:**
- Frame chain: `ecef` → `enu` (static TF at p₀ᵉ) → `base_link` → {`imu_link`, `lidar_link`, `gnss_antenna`}. Lever arms live in `config/<dataset>/extrinsics.yaml`.
- Time is in GPST; ROS stamps are mapped via the dataset's documented offset; GPST−UTC = 18 s.

**Splits (zero geographic leakage):**
- ML train: GSDC train (US) + UrbanNav-HK Medium-Urban + GVINS sports_field.
- Calibration: Deep-Urban first half.
- Test: Mong Kok + UrbanLoco-HK + Deep-Urban second half, with a ≥ 500 m geofence buffer.
- GSDC test traces are never used.
- Mong Kok stays in test for comparability with CredibleDFGO.\[2\]

**Jammertest calibration:** for each FGI 2025 scenario, extract ΔC/N0ᵢ(t), loss-of-lock counts, code-minus-carrier divergence and pseudorange residual vs. GT. Fit:
- Jamming: ΔC/N0 = −10log₁₀(1 + 10^{(J/S − Q_proc)/10}), plus the loss-of-lock threshold C/N0_LOL.
- Spoofing: jump magnitudes, pull rates and ΔC/N0_spoof.

Store the fits in `config/interference/jt25_<scenario>.yaml`. Also replay the real RINEX through the front-end for static/dynamic tests.

---

## 7. System Architecture & Interface Specification

**(a) ROS 2 graph**
```mermaid
flowchart LR
  BAG[(.mcap)] -->|/imu/data| FUS[fgo_fusion_node: FixedLagFusionEngine]
  BAG -->|/gnss/obs GnssObsArray| INJ[interference_injector]
  INJ -->|/gnss/obs_attacked| GFE[gnss_frontend + OnnxUncertaintyPredictor]
  BAG -->|/lidar/points| KISS[kiss_icp]
  KISS -->|/lidar/odom| FUS
  GFE -->|/gnss/obs_weighted| FUS
  FUS --> INT[SolutionSeparationMonitor + ConformalCalibrator]
  INT -->|/integrity/status| VIZ[rerun_bridge]
  INT -->|/integrity/pl| VIZ
  FUS -->|/fgo/diagnostics| VIZ
  FUS -->|/fgo/odom| REC[(results .mcap)]
```
**(b) Window graph**
```mermaid
flowchart LR
  P0[[marginal prior]] --- X0
  X0((X k-2)) ---|IMU| X1((X k-1)) ---|IMU| X2((X k))
  V0((V)) --- X0; V1((V)) --- X1; V2((V)) --- X2
  B0((B)) ---|RW| B1((B)) ---|RW| B2((B))
  C0((C)) ---|RW| C1((C)) ---|RW| C2((C))
  X0 ---|LiDAR| X1 ---|LiDAR| X2
  X2 --- PR1[rho sat1 w1]; X2 --- PR2[rho sat2 w2]; V2 --- D1[Doppler sat1]
  C2 --- PR1; C2 --- PR2; C2 --- D1
  PR2 -.excluded in S_k.-> SS[(SS hypothesis k: Woodbury)]
```
**(c) Training → ONNX**
```mermaid
flowchart LR
  F[features.parquet] --> M[TemporalMLP] -->|sigma2, p| GN[diff GN step] --> L[NLL+ES+floor] -->|backprop| M
  M --> E[torch.onnx.export opset 17] --> V[ORT parity 1e-5] --> C[split-conformal s] --> A[(model.onnx + conformal.yaml + sha256)]
```
**(d) Slurm MC**
```mermaid
flowchart LR
  G[scenario_matrix.yaml] --> S[sbatch --array=0-499] --> R[fgo_bench_runner headless] --> P[(parquet)] --> AGG[aggregate.py: Clopper-Pearson, n_eff] --> FIG[figures]
```
**Messages**
```text
# GnssObs.msg
uint8 sys
uint8 prn
uint8 signal
float64 pseudorange_m
float64 doppler_hz
float32 cn0_dbhz
float32 elevation_rad
float32 azimuth_rad
float32 locktime_s
float32 sigma_pr_m
float32 sigma_dop_mps
float32 p_fault
bool excluded
# GnssObsArray.msg
std_msgs/Header header
float64 gps_tow_s
uint16 gps_week
GnssObs[] obs
# ProtectionLevelStamped.msg
std_msgs/Header header
float64 hpl_m
float64 vpl_m
float64 hpl_gauss_m
float64 conformal_scale
float64 al_h_m
float64 al_v_m
float64[9] cov_enu
# IntegrityStatus.msg
std_msgs/Header header
uint8 STATE_NOMINAL=0
uint8 STATE_ALERT=1
uint8 STATE_EXCLUDING=2
uint8 STATE_UNAVAILABLE=3
uint8 STATE_RECOVERY=4
uint8 state
float64 chi2_stat
float64 chi2_threshold
uint16 n_sats_used
uint16[] excluded_keys
float64[] ss_test_ratio
float64 p_nm
bool available
# FactorGraphDiagnostics.msg
std_msgs/Header header
uint32 n_factors
uint32 n_variables
float64 solve_ms
float64 pl_ms
float64 lidar_min_eig
uint32 relinearized_vars
```
```yaml
smoother: {type: incremental, lag_s: 10.0, relinearize_threshold: 0.05}
imu: {acc_noise: 0.02, gyr_noise: 0.002, acc_bias_rw: 2.0e-4, gyr_bias_rw: 2.0e-5}
clock: {q_bias: 0.1, q_drift: 0.01, n_sys: 3}
gnss: {sigma0: 1.0, a: 0.3, b: 0.3, sigma_c: 1.5, el_mask_deg: 10, cn0_mask: 20, doppler_sigma: 0.2}
robust: {kernel: barron, alpha: 0.0, c: 2.0, gnc_epoch: true}
integrity: {phmi_h: 1.0e-5, phmi_v: 1.0e-5, p_fa: 1.0e-3, p_sat: 1.0e-5, p_const: 1.0e-4, p_thres: 4.0e-6, al_h: 3.0, al_v: 5.0, b_nom: 0.75, persistent_window: true}
ml: {enabled: false, model: models/uncert.onnx, p_fault_min: 1.0e-5, p_fault_max: 1.0e-2}
conformal: {enabled: false, alpha_c: 0.01, scale_min: 1.0, aci_gamma: 0.005, aci_requires_gt: true}
```
```cpp
namespace fgo {
struct PLResult { double hpl, vpl, hpl_gauss, scale, p_nm; bool available; };
class FixedLagFusionEngine {
 public:
  explicit FixedLagFusionEngine(const Config&);
  void addImu(const ImuSample&);
  void addLidarDelta(double t0, double t1, const gtsam::Pose3& T, const gtsam::Matrix6& cov);
  UpdateResult addGnssEpoch(const Epoch&);
  [[nodiscard]] gtsam::Matrix currentInformation() const;   // Λ_c
  void removeGnssFactors(std::span<const SatKey>);
 private:
  gtsam::IncrementalFixedLagSmoother smoother_;             // gtsam/nonlinear in 4.3
};
class SolutionSeparationMonitor {
 public:
  PLResult evaluate(const Eigen::MatrixXd& H, const Eigen::MatrixXd& R, const Eigen::VectorXd& r0,
                    const Eigen::MatrixXd& P0, std::span<const double> p_fault, const Eigen::Matrix3d& R_enu);
  std::optional<SatKey> isolate() const;
};
class OnnxUncertaintyPredictor {
 public:
  OnnxUncertaintyPredictor(const std::filesystem::path& onnx, const FloorTable&);
  void predict(std::span<const Feature>, std::span<GnssObs> inout);   // clamps σ, P
};
class ConformalCalibrator {
 public:
  ConformalCalibrator(double scale_offline, double gamma, bool gt_available);
  double scale() const;                                      // >= 1
  void update(double err_norm, double pl);                   // only if gt_available
};
class InterferenceInjector {
 public:
  InterferenceInjector(const InjectorConfig&, uint64_t seed);
  void apply(Epoch&, const TruthState&);                     // observable level only
};
}
```

---

## 8. Step-by-Step Algorithmic Methodology

**8.1 Preprocessing.** For each observation:
1. t_tx = t_rx − ρ̃/c − δtˢ.
2. Broadcast-ephemeris position/velocity (Kepler + harmonics; BDS GEO case; GLONASS RK4) and relativistic clock term.
3. Sagnac rotation R_z(ω_eτ), ω_e = 7.2921151467e-5 rad/s.
4. el/az from the SPP estimate.
5. Saastamoinen + Klobuchar.
6. Masks: el < 10°, C/N0 < 20 dB-Hz, gross error > 300 m.
7. σᵢ per §2c; σ_floor(el) = 0.5·σᵢ(el, 50 dB-Hz).

**8.2 Sync.** Keyframes sit at GNSS epochs, and IMU samples are integrated with the boundary sample split. LiDAR pair deltas are mapped to keyframes with IMU correction: T = T_bl ΔT T_blᵀ, Σ_L = Σ₀(1 + κ/λ_min(H_ICP)). The factor is dropped if λ_min < λ_gate.

**8.3 Fault subsets.**
```text
P0 = inv(Λ_c)
for k in modes (sats, constellations, pairs until P_NM ≤ P_THRES):
   S = Rk − Hk P0 Hkᵀ; if cond(S) > 1e10: mode unmonitorable
   Pk = P0 + P0 Hkᵀ S⁻¹ Hk P0
   dx = −Pk Hkᵀ Rk⁻¹ r0[k]
   σss² = diag(R_enu (Pk − P0) R_enuᵀ); Δ = R_enu dx_pos
```
Limits:
- (i) Exact only at the x̂^{(0)} linearization. Verify selected exclusions offline with a `BatchFixedLagSmoother` re-solve.
- (ii) Persistent faults need all window rows of satellite i. Build the window Hessian with `GaussianFactorGraph::hessian()` over window keys (n_win ≈ 19×11; fine at 1 Hz).
- (iii) Marginalized measurements cannot be downdated. Set a per-satellite `contaminated_prior` flag; when it is set, inflate b₀ or declare PL unavailable.

**8.4 FDE state machine.**
- NOMINAL → ALERT when χ² > T or any SS ratio > 1.
- From ALERT, isolate the argmax ratio, remove its window factors (`removeFactorIndices`) and re-test. Pass → EXCLUDING; fail, or n_sats < 5, or P_NM unmet → UNAVAILABLE.
- Re-admission: after 10 consecutive epochs with |νᵢ|/√Sᵢᵢ < 3 against an **IMU-only prediction**.
- Global recovery: if > 50 % of satellites were excluded, reset the clock with a wide prior and re-initialize from a RAIM-clean SPP gated at ±5σ of the IMU prediction.
- While in ALERT, shrink the bias random walk to 0.1× so the spoof cannot be absorbed.

**8.5 ML.**
- Features: C/N0, ΔC/N0 (1 s/5 s), el, az, code-minus-carrier rate, Doppler-vs-IMU range-rate innovation, pseudorange innovation, lock time, n_sats, constellation, plus a 10-epoch history (TemporalMLP 64-64, ≈ 30 k params).
- Outputs: log σ̂², logit P̂ (BCE on labels |res_GT| > 3σ_floor or injected-fault flags).
- Training: AdamW, 50 epochs.
- Export: `torch.onnx.export(..., opset_version=17, dynamic_axes={'x':{0:'n_sat'}})`.
- C++: `Ort::Session`, then clamp σ̂ ∈ [σ_floor(el), 100 m] and P̂ ∈ [1e-5, 1e-2].

**8.6 ACI (replay with GT only).** `err=(‖e‖>PL); α+=γ(α−err); s=max(1, s_off·g(α))`. Without GT, s is frozen at s_off ≥ 1.

**8.7 Interference models (simulation only).**
- Jamming (broadband or swept with period T_s): ΔC/N0 per §6; outage below C/N0_LOL; otherwise σᵢ² ← σᵢ²·10^{−ΔC/N0/10}.
- Instant jump: ρ̃ᵢ += uᵢᵀΔp + Δb for i ∈ 𝒮.
- Velocity-matched pull-off: Δp = ½a(t−t₀)² capped at v_max, with Doppler shifted by uᵢᵀΔv and a ΔC/N0_spoof step.
- Meaconing: ρ̃ᵢ = ‖pˢ − p_m‖ + ‖p_m − p_a‖ + cτ_m + clock terms.
- Clock push: Δb = ḃ(t−t₀) on all satellites. Position push: uᵢᵀΔp(t).

Parameter ranges come from `jt25_*.yaml`.

---

## 9. Phased Build Plan (hours, estimates)

| Phase | Goal | Tasks | Verification | Deliverable | h |
|---|---|---|---|---|---|
| P1 | Workspace, data, toy GN | colcon + uv, `fgo-data`, 2D diff-GN notebook | `pytest fgo_ml/tests/test_toy_gn.py` (grad vs FD < 1e-6); topic assertions | `.mcap` HK×3, GVINS×1 | 30 |
| P2 | M0 | factors §2b–c, SPP init, clock RW | `ctest -R 'Jacobian\|Pseudorange\|Doppler'`; HK-medium ATE < 5 m | runner + M0 | 45 |
| P3 | Injector + KISS-ICP | jt25 fits, injector, LiDAR factor | `pytest test_injector.py` (zero-attack identity); `ctest -R Lidar` | YAMLs, LiDAR ablation | 35 |
| P4 | M1, M2 | Barron/GNC, χ², Woodbury, PL, FDE | `ctest -R Woodbury` (1e-9 vs inverse); `ctest -R PLMonotone` | M1/M2 metrics | 50 |
| P5 | M3 | features, training, ONNX, clamp, conformal | `pytest test_onnx_parity.py`; `ctest -R ClampInvariant` (1e5 random inputs) | model.onnx + sha | 45 |
| P6 | CLAIX MC | Apptainer, arrays, aggregation | `python fgo_bench/check_counts.py` (n_eff ≥ target) | tables + CIs | 25 |
| P7 | Release | figures, Rerun, report, Pages | `make figures` hash; CI green | v1.0, video | 35 |

Total ≈ 265 h.

---

## 10. Compute Allocation & CLAIX Slurm Playbook

| Resource | Use | Hours | Cost |
|---|---|---|---|
| Laptop 8 GB | dev, tests, Rerun | 150 | 0 |
| Workstation 48 GB | KISS-ICP preprocessing, training | 60 GPU-h | 0 |
| CLAIX CPU | arrays | ≈ 20 k core-h | quota |
| Colab | README notebooks | ≤ 20 | 0 |
| Brev USD 500 | **not needed**; reserve for a reviewer GPU demo | 0 | 0 |

```text
Bootstrap: docker
From: ubuntu:24.04
%post
  apt-get update && apt-get install -y build-essential cmake git libeigen3-dev libtbb-dev python3-pip
  git clone --depth 1 --branch 4.3.0 https://github.com/borglab/gtsam /opt/gtsam
  cmake -S /opt/gtsam -B /opt/gtsam/build -DGTSAM_BUILD_TESTS=OFF -DGTSAM_USE_SYSTEM_EIGEN=ON
  cmake --build /opt/gtsam/build -j && cmake --install /opt/gtsam/build
  # onnxruntime prebuilt + MCAP C++ reader (pinned, sha256-checked)
  git clone https://github.com/<you>/fgo_integrity /opt/fgo
  cmake -S /opt/fgo/fgo_integrity_core -B /opt/fgo/build -DFGO_HEADLESS=ON && cmake --build /opt/fgo/build -j
%runscript
  exec /opt/fgo/build/fgo_bench_runner "$@"
```
```bash
#!/usr/bin/env bash
#SBATCH --job-name=fgo_mc --array=0-499 --cpus-per-task=2 --mem=4G --time=02:00:00 --output=logs/%A_%a.out
set -euo pipefail
CFG=$(python3 fgo_bench/matrix.py --index ${SLURM_ARRAY_TASK_ID})
apptainer run --bind $WORK/bags:/bags,$WORK/results:/results fgo.sif \
  --bag /bags/$(jq -r .bag <<<"$CFG") --seed $(jq -r .seed <<<"$CFG") --method $(jq -r .method <<<"$CFG") \
  --out /results/run_${SLURM_ARRAY_TASK_ID}.parquet
```
The runner reads `.mcap` directly (`rosbag2_cpp::Reader` or the MCAP reader), with no DDS or executor. The "10× faster" figure has **no source**; treat it as a target and report the measured ratio in P6.

---

## 11. Experimental Protocol, Metrics & Statistical Rigor

- **ATE** = √((1/N)Σ‖t^est − t^gt‖²) (`evo_ape tum gt.tum est.tum`, with and without `-a`). **RPE** over 10 m (`evo_rpe -d 10 -u m`).
- **Bounding** B = (1/N_av)Σ1{‖e_H‖ ≤ HPL}. **MI:** e > PL with PL ≤ AL. **HMI:** e > AL with PL ≤ AL.
- **Stanford zones (x = e, y = PL):** nominal, MI, HMI, unavailable (PL ≥ AL, split by e ≶ PL).
- **Availability** A = (1/N)Σ1{PL_H ≤ AL_H ∧ PL_V ≤ AL_V}.
- **Detection delay** τ_d = t_alarm − t_onset; also report t_alarm − (first epoch with e > AL).
- **ROC/PR:** threshold multiplier κ ∈ [0.25, 4] on clean vs. attacked epochs → AUC.
- **Calibration:** mean NLL_EN; ECE = mean_β|β − (1/N)Σ1{eᵀΣ̂⁻¹e ≤ χ²₂(β)}| for β ∈ {0.5, …, 0.99}.

**Sample size:** with zero failures in n independent trials, the 95 % Clopper-Pearson bound is p_U = 1 − 0.05^{1/n} ≈ 3/n. Showing 1e-3, 1e-4, 1e-5 therefore needs n ≥ 3e3, 3e4, 3e5. With k failures, p_U = Beta⁻¹(0.95; k+1, n−k). Estimating p to ±50 % relative needs n ≈ 15.4/p.
**Correlation:** n_eff = n/(1 + 2Σρ_ℓ), which for AR(1) is n(1−ρ)/(1+ρ). With a 30 s correlation time at 1 Hz, n_eff ≈ n/60. Hu et al. note that strong temporal correlation limits real-data evidence to consistency checks.\[1\] So 1e-4 to 1e-5 claims are possible only in simulation, counting independent runs or decorrelated blocks.

**Matrix:** 3 test sequences × 9 attacks (none, 2× broadband jam, swept jam, jump, 2× pull-off, meaconing, clock push) × 4 methods × 500 seeds = 54 k runs (≈ 1e7 epochs). Decorrelated 60 s blocks give ≈ 2–3e5 effective samples per method, enough to resolve ~1e-5 in simulation only.

**Ablation table:** M0–M3 × {ATE, RPE, B, MI, HMI, Avail, τ_d, AUC, NLL, ECE, PL ms}.

**Failure modes (mandatory):**
- (1) UrbanLoco LiDAR degeneracy plus a coordinated 0.2 m/s pull-off on ≥ 50 % of satellites. Expect misses, because the spoof is self-consistent and gets absorbed into the bias.
- (2) A fault persisting beyond L.
- (3) ML out-of-distribution (phone vs. u-blox features).
- (4) <5 satellites.

Every HMI event gets plotted.

---

## 12. Publication-Grade Visuals & Deliverables

**Figures** (seaborn `paper` context, 3.5-in column width, colorblind palette, PDF):
1. Stanford 2×2 (M2/M3 × nominal/attacked): log-binned 2D histogram, x = |e_H|, y = HPL, 0–20 m, AL lines, zone counts.
2. |e_H|, HPL_M2 and HPL_M3 vs. t, attack window shaded, alarm ticks.
3. ROC (log FPR).
4. Detection delay vs. pull-off rate (box plot).
5. Coverage calibration curve.
6. σ̂ vs. elevation coloured by C/N0, with the floor curve.
7. ATE CDF.
8. PL ms vs. number of hypotheses (Woodbury vs. inverse).

**Rerun:** `rr.init("fgo_integrity")`, time set with `rr.set_time("gpst", timestamp=t)`. Entities:
- `world/lidar_map` (Points3D)
- `world/{gt,m0,m3}` (LineStrips3D)
- `world/m3/hpl` (Ellipsoids3D, half-sizes [HPL, HPL, VPL]; green → amber at > 0.7·AL → red on alarm)
- `sky/sats` (Points2D polar; excluded grey)
- `plots/*` (Scalars)

Save `.rrd` for the Pages web viewer.

**75-s storyboard:** 0–8 s problem; 8–20 s clean replay; 20–35 s pull-off, M0 drifts; 35–50 s M2 amber→red, satellites grey; 50–62 s M3 alarms earlier with a tighter bound; 62–70 s Stanford diagram; 70–75 s repo + "simulation-only, civil".

**IEEE 6-page outline:** Intro; Related; Models; Integrity; Learning & conformal (honest scope); Experiments; Failure modes; Conclusion.

**Deck (10 slides):** problem, locks, graph, SS-Woodbury, ML clamp, injector, results, Stanford, failure case, roadmap.

**README/Pages:** GIF, `docker compose up demo`, results, licence table, "what this is not".

---

## 13. Production Software Engineering Standards

```text
fgo_integrity/
├── AGENTS.md SPEC.md LICENSE NOTICE .clang-format .clang-tidy
├── fgo_integrity_core/  # C++20, no ROS: include/fgo/{factors,engine,integrity,ml,inject}, src, tests, bench
├── fgo_integrity_ros/   # rclcpp_lifecycle composable nodes
├── fgo_integrity_msgs/
├── fgo_ml/              # uv: features, train, export, conformal
├── fgo_bench/           # matrix, aggregate, figures
└── docker/ apptainer/ .github/workflows/ci.yml
```
- **Tests:** numerical Jacobians (`gtsam::numericalDerivative*`, 1e-6); Woodbury vs. `inverse()` (1e-9); PL monotonicity; clamp invariant; injector identity; ONNX parity.
- **CI:** `ros:jazzy` + cached GTSAM 4.3.0; jobs for format, clang-tidy (`modernize-*`, `bugprone-*`), `colcon test`, `pytest`, and a 30 s bag smoke test.
- **`SPEC.md`:** symbols, frames, messages, invariants I1–I8 (I3 PL_M3 ≥ PL_floor; I5 s ≥ 1; I7 no GPL in `ldd`/`pip-licenses`).
- **`AGENTS.md`:** commands, no-copy rule, one phase per PR, required verification per task.

---

## 14. Technical Risks, Subtle Failure Modes & Mitigations

**(a) Slow pull-off absorbed by IMU/LiDAR overconfidence.** Mitigations:
- Bias freeze on ALERT.
- ‖b_a‖ plausibility monitor against the datasheet 3σ.
- Doppler-vs-IMU innovation features.
- LiDAR-vs-GNSS displacement test over 5–10 s.
- IMU noise inflated 2× over Allan values.
- An IMU+LiDAR-only reference sub-filter for re-admission.

**(b) Fewer than 4–5 satellites.** Keep the clock RW prior; merge systems with < 2 satellites into the GPS clock via an ISB prior; declare PL unavailable when cond(S) is too large or N < n_sys + 4; never exclude below the minimum.

**(c) Timing and lever arm.** A 10 ms error at 15 m/s gives 0.15 m. Estimate t_d by cross-correlating Doppler speed with IMU speed. Keep lᵇ fixed and report sensitivity.

**(d) ML out-of-distribution.** Apply the clamps; if the Mahalanobis OOD score exceeds τ, fall back to M2 weights; keep s ≥ 1. The ML can never shrink the PL below the floor (invariant I3, tested).

**(e) Export control (not legal advice).** BAFA lists Annex I of Reg. (EU) 2021/821, amended by Delegated Reg. (EU) 2026/2288 of 14 Sep 2026, including Category 7 "Luftfahrtelektronik und Navigation".\[44\] Integration software (7D102, "usually contains Kalman filtering") is controlled when tied to listed 7A equipment.\[45\] Keep the project:
- open-published
- built on civil data
- simulated at observable level, with no RF generation or transmission and no spoofer-evasion optimization

Check the current lists and RWTH's export-control office before release. Over-the-air GNSS interference is legally restricted in Europe; Jammertest is an authorized exception.\[46\]\[47\]

---

## 15. Prioritized Reading Path (14)

1. Dellaert & Kaess 2017 — Ch. 1–3, iSAM sections.
2. Kaess 2012 — Bayes tree, fluid relinearization.
3. Forster 2017 — ΔR/Δv/Δp, bias Jacobians, noise propagation.
4. GTSAM 4.3.0 release notes + `IncrementalFixedLagSmoother.h`.
5. Suzuki 2025 — GNSS factor formulations.
6. Zhang, Chen, Vallery, Barfoot 2024 — what not to replicate.
7. Barron 2019, Sünderhauf 2012, Yang 2020 — loss forms, switch prior, GNC schedule.
8. Joerger, Chan, Pervan 2014 — SS vs. residual.
9. Blanch 2015 — PL equation, P_NM, K_fa.
10. Xia, Wen, Hsu 2024 — switch + χ² factor PL.
11. Hu et al. 2026 — Woodbury SS, correlation caveat.
12. Qian et al. 2026 — WGN, diff-GN, NLL/ES.
13. Gibbs & Candès 2021 — coverage bound, assumptions.
14. FGI Jammertest 2025 README + Tuni2025 descriptor — taxonomy and formats.

---

## 16. Interview Prep (12 Q + model answers)

1. **(DLR) Marginalize vs. drop?** Dropping loses information. The Schur complement keeps exact Gaussian information at the linearization point, at the cost of fixed linearization and fill-in.
2. **(IRT) Cheap iSAM2 marginals?** Recent variables sit in near-root cliques, so a marginal only needs back-substitution along that path. GTSAM 4.3 reworked the covariance cache.\[15\]
3. **(Stuttgart) Pseudorange vs. Doppler?** Pseudorange constrains position + clock bias. Doppler constrains velocity + drift, is far less multipath-sensitive, and is the key velocity-spoof check against the IMU.
4. **(DLR) Why is slow spoofing dangerous?** A sub-threshold ramp is explained by b_a and v. The corrupted bias then drags later epochs while χ² stays small. Countermeasures: bias freeze, Doppler-IMU consistency, LiDAR displacement checks.
5. **(Fraunhofer IIS) SS vs. χ² slope?** χ² tests total residual energy and its PL uses the worst-case slope, which is conservative. SS tests position-domain differences per hypothesis and is PL-optimal (Joerger et al. 2014), at the cost of N subset solutions.
6. **(IRT) Avoiding N re-solves?** Woodbury on the current-state marginal. It is exact for current-epoch faults at fixed linearization. Persistent faults need window block downdates, and marginalized faults cannot be removed.
7. **(ANavS) Dynamic P_sat risks?** Each mode's term scales linearly with P_fault, so a 10× underestimate silently lowers the PL. Floor P̂ at the static P_sat and validate on held-out geography.
8. **(Bosch) Can conformal certify 1e-7/h?** No. Split conformal gives marginal coverage under exchangeability, and ACI gives long-run average coverage with online labels. Neither gives per-epoch risk at 1e-5 or below.
9. **(DLR) Samples for 1e-5?** About 3e5 independent failure-free trials at 95 %. Correlated epochs divide n by the integrated autocorrelation time, so count runs or blocks.
10. **(Stuttgart) Multi-constellation clocks?** One bias per system (or bias + ISB) and a common drift. GLONASS FDMA adds channel-dependent ISBs. Process noise comes from oscillator Allan parameters.
11. **(IRT) Why not GNC inside iSAM2?** GNC changes weights globally at every μ, but marginalized factors keep frozen weights and iSAM2 relinearizes only partially. So run GNC epoch-locally.
12. **(Bosch) ML in a safety loop?** Make it monotone-safe (inflate only), add physics floors and an OOD fallback, keep an integrity argument that does not depend on ML accuracy, pin ONNX with a parity test, and document the ODD.

---

## 17. Master Verified Source Registry

1. [VERIFIED] Hu, X. Wang, Wen, Meng, J. Wang, S. Wang — arXiv:2610.32259 (v2, 28 Oct 2026).
2. [VERIFIED] Qian, Yan, Xu, Hsu — CredibleDFGO, arXiv:2605.06100.
3. [VERIFIED] Gibbs, Candès — ACI, arXiv:2106.00170.
4. [VERIFIED] Zhang, Chen, Vallery, Barfoot — gnssFGO paper, arXiv:2309.11134, T-RO 40.
5. [VERIFIED] Xia, Wen, Hsu — DOI 10.33012/navi.660.
6. [VERIFIED] Liu, Wen, Hsu — GLIO, T-IV 2024; repo has no licence statement.
7. [VERIFIED] Suzuki — arXiv:2502.08158; taroz/gtsam_gnss (MIT).
8. [VERIFIED] Niu et al. — IC-GVINS, DOI 10.1109/LRA.2022.3224367; arXiv:2204.04962; GPL-3.0.
9. [VERIFIED, partial] Cao, Lu, Shen — GVINS, arXiv:2103.07899; repo GPL-3.0.
10. [VERIFIED, partial] Vizzo et al. — KISS-ICP, arXiv:2209.15397; MIT.
11. [VERIFIED, authors] Pineda et al. — Theseus (arXiv ID unverified); MIT.
12. [UNVERIFIED] Dellaert & Kaess 2017; Kaess 2012; Forster 2017; Sünderhauf & Protzel 2012; Barron 2019; Yang 2020; Blanch 2015; Joerger, Chan, Pervan 2014 (brief's "2016" unverified); Shan 2020; Xu 2022 (FAST_LIO repo GPL-2.0 verified); C. Wang 2023 PyPose (repo Apache-2.0 verified). IDs as in §3.
13. [VERIFIED] Ur Rahman et al. — Tuni2025, DOI 10.1109/IEEEDATA.2025.3627116; Zenodo 10.5281/zenodo.15470142, 10.5281/zenodo.15572975.
14. [VERIFIED] Humphreys et al. — TEXBAT, ION GNSS 2012.
15. [VERIFIED, secondary] Sayyaf, Ortiz, Renaudin — Jammertest 2024, DOI 10.5281/zenodo.15911589.
16. [VERIFIED] FGI Jammertest 2025 dataset (Mannfors, Liaquat, Bhuiyan), Fairdata, 29 Sep 2026.\[43\]
17. [VERIFIED] Fraunhofer IIS Jammertest 2025 IQ dataset, zenodo.org/records/21332689; arXiv:2608.15819.\[48\]\[49\]
18. [VERIFIED] arXiv:2510.27576; arXiv:2509.14000; arXiv:2605.15789; ION GNSS+ 2026 abstract 17139.
19. [VERIFIED] UrbanNav repo + NAVIGATION 70(4) navi.602; GVINS-Dataset (CC-BY-NC-SA-4.0); UrbanLoco (CC BY-NC-SA 4.0); GSDC 2023-24 (CC BY-NC-SA 3.0 IGO).\[35\]\[37\]\[39\]\[50\]
20. [VERIFIED] GTSAM 4.3.0 release; gnssFGO repo (BSD-3-Clause); gnss_comm GPL-3.0; evo GPL-3.0+; gnss_lib_py MIT; Foxglove 1.87/Lichtblick MPL-2.0.
21. [VERIFIED] ONNX Runtime 1.32.0 (MIT, per LICENSE file); Rerun 0.46.1 (MIT or Apache-2.0, dual-licensed per Rerun docs); RTKLIB demo5 BSD-2 (indirect).
22. [VERIFIED] BAFA Güterlisten; Reg. (EU) 2021/821 (EUR-Lex).\[44\]\[45\]

END OF REPORT

## Sources

1. [Incremental-Smoothing-Based ARAIM Protection Levels for Tightly Coupled GNSS/IMU Integration in Urban Canyons](https://arxiv.org/abs/2610.32259)
2. [CredibleDFGO: Differentiable Factor Graph Optimization with Credibility Supervision](https://arxiv.org/abs/2605.06100)
3. [1 VOLUME 00, 2024 1](https://trepo.tuni.fi/bitstream/handle/10024/233230/Descriptor_Tuni2025_GNSS_-_Galileo_and_GPS_Spoofing_Datasets_TG-GGSD_.pdf;jsessionid=0132878906D7F38DC4CF4E1EA5603E03?sequence=1)
4. [(PDF) Descriptor: Tuni2025 GNSS - Galileo and GPS Spoofing Datasets (TG-GGSD)](https://www.researchgate.net/publication/397083954_Descriptor_Tuni2025_GNSS_-_Galileo_and_GPS_Spoofing_Datasets_TG-GGSD)
5. [Descriptor: Tuni2025 GNSS—Galileo and GPS Spoofing Datasets (TG-GGSD)](https://ieeexplore.ieee.org/document/11222626/)
6. [The Texas Spoofing Test Battery: Toward a Standard for Evaluating GPS Signal](https://rnl-data.ae.utexas.edu/datastore/texbat/tbION_for_distribution.pdf)
7. [Adaptive Conformal Inference Under Distribution Shift](https://arxiv.org/abs/2106.00170)
8. [GitHub - i2Nav-WHU/IC-GVINS: A Robust, Real-time, INS-Centric GNSS-Visual-Inertial Navigation System](https://github.com/i2Nav-WHU/IC-GVINS)
9. [GVINS/README.md at main · HKUST-Aerial-Robotics/GVINS · GitHub](https://github.com/HKUST-Aerial-Robotics/GVINS/blob/main/README.md)
10. [GitHub - hku-mars/FAST\_LIO: A computationally efficient and robust LiDAR-inertial odometry (LIO) package · GitHub](https://github.com/hku-mars/fast_lio)
11. [GitHub - HKUST-Aerial-Robotics/gnss\_comm: Basic definitions and utility functions for GNSS raw measurement processing](https://github.com/HKUST-Aerial-Robotics/gnss_comm)
12. [kiss-icp/LICENSE at main · PRBonn/kiss-icp · GitHub](https://github.com/PRBonn/kiss-icp/blob/main/LICENSE)
13. [GitHub - pypose/pypose: A library for differentiable robotics on manifolds. · GitHub](https://github.com/pypose/pypose)
14. [gtsam/LICENSE at develop · borglab/gtsam · GitHub](https://github.com/borglab/gtsam/blob/develop/LICENSE)
15. [Release GTSAM 4.3.0 · borglab/gtsam · GitHub](https://github.com/borglab/gtsam/releases/tag/4.3.0)
16. [GNSS/Multi-Sensor Fusion Using Continuous-Time Factor Graph Optimization for Robust Localization](https://arxiv.org/abs/2309.11134)
17. [Integrity-Constrained Factor Graph Optimization for GNSS Positioning in Urban Canyons](https://navi.ion.org/content/71/3/navi.660/tab-supplemental)
18. [ION GNSS+ Abstract](https://www.ion.org/gnss/abstracts.cfm?paperID=17139)
19. [Port to GTSAM 4.3.0 by nubertj · Pull Request #46 · leggedrobotics/holistic\_fusion · GitHub](https://github.com/leggedrobotics/holistic_fusion/pull/46)
20. [taroz (Taro Suzuki) / Repositories · GitHub](https://github.com/taroz?tab=repositories)
21. [Optimizing the Use of RTKLIB for Smartphone-Based GNSS Measurements - PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9144685/)
22. [gnss\_lib\_py/pyproject.toml at main · Stanford-NavLab/gnss\_lib\_py · GitHub](https://github.com/Stanford-NavLab/gnss_lib_py/blob/main/pyproject.toml)
23. [LIO SLAM: FAST-LIO2 — Robotics AI Suite Documentation](https://developer.robotics.intel.com/2026.3/development-stack/software_references/humanoid/sample_pipelines/fast_lio2_demo/index.html)
24. [GitHub - rwth-irt/gnssFGO: This is the official repo of the project gnssFGO. · GitHub](https://github.com/rwth-irt/gnssFGO)
25. [GitHub - Zakyera/gnssFGO: This is the official repo of the project gnssFGO. · GitHub](https://github.com/Zakyera/gnssFGO)
26. [theseus/README.md at main · facebookresearch/theseus · GitHub](https://github.com/facebookresearch/theseus/blob/main/README.md)
27. [GitHub - MichaelGrupp/evo: Python package for the evaluation of odometry and SLAM · GitHub](https://github.com/MichaelGrupp/evo)
28. [evo/evo/main\_evo.py at master · MichaelGrupp/evo · GitHub](https://github.com/MichaelGrupp/evo/blob/master/evo/main_evo.py)
29. [GitHub - bgromov/foxglove-studio: Fork of the last open-source version of Foxglove Studio (v1.87.0)](https://github.com/bgromov/foxglove-studio)
30. [GitHub - ros2middleware/foxglove-studio: Robotics visualization and debugging · GitHub](https://github.com/ros2middleware/foxglove-studio)
31. [Foxglove 2.0 - integrated UI, new pricing, and open source changes - ROS General - Open Robotics Discourse](https://discourse.openrobotics.org/t/foxglove-2-0-integrated-ui-new-pricing-and-open-source-changes/36583)
32. [Lichtblick](https://robotics.growbotics.ai/projects/software/lichtblick)
33. [GitHub - Erensu/UrbanNavDataset-1: UrbanNav:An Open-sourced Multisensory Dataset for Benchmarking Positioning Algorithms Designed for Urban Areas · GitHub](https://github.com/Erensu/UrbanNavDataset-1)
34. [UrbanNav An Open-Sourced Multisensory Dataset for Benchmarking Positioning](https://www.polyu.edu.hk/aae/ipn-lab/us/publications/Conference/UrbanNav_An%20Open-Sourced%20Multisensory%20Dataset%20for%20Benchmarking%20Positioning%20Algorithms%20Designed%20for%20Urban%20Areas%20slide.pdf)
35. [Hong Kong UrbanNav: An Open-Source Multisensory Dataset for Benchmarking Urban Navigation Algorithms](https://navi.ion.org/content/70/4/navi.602)
36. [GitHub - weisongwen/UrbanNavDataset: UrbanNav: an Open-Sourcing Localization Data Collected in Asian Urban Canyons, Including Tokyo and Hong Kong · GitHub](https://github.com/weisongwen/UrbanNavDataset)
37. [GitHub - HKUST-Aerial-Robotics/GVINS-Dataset: A dataset containing synchronized visual, inertial and GNSS raw measurements. · GitHub](https://github.com/HKUST-Aerial-Robotics/GVINS-Dataset)
38. [Data Format](https://advdataset2019.wixsite.com/urbanloco/data-format)
39. [UrbanLoco](https://www.polyu.edu.hk/aae/ipn-lab/us/en/projects/urbanloco/)
40. [Home](https://advdataset2019.wixsite.com/urbanloco)
41. [GNSS Dataset Under Jamming, Spoofing, and Meaconing Conditions](https://zenodo.org/records/15911359)
42. [EMSR-001: evidence-qualified electromagnetic-spectrum and PNT resilience programme · Issue #10775 · Luminous-Dynamics/symthaea · GitHub](https://github.com/Luminous-Dynamics/symthaea/issues/10775)
43. [Dataset - etsin.fairdata.fi](https://etsin.fairdata.fi/dataset/095782a8-4e31-456e-8719-7021b4c96362)
44. [BAFA - Güterlisten](https://www.bafa.de/DE/Aussenwirtschaft/Ausfuhrkontrolle/Gueterlisten/gueterlisten_node.html)
45. [Konsolidierter TEXT: 32021R0821 — DE — 15.11.2025](https://eur-lex.europa.eu/legal-content/DE/TXT/HTML/?uri=CELEX%3A02021R0821-20251115)
46. [Trends and Challenges in Next-Generation GNSS Interference Management](https://arxiv.org/pdf/2510.27576)
47. [(PDF) GNSS interference detection and classification with real-field Jammertest 2024 data and neural networks](https://www.researchgate.net/publication/400638332_GNSS_interference_detection_and_classification_with_real-field_Jammertest_2024_data_and_neural_networks)
48. [Jammertest 2025 GNSS Interference Dataset](https://zenodo.org/records/21332689)
49. [Analyzing and Characterizing Multi-Source Interference Effects at Jammertest Norway 2025](https://arxiv.org/pdf/2608.15819)
50. [Google Smartphone Decimeter Challenge 2023-2024](https://www.kaggle.com/competitions/smartphone-decimeter-2023/data)
