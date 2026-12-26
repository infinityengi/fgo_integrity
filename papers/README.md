# Reference Papers (`papers/README.md`)

> Store downloaded PDFs in `papers/pdfs/` (gitignored — **never commit copyrighted PDFs**). BibTeX entries for the technical report live in [`references.bib`](references.bib). All previously `[UNVERIFIED]` DOIs/arXiv IDs from Blueprint v1.0 were resolved in [`deep_research/02_blueprint_review_errata_and_data_plan.md`](../deep_research/02_blueprint_review_errata_and_data_plan.md).

## A. Factor Graphs, Smoothing & IMU Preintegration

| Paper | Authors (Year) | Venue | Link / ID | Used In |
| :--- | :--- | :--- | :--- | :--- |
| *Factor Graphs for Robot Perception* | F. Dellaert, M. Kaess (2017) | *FnT Robotics* 6(1–2) | [DOI: 10.1561/2300000043](https://doi.org/10.1561/2300000043) | Notation, Schur complement (`M00`, `M02`) |
| *iSAM2: Incremental Smoothing and Mapping Using the Bayes Tree* | M. Kaess et al. (2012) | *IJRR* 31(2) | [DOI: 10.1177/0278364911430419](https://doi.org/10.1177/0278364911430419) | `IncrementalFixedLagSmoother` (`M02`) |
| *On-Manifold Preintegration for Real-Time Visual-Inertial Odometry* | C. Forster et al. (2017) | *IEEE T-RO* 33(1) | [`arXiv:1512.02363`](https://arxiv.org/abs/1512.02363) | `ImuFactor` preintegration (`M02`) |

## B. GNSS / INS / LiDAR Factor-Graph Systems

| Paper | Authors (Year) | Venue | Link / ID | Used In |
| :--- | :--- | :--- | :--- | :--- |
| *GNSS/Multi-Sensor Fusion Using Continuous-Time FGO (`gnssFGO`)* | H. Zhang, C.-C. Chen, H. Vallery, T. D. Barfoot (2024) | *IEEE T-RO* 40 | [`arXiv:2309.11134`](https://arxiv.org/abs/2309.11134) | Architectural contrast (clean-room discrete vs GP) |
| *GVINS: Tightly Coupled GNSS-Visual-Inertial Fusion* | S. Cao, X. Lu, S. Shen (2022) | *IEEE T-RO* | [`arXiv:2103.07899`](https://arxiv.org/abs/2103.07899) | Dataset & TC Doppler concept (`M01`) |
| *IC-GVINS: INS-Centric GNSS-Visual-Inertial Navigation* | X. Niu et al. (2023) | *IEEE RA-L* 8(1) | [`arXiv:2204.04962`](https://arxiv.org/abs/2204.04962) | Concept contrast (repo is GPL-3.0) |
| *GLIO: Tightly-Coupled GNSS-LiDAR-Inertial Odometry* | X. Liu, W. Wen, L.-T. Hsu (2024) | *IEEE T-IV* 9(1) | [GitHub](https://github.com/XikunLiu-huskit/GLIO) | Published baseline comparison only |
| *LIO-SAM* | T. Shan et al. (2020) | *IEEE/RSJ IROS* | [`arXiv:2007.00258`](https://arxiv.org/abs/2007.00258) | LIO smoothing background |
| *KISS-ICP* | I. Vizzo et al. (2023) | *IEEE RA-L* 8(2) | [`arXiv:2209.15397`](https://arxiv.org/abs/2209.15397) | Optional LiDAR factor (MIT, `M03`) |
| *FAST-LIO2* | W. Xu et al. (2022) | *IEEE T-RO* 38(4) | [`arXiv:2107.06829`](https://arxiv.org/abs/2107.06829) | Contrast (repo is GPL-2.0) |
| *Open-Source FGO Package for GNSS (`gtsam_gnss`)* | T. Suzuki (2025) | arXiv | [`arXiv:2502.08158`](https://arxiv.org/abs/2502.08158) | Modular factor reference (MIT, `M02`) |

## C. Robust Estimation Backends

| Paper | Authors (Year) | Venue | Link / ID | Used In |
| :--- | :--- | :--- | :--- | :--- |
| *Switchable Constraints for Robust Pose Graph SLAM* | N. Sünderhauf, P. Protzel (2012) | *IEEE/RSJ IROS* | [DOI: 10.1109/IROS.2012.6385590](https://doi.org/10.1109/IROS.2012.6385590) | Switch-variable literature (`M04`) |
| *A General and Adaptive Robust Loss Function* | J. T. Barron (2019) | *CVPR* | [`arXiv:1701.03077`](https://arxiv.org/abs/1701.03077) | `M1_robust` kernel (`M04`) |
| *Graduated Non-Convexity for Robust Spatial Perception* | H. Yang et al. (2020) | *IEEE RA-L* 5(2) | [`arXiv:1909.08605`](https://arxiv.org/abs/1909.08605) | Epoch-local GNC (`M04`) |

## D. Integrity Monitoring & Factor-Graph ARAIM

| Paper | Authors (Year) | Venue | Link / ID | Used In |
| :--- | :--- | :--- | :--- | :--- |
| *Baseline Advanced RAIM User Algorithm* | J. Blanch et al. (2015) | *IEEE TAES* 51(1) | [DOI: 10.1109/TAES.2014.130739](https://doi.org/10.1109/TAES.2014.130739) | Multi-hypothesis SS PL eq. (`M00`, `M04`) |
| *Solution Separation Versus Residual-Based RAIM* | M. Joerger, F.-C. Chan, B. Pervan (2014) | *NAVIGATION* 61(4) | [DOI: 10.1002/navi.71](https://doi.org/10.1002/navi.71) | SS optimality derivation |
| *FDE Using Solution Separation and Chi-Squared ARAIM* | M. Joerger, B. Pervan (2016) | *IEEE TAES* 52(2) | [DOI: 10.1109/TAES.2016.140892](https://doi.org/10.1109/TAES.2016.140892) | Complete FDE integrity/continuity risk |
| *Integrity-Constrained FGO in Urban Canyons* | X. Xia, W. Wen, L.-T. Hsu (2024) | *NAVIGATION* 71(3) | [DOI: 10.33012/navi.660](https://navi.ion.org/content/71/3/navi.660) | IC-FGO switch + χ² PL comparison |
| **Incremental-Smoothing-Based ARAIM PLs for TC GNSS/IMU** | **J.-H. Hu, X.-R. Wang, W.-S. Wen, Q. Meng, J.-L. Wang, S.-Z. Wang (2026)** | **arXiv** | **[`arXiv:2610.32259`](https://arxiv.org/abs/2610.32259)** | **Core `M2_araim` Woodbury SS anchor** |

## E. 2024–2026 AI/ML Covariance Calibration, Conformal & Interference

| Paper | Authors (Year) | Venue | Link / ID | Used In |
| :--- | :--- | :--- | :--- | :--- |
| **CredibleDFGO: Diff. FGO with Credibility Supervision** | **L. Qian, P.-G. Yan, P. Xu, L.-T. Hsu (2026)** | **arXiv** | **[`arXiv:2605.06100`](https://arxiv.org/abs/2605.06100)** | **Core `M3_hybrid` NLL/ES supervision** |
| *PyPose: Robot Learning with Physics-based Optimization* | C. Wang et al. (2023) | *CVPR* | [`arXiv:2209.15428`](https://arxiv.org/abs/2209.15428) | Differentiable Lie training option (`M05`) |
| *Theseus: Differentiable Nonlinear Optimization* | L. Pineda et al. (2022) | *NeurIPS* | [`arXiv:2207.09442`](https://arxiv.org/abs/2207.09442) | Alternative diff-NLLS backend |
| *Adaptive Conformal Inference Under Distribution Shift* | I. Gibbs, E. Candès (2021) | *NeurIPS* | [`arXiv:2106.00170`](https://arxiv.org/abs/2106.00170) | Honest conformal framing (`M05`) |
| *JaGNet: Jamming Detection on Jammertest 2024* | arXiv (2025) | arXiv | [`arXiv:2509.14000`](https://arxiv.org/abs/2509.14000) | Feature inspiration (`M05`) |
| *Trends & Challenges in GNSS Interference Management* | arXiv (2025) | arXiv | [`arXiv:2510.27576`](https://arxiv.org/abs/2510.27576) | European interference & legal context |
| *Analyzing Multi-Source Interference at Jammertest 2025* | arXiv (2026) | arXiv | [`arXiv:2608.15819`](https://arxiv.org/abs/2608.15819) | Jammertest 2025 attack taxonomy (`M03`) |
| *Learning Context-conditioned Gaussian Overbounds* | arXiv (2026) | arXiv | [`arXiv:2605.15789`](https://arxiv.org/abs/2605.15789) | Related `M3` overbounding |
| *Tuni2025 GNSS Spoofing Datasets (TG-GGSD)* | S. M. Ur Rahman et al. (2025) | *IEEE Data Descr.* | [DOI: 10.1109/IEEEDATA.2025.3627116](https://doi.org/10.1109/IEEEDATA.2025.3627116) | Optional raw-I/Q reference |
| *The Texas Spoofing Test Battery (TEXBAT)* | T. Humphreys et al. (2012) | *ION GNSS* | [PDF](https://rnl-data.ae.utexas.edu/datastore/texbat/tbION_for_distribution.pdf) | Canonical spoofing taxonomy |
