# Datasets Registry (`data/README.md`)

> **No datasets are downloaded or committed inside this repository.** Place raw downloads under `data/raw/<dataset_id>/` and converted `.mcap` bags under `data/mcap/` (both gitignored). Machine-readable metadata lives in [`DATASETS.yaml`](DATASETS.yaml).

## Download Order (3 Waves — ~45–70 GB Total)

### Wave 1 — MVP Pipeline Bring-Up (~8–12 GB)

| Dataset | Link | Sensors & Format | Ground Truth | License | Target Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GVINS Dataset (`sports_field`)** | [HKUST-Aerial-Robotics/GVINS-Dataset](https://github.com/HKUST-Aerial-Robotics/GVINS-Dataset) | u-blox ZED-F9P raw code/Doppler (`/ublox_driver/range_meas`, 10 Hz), ADIS16448 IMU (200 Hz), stereo cameras (ROS1 bag / HuggingFace) | RTK `/ublox_driver/receiver_pvt` (`carr_soln == 2` only!) | CC-BY-NC-SA-4.0 | Open-sky clock/Doppler validation & M01 bring-up |
| **UrbanNav-HK (`Medium-Urban-1`)** | [IPNL-POLYU/UrbanNavDataset](https://github.com/IPNL-POLYU/UrbanNavDataset) | RINEX 3.02 (u-blox / NovAtel, 1 Hz), Xsens MTi-10 IMU (400 Hz), Velodyne 3D LiDAR (10 Hz) | NovAtel SPAN-CPT (cm-level) | MIT | Primary urban dev & `uncert_ublox_mit.onnx` training |

### Wave 2 — Attack Calibration & Core Held-Out Evaluation (~15–25 GB)

| Dataset | Link | Sensors & Format | Ground Truth | License | Target Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FGI Jammertest 2025** | [Fairdata / Etsin Record](https://etsin.fairdata.fi/dataset/095782a8-4e31-456e-8719-7021b4c96362) | Septentrio PolaRx5 SBF + RINEX, HAS, attack logs (jam, spoof, meaconing, combined) | Event logs & reference station | Per-record open research | Primary empirical attack calibration (`jt25_*.yaml`) + real RINEX replay |
| **Jammertest 2024 (UBX/RINEX)** | [Zenodo 15911359](https://zenodo.org/records/15911359) · [NPRA/jammertest-plan](https://github.com/NPRA/jammertest-plan) | u-blox `.ubx` + RINEX under CW/chirp jamming, spoofing, meaconing | Test-plan transmitter schedule | Per-record open research | Secondary u-blox interference calibration |
| **Fraunhofer IIS Jammertest 2025** | [Zenodo 21332689](https://zenodo.org/records/21332689) · [`arXiv:2608.15819`](https://arxiv.org/abs/2608.15819) | Multi-source interference recordings & characterization | Campaign truth | Per-record open research | Cross-check interference taxonomy |
| **UrbanNav-HK (`Harsh-Urban-1` Mong Kok, `Deep-Urban`)** | [IPNL-POLYU/UrbanNavDataset](https://github.com/IPNL-POLYU/UrbanNavDataset) | RINEX 3.02, Xsens IMU, 3D LiDAR | NovAtel SPAN-CPT | MIT | **Locked held-out test split** (comparable to `CredibleDFGO`) |

### Wave 3 — LiDAR Degeneracy Stress Test & Optional ML Pretrain (~20–35 GB)

| Dataset | Link | Sensors & Format | Ground Truth | License | Target Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **UrbanLoco-HK** | [weisongwen/UrbanLoco](https://github.com/weisongwen/UrbanLoco) | u-blox M8T raw pseudorange/Doppler, Velodyne HDL-32E, Xsens IMU | NovAtel SPAN-CPT | CC-BY-NC-SA-4.0 | Mandatory failure-mode test (LiDAR degeneracy + slow pull-off) |
| **Google Smartphone Decimeter Challenge (GSDC 2023–2024)** | [Kaggle GSDC 2023–2024](https://www.kaggle.com/competitions/smartphone-decimeter-2023/data) | Android `GnssLogger` + RINEX + IMU (156 train traces) | NovAtel SPAN | CC-BY-NC-SA 3.0 IGO | Optional pretraining for `uncert_multi_nc.onnx` (never test traces) |

### Optional Raw-I/Q Reference (Not Required for v1.0)

- **Tuni2025 (TG-GGSD):** In-lab raw I/Q spoofing (8 Galileo E1 + 9 GPS L1, ~30–40 GB/scenario) — [Zenodo 15470142](https://doi.org/10.5281/zenodo.15470142) / [Zenodo 15572975](https://doi.org/10.5281/zenodo.15572975) (CC BY). Requires a software GNSS receiver (e.g., FGI-GSRx) before observable-level use.
- **TEXBAT:** Classic US GPS L1 C/A raw-I/Q spoofing battery — [UT Austin Radionav Lab](https://rnl-data.ae.utexas.edu/datastore/texbat/tbION_for_distribution.pdf).

---

## Four Preprocessing Traps to Enforce in `M01`

1. **u-blox $\pm 1\text{ ms}$ RINEX Clock Jumps (`UrbanNav`):** Always trigger a clock-bias variance reset (`Q_reset = (1e6 m)^2`) whenever $|\Delta\tilde{\rho}_{\text{median}}| > 10^5\text{ m}$ between consecutive epochs.
2. **NovAtel NED Azimuth vs ROS ENU Yaw (`UrbanNav` / `UrbanLoco`):** Convert $\psi_{\text{ENU}} = \operatorname{wrapToPi}(\pi/2 - \psi_{\text{NovAtel}})$ and assert velocity heading matches within $2^\circ$.
3. **GVINS RTK Dropout Masking:** Only score against `/ublox_driver/receiver_pvt` epochs where `carr_soln == 2` (RTK Fixed, horizontal std $< 0.05\text{ m}$).
4. **License & Geographic Split Hygiene (`I6`, `D8`):**
   - ML train: `UrbanNav-HK Medium-Urban-1` (+ optional `GSDC train` + `GVINS sports_field`).
   - Calibration: `Deep-Urban` first half.
   - Held-out test ($\ge 500\text{ m}$ geofence buffer): `Mong Kok (Harsh-Urban-1)`, `UrbanLoco-HK`, `Deep-Urban` second half.
   - Keep `uncert_ublox_mit.onnx` (MIT/Apache-2.0 clean) separate from `uncert_multi_nc.onnx` (NC-licensed training data).
