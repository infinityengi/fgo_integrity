# License & Clean-Room Audit (`I6` / `I7`)

`fgo_integrity` is distributed under the **Apache License 2.0**. Automated checks in `scripts/audit_licenses.py` verify both **Invariant `I7`** (zero GPL/AGPL/LGPL or quarantined code/imports) and **Invariant `I6`** (zero committed raw datasets, binaries, PDFs, MP4s, `.rrd` recordings, `.onnx` weights, or `HANDOFF.md`).

## 1. Repository Packages

| Path | License | Notes |
| :--- | :--- | :--- |
| `src/fgo_integrity/` | Apache-2.0 | Pure Python reference engine (NumPy + SciPy only) |
| `ros2_ws/src/fgo_integrity_msgs/` | Apache-2.0 | ROS 2 Jazzy message definitions (`package.xml` audited) |
| `ros2_ws/src/fgo_integrity_core/` | Apache-2.0 | Decoupled C++20 / GTSAM 4.3.0 estimator & ARAIM core |
| `ros2_ws/src/fgo_integrity_ros/` | Apache-2.0 | Compiled & tested ROS 2 Jazzy `rclcpp_lifecycle` wrapper (`D15`) |
| `scripts/`, `tests/`, `configs/` | Apache-2.0 | Converters, injectors, benchmarks, deliverable builders (incl. clean-room SciPy 10 Hz Velodyne ICP in `scripts/extract_velodyne_icp_deltas.py`, zero GPL/PCL/KISS-ICP, `I7`) |

## 2. Runtime & Build Dependencies (Permissive Only)

| Dependency | License | Role |
| :--- | :--- | :--- |
| `numpy`, `scipy` | BSD-3-Clause | Linear algebra, statistics, exact Clopper–Pearson / IPS / ROC |
| `matplotlib`, `pillow` | PSF-like / MIT-CMU | Optional SVGs, GIF, offline `PdfPages` report/slides |
| `pyyaml` | MIT | Configuration & interference YAML loading |
| `gtsam` (4.3.0) | BSD-3-Clause | Fixed-lag factor-graph smoothing (`ImuFactor`, `iSAM2`) |
| `Eigen3` | MPL-2.0 | Matrix math (file-level copyleft, unmodified header use) |
| `ROS 2 Jazzy` (`rclcpp`) | Apache-2.0 | Middleware & `.mcap` bag tooling |
| `onnx` / `onnxruntime` (optional) | Apache-2.0 / MIT | Standard opset-13 ML uncertainty runtime |
| `rerun-sdk` (optional) | MIT / Apache-2.0 | Optional `.rrd` 3D replay export |

## 3. Quarantined Packages (Zero Code / Zero Imports)

The following libraries and codebases are strictly **excluded** from this repository and linked binaries:

- `GVINS`, `gnss_comm`, `IC-GVINS` (GPL)
- `FAST-LIO2`, `GLIO` (GPL)
- `evo` Python API (GPL-3.0; all ATE/RPE metrics are implemented clean-room in `src/fgo_integrity/benchmark.py`)
- RWTH IRT `gnssFGO` (independent discrete fixed-lag architecture, `D1`)

## 4. Dual-Checkpoint Data Separation (`D8`)

- **`uncert_ublox_mit.onnx`** (gitignored local artifact): trained exclusively on MIT-licensed `UrbanNav-HK Medium-Urban-1` (`commercial_clean: true`).
- **`uncert_multi_nc.onnx`** (reserved, not bundled): separated for `CC-BY-NC-SA` datasets (`GVINS`, `GSDC`).

## 5. Running the Automated Audit

```bash
uv run --no-sync python scripts/audit_licenses.py
uv run --no-sync python scripts/audit_licenses.py --check-public-ready
```

Exit status `0` confirms zero `I6` and zero `I7` violations across all tracked files. The `--check-public-ready` flag additionally prints non-fatal reminders for pre-public cleanup (such as untracking `deep_research/` before flipping the repository public).
