# Dataset Registry

> Machine-readable YAML: [`data/DATASETS.yaml`](https://github.com/infinityengi/fgo_integrity/blob/main/data/DATASETS.yaml) · Full preprocessing guide: [`data/README.md`](https://github.com/infinityengi/fgo_integrity/blob/main/data/README.md).
> **No datasets are committed inside Git.**

## 3-Wave Acquisition Plan

| Wave | Datasets | Est. Size | License Highlights | Role |
| :--- | :--- | :--- | :--- | :--- |
| **Wave 1** | [GVINS (`sports_field`)](https://github.com/HKUST-Aerial-Robotics/GVINS-Dataset) + [UrbanNav-HK (`Medium-Urban-1`)](https://github.com/IPNL-POLYU/UrbanNavDataset) | ~8–12 GB | CC-BY-NC-SA-4.0 / MIT | `M01` pipeline bring-up & open-sky checks |
| **Wave 2** | [FGI Jammertest 2025](https://etsin.fairdata.fi/dataset/095782a8-4e31-456e-8719-7021b4c96362), [Jammertest 2024](https://zenodo.org/records/15911359), [UrbanNav-HK (`Harsh-Urban-1` Mong Kok, `Deep-Urban`)](https://github.com/IPNL-POLYU/UrbanNavDataset) | ~15–25 GB | Open research / MIT | Attack calibration & locked held-out evaluation |
| **Wave 3** | [UrbanLoco-HK](https://github.com/weisongwen/UrbanLoco) + [GSDC 2023–2024 Train](https://www.kaggle.com/competitions/smartphone-decimeter-2023/data) | ~20–35 GB | CC-BY-NC-SA | LiDAR degeneracy stress test & optional ML pretrain |

Optional raw-I/Q references (**Tuni2025**, **TEXBAT**) are cataloged in `data/README.md` but skipped in v1.0 because observable-level calibration uses FGI Jammertest 2025 directly.
