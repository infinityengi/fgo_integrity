# M05 — Grey-Box ONNX Uncertainty/Prior Predictor & Conformal Scaling (`M3`)

- **Status:** `todo`
- **Depends on:** M04.
- **Goal:** Train a lightweight credibility-supervised per-satellite uncertainty & fault-prior predictor using anchor-satellite GT clock estimation and Cholesky-damped prior-conditioned NLL loss, export to ONNX Runtime C++ with strict physical floors (`I3`), and calibrate frozen split-conformal scale $s_{\text{off}} \ge 1$ (`I5`).

## MVP Exit Gate
- [ ] Feature exporter verifies $\ge 500\text{ m}$ geofence buffer; Mong Kok stays strictly in `test` (`I6`).
- [ ] `uncert_ublox_mit.onnx` (trained strictly on MIT UrbanNav-Medium + synthetic attacks — Apache-2.0 clean) passes Python-vs-C++ ORT parity $< 10^{-5}$.
- [ ] Adversarial clamp test (`1e5` random inputs) proves `PL_M3 >= PL_floor` (`I3`, `I5`).

## Escape Hatch
Start with a simple **tabular MLP or LightGBM→ONNX** trained on receiver-normalized $\widetilde{C/N_0}$ and innovation features before adding `PyPose` sequence models or `GSDC` pretraining. Only keep the complex model if it improves held-out NLL on `UrbanNav Deep-Urban`.

## Stretch Goals
- [ ] Optional `uncert_multi_nc.onnx` (GSDC pretrained, clearly tagged non-commercial research).
- [ ] Online ACI drift diagnostic curve in ground-truth replay mode only.
