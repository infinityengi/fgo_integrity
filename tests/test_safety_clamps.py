import numpy as np

from fgo_integrity.araim import ARAIMConfig, compute_araim_pl
from fgo_integrity.clamping import (
    clamp_conformal_scale,
    clamp_ml_predictions,
    elevation_sigma_floor,
)


def test_adversarial_ml_inputs_cannot_shrink_pl_below_floor_i3_i5() -> None:
    rng = np.random.default_rng(99)
    el = np.deg2rad([68, 52, 44, 38, 31, 26, 22, 58])
    az = np.deg2rad([15, 72, 130, 188, 240, 295, 342, 212])
    u = np.column_stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)])
    H = np.hstack([-u, np.ones((8, 1))])
    res = np.zeros(8)

    floor_sig = elevation_sigma_floor(el)
    floor_Lambda = np.diag([0.5, 0.5, 0.25, 0.1]) + H.T @ np.diag(1.0 / floor_sig**2) @ H
    floor_res = compute_araim_pl(
        np.linalg.inv(floor_Lambda),
        H,
        floor_sig,
        res,
        p_faults=np.full(8, 1e-5),
        cfg=ARAIMConfig(p_sat_default=1e-5, b_nom_m=0.1, conformal_scale=1.0),
    )

    # 1,000 adversarial clamp checks (zeros, negatives, NaNs, infs)
    for _ in range(1000):
        raw_sig = rng.uniform(-50.0, 2.0, size=8)
        raw_pf = rng.uniform(-1.0, 1e-4, size=8)
        raw_sig[rng.integers(0, 8)] = np.nan
        raw_pf[rng.integers(0, 8)] = -np.inf
        cs, cp = clamp_ml_predictions(raw_sig, raw_pf, el)
        assert np.all(np.isfinite(cs))
        assert np.all(np.isfinite(cp))
        assert np.all(cs >= floor_sig)
        assert np.all(cp >= 1e-5)

    # Verify conformal scale never shrinks below 1.0 (I5)
    for bad_scale in [-5.0, 0.0, 0.3, 0.999, float("nan"), float("inf")]:
        assert clamp_conformal_scale(bad_scale) >= 1.0

    # Verify an adversarially tiny prediction clamped yields PL >= PL_floor (I3)
    tiny_sig, tiny_pf = clamp_ml_predictions(np.full(8, 1e-6), np.full(8, 1e-12), el)
    P_tiny = np.linalg.inv(np.diag([0.5, 0.5, 0.25, 0.1]) + H.T @ np.diag(1.0 / tiny_sig**2) @ H)
    adv_res = compute_araim_pl(
        P_tiny,
        H,
        tiny_sig,
        res,
        p_faults=tiny_pf,
        cfg=ARAIMConfig(p_sat_default=1e-5, b_nom_m=0.1, conformal_scale=0.2),
    )
    assert adv_res.hpl + 1e-9 >= floor_res.hpl
    assert adv_res.vpl + 1e-9 >= floor_res.vpl
