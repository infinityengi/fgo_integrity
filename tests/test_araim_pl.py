import numpy as np

from fgo_integrity.araim import ARAIMConfig, compute_araim_pl


def _fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    el = np.deg2rad([70, 52, 44, 38, 31, 26, 22, 58])
    az = np.deg2rad([15, 72, 130, 188, 240, 295, 342, 212])
    u = np.column_stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)])
    H = np.hstack([-u, np.ones((8, 1))])
    sig = np.full(8, 1.0)
    Lambda = np.diag([0.5, 0.5, 0.25, 0.1]) + H.T @ np.diag(1.0 / sig**2) @ H
    P0 = np.linalg.inv(Lambda)
    res = np.zeros(8)
    return P0, H, sig, res


def test_radial_hpl_invariant_i4() -> None:
    P0, H, sig, res = _fixture()
    out = compute_araim_pl(P0, H, sig, res, cfg=ARAIMConfig(al_h_m=6.5, al_v_m=9.0))
    assert out.available
    assert np.isclose(out.hpl, np.hypot(out.pl_e, out.pl_n), rtol=1e-12, atol=1e-12)
    assert out.hpl >= max(out.pl_e, out.pl_n)


def test_pl_monotonicity_in_sigma_fault_prior_bias_and_phmi() -> None:
    P0, H, sig, res = _fixture()
    base = compute_araim_pl(P0, H, sig, res, cfg=ARAIMConfig(p_sat_default=1e-5, b_nom_m=0.2))

    # Higher fault prior increases PL
    hi_pf = compute_araim_pl(P0, H, sig, res, cfg=ARAIMConfig(p_sat_default=1e-3, b_nom_m=0.2))
    assert hi_pf.hpl > base.hpl

    # Higher nominal bias increases PL
    hi_b = compute_araim_pl(P0, H, sig, res, cfg=ARAIMConfig(p_sat_default=1e-5, b_nom_m=0.6))
    assert hi_b.hpl > base.hpl

    # Looser PHMI budget decreases PL
    lo_risk = compute_araim_pl(
        P0, H, sig, res, cfg=ARAIMConfig(phmi_h=1e-3, p_sat_default=1e-5, b_nom_m=0.2)
    )
    assert lo_risk.hpl < base.hpl

    # Larger sigma increases PL
    sig2 = sig * 1.6
    Lambda2 = np.diag([0.5, 0.5, 0.25, 0.1]) + H.T @ np.diag(1.0 / sig2**2) @ H
    hi_sig = compute_araim_pl(
        np.linalg.inv(Lambda2), H, sig2, res, cfg=ARAIMConfig(p_sat_default=1e-5, b_nom_m=0.2)
    )
    assert hi_sig.hpl > base.hpl
