from __future__ import annotations

import numpy as np
import pytest

from fgo_integrity.aci import (
    ACIConfig,
    aci_step_alpha,
    conformal_quantile_from_scores,
    run_online_aci,
)


def test_aci_step_alpha_exact_and_clipped() -> None:
    assert aci_step_alpha(0.05, 0.0, 0.05, 0.1) == pytest.approx(0.055)
    assert aci_step_alpha(0.05, 1.0, 0.05, 0.1) == pytest.approx(0.0)
    assert aci_step_alpha(0.99, 0.0, 0.05, 0.5) == pytest.approx(1.0)
    assert aci_step_alpha(0.12, float("nan"), 0.05, 0.1) == pytest.approx(0.12)
    assert aci_step_alpha(float("nan"), 1.0, 0.07, 0.1) == pytest.approx(0.07)
    assert aci_step_alpha(0.20, 1.0, 0.05, float("inf")) == pytest.approx(0.20)


def test_invariant_i5_monotone_clamp_adversarial() -> None:
    rng = np.random.default_rng(7)
    n = 1000
    errors = np.concatenate(
        [
            np.zeros(200),
            np.full(100, -50.0),
            np.full(100, 1e9),
            np.full(100, np.nan),
            np.full(100, np.inf),
            np.full(100, -np.inf),
            rng.uniform(-10.0, 50.0, size=300),
        ]
    )
    pl_unscaled = np.concatenate(
        [
            np.full(300, 10.0),
            np.full(100, 0.0),
            np.full(100, -5.0),
            np.full(100, np.nan),
            np.full(100, np.inf),
            rng.uniform(0.5, 20.0, size=300),
        ]
    )
    # Adversarial config attempting to push min_scale below 1.0.
    cfg = ACIConfig(
        alpha=0.05,
        gamma=0.25,
        window_size=60,
        init_scale=-3.0,
        min_scale=0.1,
        max_scale=8.0,
    )
    res = run_online_aci(
        errors,
        pl_unscaled,
        config=cfg,
        init_scores=np.array([-5.0, 0.0, np.nan, np.inf, 0.2]),
    )

    assert np.all(np.isfinite(res.scale_t))
    assert np.all(res.scale_t >= 1.0)
    assert np.all(res.scale_t <= 8.0)
    assert np.all(np.isfinite(res.alpha_t))
    assert np.all((res.alpha_t >= 0.0) & (res.alpha_t <= 1.0))
    assert np.all((res.alpha_next >= 0.0) & (res.alpha_next <= 1.0))
    assert res.scale_t.size == n


def test_conformal_quantile_edge_cases() -> None:
    scores = np.array([0.2, 0.5, np.nan, 0.8, 1.5, np.inf])
    # alpha_t = 1.0 -> raw quantile 0.0, clamped >= 1.0 (I5)
    raw_hi, s_hi = conformal_quantile_from_scores(scores, 1.0, min_scale=0.5, max_scale=6.0)
    assert raw_hi == 0.0
    assert s_hi == 1.0

    # alpha_t = 0.0 -> conservative max_scale
    raw_lo, s_lo = conformal_quantile_from_scores(scores, 0.0, min_scale=1.0, max_scale=6.0)
    assert raw_lo == 6.0
    assert s_lo == 6.0

    # NaN alpha_t -> conservative max_scale
    _, s_nan = conformal_quantile_from_scores(scores, float("nan"), max_scale=6.0)
    assert s_nan == 6.0

    # Small alpha_t where ceil((n+1)*(1-alpha_t)) > n -> raw +inf, clamped to max_scale.
    raw_inf, s_inf = conformal_quantile_from_scores(scores, 0.01, min_scale=1.0, max_scale=6.0)
    assert np.isinf(raw_inf)
    assert raw_inf > 0.0
    assert s_inf == 6.0

    # Empty history -> clamped fallback_scale
    _, s_empty = conformal_quantile_from_scores(np.array([np.nan]), 0.05, fallback_scale=0.2)
    assert s_empty == 1.0


def test_coverage_tracking_under_step_distribution_shift() -> None:
    rng = np.random.default_rng(2026)
    pl_unscaled = np.full(1000, 10.0, dtype=np.float64)
    # Regime 1 (0..300): easy nominal errors well below PL (ratio ~ 0.4).
    # Regime 2 (300..1000): harsh step shift (ratio ~ 3.2 +- 0.35).
    err_easy = np.clip(rng.normal(4.0, 0.8, size=300), 0.1, None)
    err_shift = np.clip(rng.normal(32.0, 3.5, size=700), 0.1, None)
    errors = np.concatenate([err_easy, err_shift])

    frozen_cov_shift = float(np.mean(err_shift <= 1.2 * 10.0))
    assert frozen_cov_shift < 0.05

    res = run_online_aci(
        errors,
        pl_unscaled,
        config=ACIConfig(alpha=0.05, gamma=0.05, window_size=120, init_scale=1.2, max_scale=10.0),
    )

    # Pre-shift stays at I5 lower floor after initial seed.
    assert np.all(res.scale_t[:300] >= 1.0)
    assert float(np.median(res.scale_t[50:300])) == pytest.approx(1.0)

    # Post-shift adapts upward and recovers near nominal 95% coverage.
    assert float(np.median(res.scale_t[450:])) > 3.0
    post_shift_cov = 1.0 - float(np.mean(res.err_ind[450:]))
    assert post_shift_cov >= 0.90
    assert post_shift_cov <= 0.99


def test_nan_handling_does_not_corrupt_state() -> None:
    errors = np.array([2.0, 15.0, np.nan, np.inf, 20.0, -np.inf, 3.0, 4.0], dtype=np.float64)
    pl_unscaled = np.array([10.0, 10.0, 10.0, 10.0, 0.0, 10.0, np.nan, 10.0], dtype=np.float64)

    res = run_online_aci(errors, pl_unscaled, config=ACIConfig(alpha=0.05, gamma=0.05))
    expected_valid = np.array([True, True, False, False, False, False, False, True])
    np.testing.assert_array_equal(res.valid, expected_valid)
    assert res.n_valid == 3

    # Invalid epochs hold alpha unchanged.
    for idx in (2, 3, 4, 5, 6):
        assert res.alpha_next[idx] == res.alpha_t[idx]
        assert np.isnan(res.err_ind[idx])
        assert np.isnan(res.pl_aci[idx])
    assert np.all(res.scale_t >= 1.0)


def test_determinism_i8() -> None:
    rng = np.random.default_rng(123)
    errors = np.abs(rng.normal(8.0, 5.0, size=250))
    pl_unscaled = rng.uniform(4.0, 12.0, size=250)
    cfg = ACIConfig(alpha=0.05, gamma=0.05, window_size=80, init_scale=1.325901)

    r1 = run_online_aci(errors, pl_unscaled, config=cfg)
    r2 = run_online_aci(errors, pl_unscaled, config=cfg)

    np.testing.assert_array_equal(r1.alpha_t, r2.alpha_t)
    np.testing.assert_array_equal(r1.alpha_next, r2.alpha_next)
    np.testing.assert_array_equal(r1.scale_t, r2.scale_t)
    np.testing.assert_array_equal(r1.pl_aci, r2.pl_aci)
    np.testing.assert_array_equal(r1.err_ind, r2.err_ind)
    assert r1.to_summary_dict() == r2.to_summary_dict()


def test_input_validation_and_empty_series() -> None:
    empty = run_online_aci(np.array([], dtype=np.float64), np.array([], dtype=np.float64))
    assert empty.n_valid == 0
    assert np.isnan(empty.coverage_rate)
    assert empty.to_summary_dict()["coverage_rate"] is None

    with pytest.raises(ValueError, match="alpha"):
        run_online_aci(np.ones(2), np.ones(2), config=ACIConfig(alpha=0.0))
    with pytest.raises(ValueError, match="gamma"):
        run_online_aci(np.ones(2), np.ones(2), config=ACIConfig(gamma=-0.1))
    with pytest.raises(ValueError, match="window_size"):
        run_online_aci(np.ones(2), np.ones(2), config=ACIConfig(window_size=0))
    with pytest.raises(ValueError, match="shape mismatch"):
        run_online_aci(np.ones(2), np.ones(3))
