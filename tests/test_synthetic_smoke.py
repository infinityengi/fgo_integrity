import numpy as np

from fgo_integrity.synthetic_sim import run_synthetic_spoof_benchmark


def test_synthetic_spoof_benchmark_reproducible_and_protective() -> None:
    r1 = run_synthetic_spoof_benchmark(seed=42, include_speed_bench=False)
    r2 = run_synthetic_spoof_benchmark(seed=42, include_speed_bench=False)
    assert np.array_equal(r1.m2.hpl, r2.m2.hpl)
    assert np.array_equal(r1.m3.est_enu, r2.m3.est_enu)

    # Baseline M0 without FDE drifts significantly under gradual pull-off
    assert r1.m0.max_err_h_m > 5.0

    # Integrity-aware M2 & M3 detect spoofing, exclude the fault, and keep 0 HMI
    for v in (r1.m2, r1.m3):
        assert v.ate_h_m < 2.5
        assert v.detection_delay_s is not None
        assert v.detection_delay_s <= 10.0
        assert v.hmi_count == 0
        assert v.bounding_rate >= 0.98
