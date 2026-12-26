"""Integrity-aware GNSS/IMU/LiDAR factor-graph reference engine."""

from fgo_integrity.araim import (
    ARAIMConfig,
    ARAIMResult,
    compute_araim_pl,
    solve_axis_pl,
    woodbury_downdate,
)
from fgo_integrity.clamping import (
    clamp_conformal_scale,
    clamp_ml_predictions,
    elevation_sigma_floor,
)
from fgo_integrity.synthetic_sim import (
    BenchmarkResult,
    run_synthetic_spoof_benchmark,
)

__all__ = [
    "ARAIMConfig",
    "ARAIMResult",
    "BenchmarkResult",
    "clamp_conformal_scale",
    "clamp_ml_predictions",
    "compute_araim_pl",
    "elevation_sigma_floor",
    "run_synthetic_spoof_benchmark",
    "solve_axis_pl",
    "woodbury_downdate",
]
__version__ = "0.1.0"
