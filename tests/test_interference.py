from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest

from fgo_integrity.interference import (
    InterferenceConfig,
    InterferenceInjector,
    load_interference_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs" / "interference"


def _write_synthetic_trace(path: Path, *, t_end_s: float = 450.0, dt_s: float = 10.0) -> None:
    """Write a tiny synthetic m02_trace.csv fixture with 3 satellites per epoch."""
    t0 = 1700000000.0
    lines = [
        "# synthetic M03 test fixture\n",
        "ORIGIN,-2418181.500000,5385962.290000,2405305.180000\n",
        "LEVER,0.000000,0.860000,-0.310000\n",
        "SAT_FRAME,tx\n",
        f"INIT,{t0:.6f},0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0\n",
    ]
    sats = [
        # (sys, prn, el_rad, cn0_dbhz, base_pr, base_rr)
        (0, 5, 0.45, 29.0, 22000000.0, 120.0),
        (0, 12, 1.15, 36.0, 20500000.0, -45.0),  # highest elevation
        (2, 24, 0.70, 26.0, 23100000.0, 80.0),
    ]
    n_steps = round(t_end_s / dt_s) + 1
    for i in range(n_steps):
        ts = t0 + i * dt_s
        lines.append(f"IMU,{ts:.6f},0.0,0.0,9.81,0.0,0.0,0.0\n")
        for sys_id, prn, el_rad, cn0, base_pr, base_rr in sats:
            pr = base_pr + 10.0 * i
            rr = base_rr
            lines.append(
                f"OBS,{ts:.6f},{sys_id},{prn},0,{pr:.6f},{rr:.6f},"
                f"15000000.0,15000000.0,10000000.0,100.0,-200.0,300.0,"
                f"0.0,0.0,0.0,2.5,0.8,0.1,{cn0:.3f},{el_rad:.6f},1.000000,0\n"
            )
    path.write_text("".join(lines), encoding="utf-8")


def _parse_obs_rows(path: Path) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("OBS,"):
            rows.append(line.split(","))
    return rows


def test_zero_attack_byte_identical_sha256(tmp_path: Path) -> None:
    clean_csv = tmp_path / "clean.csv"
    out_csv = tmp_path / "zero.csv"
    _write_synthetic_trace(clean_csv, t_end_s=100.0, dt_s=10.0)

    cfg = load_interference_config(CONFIG_DIR / "zero_attack.yaml")
    summary = InterferenceInjector(cfg).inject_trace_csv(clean_csv, out_csv)

    assert summary.mode == "zero_attack"
    assert summary.obs_modified == 0
    assert summary.obs_dropped == 0
    assert summary.max_abs_pr_bias_m == 0.0
    assert summary.input_sha256 == summary.output_sha256
    assert clean_csv.read_bytes() == out_csv.read_bytes()


def test_fixed_seed_determinism(tmp_path: Path) -> None:
    clean_csv = tmp_path / "clean.csv"
    out_a = tmp_path / "jam_a.csv"
    out_b = tmp_path / "jam_b.csv"
    out_c = tmp_path / "jam_c.csv"
    _write_synthetic_trace(clean_csv, t_end_s=320.0, dt_s=10.0)

    cfg = load_interference_config(CONFIG_DIR / "broadband_jam.yaml")
    sum_a = InterferenceInjector(cfg, seed=123).inject_trace_csv(clean_csv, out_a)
    sum_b = InterferenceInjector(cfg, seed=123).inject_trace_csv(clean_csv, out_b)
    sum_c = InterferenceInjector(cfg, seed=999).inject_trace_csv(clean_csv, out_c)

    assert sum_a.output_sha256 == sum_b.output_sha256
    assert out_a.read_bytes() == out_b.read_bytes()
    assert sum_a.output_sha256 != sum_c.output_sha256
    assert sum_a.obs_modified > 0


@pytest.mark.parametrize(
    "yaml_name",
    [
        "zero_attack.yaml",
        "broadband_jam.yaml",
        "swept_jam.yaml",
        "instant_jump.yaml",
        "gradual_pulloff.yaml",
        "clock_push.yaml",
        "jt25_broadband_ramp.yaml",
        "jt25_meaconing_pulloff.yaml",
        "fm_coordinated_slow_pulloff.yaml",
        "fm_persistent_gt_lag.yaml",
        "fm_starvation_lt5.yaml",
    ],
)
def test_all_repo_configs_parse_and_perturb(tmp_path: Path, yaml_name: str) -> None:
    clean_csv = tmp_path / "clean.csv"
    out_csv = tmp_path / f"out_{yaml_name}.csv"
    _write_synthetic_trace(clean_csv, t_end_s=450.0, dt_s=10.0)

    cfg = load_interference_config(CONFIG_DIR / yaml_name)
    summary = InterferenceInjector(cfg).inject_trace_csv(clean_csv, out_csv)

    assert summary.epochs_total == 46
    assert summary.obs_total == 46 * 3

    if cfg.mode == "zero_attack":
        assert summary.obs_modified == 0
        assert summary.input_sha256 == summary.output_sha256
    elif cfg.mode == "sat_starvation":
        # Fixture has 3 sats per epoch; fm_starvation_lt5 sets max_sats=3 so none dropped here.
        assert summary.obs_modified == 0
        assert summary.obs_dropped == 0
    else:
        assert summary.obs_modified > 0
        assert summary.output_sha256 != summary.input_sha256
        assert len(summary.target_sats) >= 1

    if cfg.mode in {"instant_jump", "gradual_pulloff", "clock_push"}:
        assert summary.max_abs_pr_bias_m > 1.0
    if cfg.mode in {"broadband_jam", "swept_jam"}:
        assert summary.obs_dropped > 0
    if yaml_name.startswith("jt25_"):
        assert cfg.calibration_source == "empirical_fgi_jammertest_2025"
        assert "etsin.fairdata.fi" in cfg.reference
    if yaml_name.startswith("fm_"):
        assert cfg.calibration_source == "parametric_failure_mode"


def test_gradual_pulloff_doppler_consistency_and_readmission(tmp_path: Path) -> None:
    clean_csv = tmp_path / "clean.csv"
    out_csv = tmp_path / "pulloff.csv"
    _write_synthetic_trace(clean_csv, t_end_s=40.0, dt_s=1.0)

    cfg = InterferenceConfig(
        name="pulloff_unit",
        mode="gradual_pulloff",
        seed=42,
        t_start_s=10.0,
        t_end_s=30.0,
        target_mode="highest_el_single_sat",
        params={"ramp_rate_mps": 2.0, "max_bias_m": 20.0, "apply_doppler": True},
    )
    summary = InterferenceInjector(cfg).inject_trace_csv(clean_csv, out_csv)
    assert summary.target_sats == [(0, 12)]
    assert math.isclose(summary.max_abs_pr_bias_m, 20.0, rel_tol=0.0, abs_tol=1e-5)

    clean_rows = _parse_obs_rows(clean_csv)
    out_rows = _parse_obs_rows(out_csv)
    assert len(clean_rows) == len(out_rows)

    t0 = float(clean_rows[0][1])
    for c_row, o_row in zip(clean_rows, out_rows, strict=True):
        t_rel = float(c_row[1]) - t0
        sat_key = (int(c_row[2]), int(c_row[3]))
        pr_diff = float(o_row[5]) - float(c_row[5])
        rr_diff = float(o_row[6]) - float(c_row[6])

        if sat_key != (0, 12):
            assert pr_diff == 0.0
            assert rr_diff == 0.0
            continue

        if t_rel < 10.0 or t_rel > 30.0:
            # Before attack and after t_end_s (clean re-admission)
            assert math.isclose(pr_diff, 0.0, abs_tol=1e-6)
            assert math.isclose(rr_diff, 0.0, abs_tol=1e-6)
        elif t_rel < 20.0:
            # Active linear ramp: pr_diff = 2*(t_rel-10), Doppler shift = +2.0 m/s
            expected_bias = 2.0 * (t_rel - 10.0)
            assert math.isclose(pr_diff, expected_bias, abs_tol=1e-5)
            assert math.isclose(rr_diff, 2.0, abs_tol=1e-5)
        else:
            # Saturated at max_bias_m = 20.0 m -> Doppler shift returns to 0
            assert math.isclose(pr_diff, 20.0, abs_tol=1e-5)
            assert math.isclose(rr_diff, 0.0, abs_tol=1e-5)


def test_extract_jt25_profile_cli(tmp_path: Path) -> None:
    clean_csv = tmp_path / "clean_cn0.csv"
    jammed_csv = tmp_path / "jammed_cn0.csv"
    out_yaml = tmp_path / "jt25_out.yaml"

    clean_lines = ["timestamp_s,cn0_dbhz\n"]
    jammed_lines = ["timestamp_s,cn0_dbhz\n"]
    for i in range(40):
        t = 1000.0 + float(i)
        clean_lines.append(f"{t:.1f},42.0\n")
        cn0 = 24.0 if 10 <= i <= 25 else 42.0
        jammed_lines.append(f"{t:.1f},{cn0:.1f}\n")

    clean_csv.write_text("".join(clean_lines), encoding="utf-8")
    jammed_csv.write_text("".join(jammed_lines), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "extract_jt25_profile.py"),
            "--clean",
            str(clean_csv),
            "--jammed",
            str(jammed_csv),
            "--output",
            str(out_yaml),
            "--name",
            "jt25_synth_test",
            "--mode",
            "broadband_jam",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    cfg = load_interference_config(out_yaml)
    assert cfg.name == "jt25_synth_test"
    assert cfg.mode == "broadband_jam"
    assert cfg.calibration_source == "empirical_cn0_extract"
    assert math.isclose(cfg.t_start_s, 10.0, abs_tol=1e-3)
    assert math.isclose(cfg.t_end_s, 25.0, abs_tol=1e-3)
    assert math.isclose(float(cfg.params["cn0_drop_db"]), 18.0, abs_tol=0.5)


def test_sat_starvation_highest_el_and_random_determinism(tmp_path: Path) -> None:
    clean_csv = tmp_path / "clean.csv"
    t0 = 1700000000.0
    lines = [
        "# synthetic M06 starvation fixture (6 satellites per epoch)\n",
        "ORIGIN,-2418181.500000,5385962.290000,2405305.180000\n",
        "LEVER,0.000000,0.860000,-0.310000\n",
        "SAT_FRAME,tx\n",
        f"INIT,{t0:.6f},0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0\n",
    ]
    sats = [
        (0, 1, 0.20),
        (0, 2, 0.45),
        (0, 3, 0.70),
        (0, 4, 0.90),
        (2, 5, 1.10),
        (2, 6, 1.30),
    ]
    for i in range(5):
        ts = t0 + 10.0 * i
        lines.append(f"IMU,{ts:.6f},0.0,0.0,9.81,0.0,0.0,0.0\n")
        for sys_id, prn, el_rad in sats:
            lines.append(
                f"OBS,{ts:.6f},{sys_id},{prn},0,22000000.0,0.0,"
                f"15000000.0,15000000.0,10000000.0,100.0,-200.0,300.0,"
                f"0.0,0.0,0.0,2.5,0.8,0.1,35.0,{el_rad:.6f},1.0,0\n"
            )
    clean_csv.write_text("".join(lines), encoding="utf-8")

    # highest_el strategy keeps PRNs 4, 5, 6 inside [10, 30] s and restores all 6 outside.
    cfg_el = InterferenceConfig(
        name="starve_el",
        mode="sat_starvation",
        seed=42,
        t_start_s=10.0,
        t_end_s=30.0,
        target_mode="all",
        params={"max_sats": 3, "keep_strategy": "highest_el", "add_pr_noise_std_m": 0.5},
    )
    out_el = tmp_path / "starve_el.csv"
    sum_el = InterferenceInjector(cfg_el).inject_trace_csv(clean_csv, out_el)
    assert sum_el.obs_dropped == 9  # 3 epochs x 3 dropped
    assert sum_el.max_abs_pr_bias_m > 0.0

    by_epoch: dict[float, list[tuple[int, int]]] = {}
    for row in _parse_obs_rows(out_el):
        t_rel = round(float(row[1]) - t0, 3)
        if row[22].strip() not in {"1", "true"}:
            by_epoch.setdefault(t_rel, []).append((int(row[2]), int(row[3])))

    assert len(by_epoch[0.0]) == 6
    assert len(by_epoch[40.0]) == 6
    for t_in in (10.0, 20.0, 30.0):
        assert sorted(by_epoch[t_in]) == [(0, 4), (2, 5), (2, 6)]

    # random strategy is bit-identical for identical seeds and differs across seeds.
    cfg_rand = InterferenceConfig(
        name="starve_rand",
        mode="sat_starvation",
        seed=7,
        t_start_s=10.0,
        t_end_s=30.0,
        target_mode="all",
        params={"max_sats": 3, "keep_strategy": "random", "add_pr_noise_std_m": 0.0},
    )
    out_r1 = tmp_path / "r1.csv"
    out_r2 = tmp_path / "r2.csv"
    out_r3 = tmp_path / "r3.csv"
    s1 = InterferenceInjector(cfg_rand, seed=7).inject_trace_csv(clean_csv, out_r1)
    s2 = InterferenceInjector(cfg_rand, seed=7).inject_trace_csv(clean_csv, out_r2)
    s3 = InterferenceInjector(cfg_rand, seed=99).inject_trace_csv(clean_csv, out_r3)
    assert s1.output_sha256 == s2.output_sha256
    assert s1.output_sha256 != s3.output_sha256
    assert s1.obs_dropped == 9

    by_epoch_r: dict[float, int] = {}
    for row in _parse_obs_rows(out_r1):
        t_rel = round(float(row[1]) - t0, 3)
        if row[22].strip() not in {"1", "true"}:
            by_epoch_r[t_rel] = by_epoch_r.get(t_rel, 0) + 1
    assert by_epoch_r[0.0] == 6
    assert by_epoch_r[10.0] == 3
    assert by_epoch_r[20.0] == 3
    assert by_epoch_r[30.0] == 3
    assert by_epoch_r[40.0] == 6

    # Verify invalid keep_strategy fails loudly.
    cfg_bad = InterferenceConfig(
        name="starve_bad",
        mode="sat_starvation",
        t_start_s=10.0,
        t_end_s=30.0,
        params={"max_sats": 3, "keep_strategy": "unknown"},
    )
    with pytest.raises(ValueError, match="Unsupported keep_strategy"):
        InterferenceInjector(cfg_bad).inject_trace_csv(clean_csv, tmp_path / "bad.csv")
