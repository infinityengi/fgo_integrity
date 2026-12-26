"""Observable-level GNSS interference and spoofing injector (M03).

Clean-room Apache-2.0 defensive integrity testing module. Perturbs GNSS
observables (pseudorange, range-rate/Doppler, C/N0, loss-of-lock flags)
in ``m02_trace.csv`` files deterministically given a fixed seed (Invariant I8).
No RF signal generation or transmission is performed.
"""

from __future__ import annotations

import hashlib
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml  # type: ignore[import-untyped]

VALID_MODES: frozenset[str] = frozenset(
    {
        "zero_attack",
        "broadband_jam",
        "swept_jam",
        "instant_jump",
        "gradual_pulloff",
        "clock_push",
        "sat_starvation",
    }
)

VALID_TARGET_MODES: frozenset[str] = frozenset(
    {
        "all",
        "highest_el_single_sat",
        "explicit",
        "first_n",
    }
)

_MIN_OBS_FIELDS = 23


@dataclass(frozen=True)
class InterferenceConfig:
    """Configuration for an observable-level GNSS interference scenario."""

    name: str
    mode: str
    calibration_source: str = "parametric_v1"
    reference: str = ""
    seed: int = 42
    t_start_s: float = 0.0
    t_end_s: float = 1e9
    target_mode: str = "all"
    target_sys: int | None = None
    target_prns: list[int] = field(default_factory=list)
    target_count: int = 1
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate mode and target_mode values."""
        if self.mode not in VALID_MODES:
            msg = (
                f"Unsupported interference mode {self.mode!r}; "
                f"expected one of {sorted(VALID_MODES)}"
            )
            raise ValueError(msg)
        if self.target_mode not in VALID_TARGET_MODES:
            msg = (
                f"Unsupported target_mode {self.target_mode!r}; "
                f"expected one of {sorted(VALID_TARGET_MODES)}"
            )
            raise ValueError(msg)
        if self.target_count < 1:
            msg = f"target_count must be >= 1, got {self.target_count}"
            raise ValueError(msg)


@dataclass(frozen=True)
class InjectionSummary:
    """Summary metrics and checksums for an interference injection run."""

    mode: str
    seed: int
    epochs_total: int
    obs_total: int
    obs_modified: int
    obs_dropped: int
    max_abs_pr_bias_m: float
    target_sats: list[tuple[int, int]]
    input_sha256: str
    output_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary to a JSON-compatible dictionary."""
        return {
            "mode": self.mode,
            "seed": self.seed,
            "epochs_total": self.epochs_total,
            "obs_total": self.obs_total,
            "obs_modified": self.obs_modified,
            "obs_dropped": self.obs_dropped,
            "max_abs_pr_bias_m": self.max_abs_pr_bias_m,
            "target_sats": [[sys_id, prn] for sys_id, prn in self.target_sats],
            "input_sha256": self.input_sha256,
            "output_sha256": self.output_sha256,
        }


def load_interference_config(path: Path) -> InterferenceConfig:
    """Load and validate an :class:`InterferenceConfig` from a YAML file.

    Parameters
    ----------
    path
        Path to the YAML scenario file.

    Returns
    -------
    InterferenceConfig
        Validated configuration dataclass.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"Expected YAML mapping in {path}, got {type(raw).__name__}"
        raise ValueError(msg)

    target_sys_raw = raw.get("target_sys")
    target_sys = None if target_sys_raw is None else int(target_sys_raw)

    target_prns_raw = raw.get("target_prns") or []
    target_prns = [int(p) for p in target_prns_raw]

    params_raw = raw.get("params")
    params: dict[str, Any] = dict(params_raw) if isinstance(params_raw, dict) else {}

    return InterferenceConfig(
        name=str(raw["name"]),
        mode=str(raw["mode"]),
        calibration_source=str(raw.get("calibration_source", "parametric_v1")),
        reference=str(raw.get("reference", "")),
        seed=int(raw.get("seed", 42)),
        t_start_s=float(raw.get("t_start_s", 0.0)),
        t_end_s=float(raw.get("t_end_s", 1e9)),
        target_mode=str(raw.get("target_mode", "all")),
        target_sys=target_sys,
        target_prns=target_prns,
        target_count=int(raw.get("target_count", 1)),
        params=params,
    )


def _sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clamp_signed(value: float, max_abs: float) -> tuple[float, bool]:
    """Clamp ``value`` to ``[-abs(max_abs), +abs(max_abs)]``.

    Returns ``(clamped_value, is_saturated)``.
    """
    limit = abs(max_abs)
    if abs(value) >= limit:
        return math.copysign(limit, value) if value != 0.0 else 0.0, True
    return value, False


class InterferenceInjector:
    """Deterministic observable-level GNSS interference injector."""

    def __init__(self, config: InterferenceConfig, seed: int | None = None) -> None:
        self.config = config
        self.seed = config.seed if seed is None else int(seed)
        self._rng = np.random.default_rng(self.seed)

    def _param_float(self, key: str, default: float) -> float:
        return float(self.config.params.get(key, default))

    def _param_bool(self, key: str, default: bool) -> bool:
        return bool(self.config.params.get(key, default))

    def _select_epoch_targets(
        self,
        epoch_rows: list[list[str]],
        locked_targets: set[tuple[int, int]] | None,
    ) -> tuple[set[tuple[int, int]], set[tuple[int, int]] | None]:
        """Determine targeted ``(sys, prn)`` pairs for an active epoch."""
        cfg = self.config
        if cfg.mode == "clock_push" or cfg.target_mode == "all":
            targets = {
                (int(r[2]), int(r[3]))
                for r in epoch_rows
                if cfg.target_sys is None or int(r[2]) == cfg.target_sys
            }
            return targets, locked_targets

        if cfg.target_mode == "explicit":
            prn_set = set(cfg.target_prns)
            targets = {
                (int(r[2]), int(r[3]))
                for r in epoch_rows
                if int(r[3]) in prn_set and (cfg.target_sys is None or int(r[2]) == cfg.target_sys)
            }
            return targets, locked_targets

        if locked_targets is not None:
            return locked_targets, locked_targets

        candidates = [
            r
            for r in epoch_rows
            if r[22].strip() not in {"1", "true"}
            and (cfg.target_sys is None or int(r[2]) == cfg.target_sys)
        ]
        if not candidates:
            return set(), None

        if cfg.target_mode == "highest_el_single_sat":
            best = max(candidates, key=lambda r: (float(r[20]), -int(r[2]), -int(r[3])))
            chosen = {(int(best[2]), int(best[3]))}
            return chosen, chosen

        # target_mode == "first_n"
        chosen = {(int(r[2]), int(r[3])) for r in candidates[: cfg.target_count]}
        return chosen, chosen

    def _perturb_obs_row(
        self,
        fields: list[str],
        t_rel: float,
    ) -> tuple[list[str], bool, bool, float]:
        """Perturb a single targeted ``OBS`` row.

        Returns ``(new_fields, modified, newly_dropped, abs_pr_delta_m)``.
        """
        cfg = self.config
        out = list(fields)
        pr_old = float(out[5])
        rr_str = out[6].strip()
        rr_old = float(rr_str) if rr_str != "" else None
        cn0_old = float(out[19])
        was_excluded = out[22].strip() in {"1", "true"}

        pr_new = pr_old
        rr_new = rr_old
        cn0_new = cn0_old
        excluded_new = was_excluded

        dt = max(0.0, t_rel - cfg.t_start_s)

        if cfg.mode == "broadband_jam":
            cn0_drop = self._param_float("cn0_drop_db", 0.0)
            pr_std = self._param_float("pr_noise_std_m", 0.0)
            rr_std = self._param_float("rr_noise_std_mps", 0.0)
            cn0_thresh = self._param_float("cn0_loss_threshold_dbhz", 15.0)

            cn0_new = max(0.0, cn0_old - cn0_drop)
            if pr_std > 0.0:
                pr_new += float(self._rng.normal(0.0, pr_std))
            if rr_new is not None and rr_std > 0.0:
                rr_new += float(self._rng.normal(0.0, rr_std))
            if cn0_new < cn0_thresh:
                excluded_new = True

        elif cfg.mode == "swept_jam":
            cn0_drop = self._param_float("cn0_drop_db", 0.0)
            pr_std = self._param_float("pr_noise_std_m", 0.0)
            rr_std = self._param_float("rr_noise_std_mps", 0.0)
            cn0_thresh = self._param_float("cn0_loss_threshold_dbhz", 15.0)
            period = max(1e-6, self._param_float("sweep_period_s", 20.0))

            scale = 0.5 * (1.0 - math.cos(2.0 * math.pi * dt / period))
            cn0_new = max(0.0, cn0_old - cn0_drop * scale)
            if pr_std > 0.0 and scale > 0.0:
                pr_new += float(self._rng.normal(0.0, pr_std * scale))
            if rr_new is not None and rr_std > 0.0 and scale > 0.0:
                rr_new += float(self._rng.normal(0.0, rr_std * scale))
            if cn0_new < cn0_thresh:
                excluded_new = True

        elif cfg.mode == "instant_jump":
            jump_m = self._param_float("jump_m", 0.0)
            pr_new += jump_m

        elif cfg.mode == "gradual_pulloff":
            ramp_rate = self._param_float("ramp_rate_mps", 0.0)
            max_bias = self._param_float("max_bias_m", 50.0)
            apply_doppler = self._param_bool("apply_doppler", True)

            raw_bias = ramp_rate * dt
            bias, saturated = _clamp_signed(raw_bias, max_bias)
            pr_new += bias
            if apply_doppler and rr_new is not None and not saturated:
                rr_new += ramp_rate

        elif cfg.mode == "clock_push":
            jump_m = self._param_float("jump_m", 0.0)
            ramp_rate = self._param_float("ramp_rate_mps", 0.0)
            max_bias = self._param_float("max_bias_m", 50.0)
            apply_doppler = self._param_bool("apply_doppler", True)

            raw_ramp = ramp_rate * dt
            ramp_bias, saturated = _clamp_signed(raw_ramp, max_bias)
            pr_new += jump_m + ramp_bias
            if apply_doppler and rr_new is not None and ramp_rate != 0.0 and not saturated:
                rr_new += ramp_rate

        out[5] = f"{pr_new:.6f}"
        if rr_new is not None:
            out[6] = f"{rr_new:.6f}"
        out[19] = f"{cn0_new:.3f}"
        out[22] = "1" if excluded_new else "0"

        abs_pr_delta = abs(pr_new - pr_old)
        newly_dropped = (not was_excluded) and excluded_new
        modified = (
            abs_pr_delta > 0.0
            or (rr_old is not None and rr_new is not None and abs(rr_new - rr_old) > 0.0)
            or abs(cn0_new - cn0_old) > 0.0
            or newly_dropped
        )
        return out, modified, newly_dropped, abs_pr_delta

    def inject_trace_csv(self, input_path: Path, output_path: Path) -> InjectionSummary:
        """Inject configured interference into an ``m02_trace.csv`` file.

        For ``mode == "zero_attack"``, the file is stream-copied verbatim so
        ``output_sha256 == input_sha256`` (Invariant I8).

        Parameters
        ----------
        input_path
            Source clean ``m02_trace.csv``.
        output_path
            Destination perturbed CSV path.

        Returns
        -------
        InjectionSummary
            Perturbation counts, targeted satellites, and SHA-256 digests.
        """
        input_path = Path(input_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        in_sha = _sha256_file(input_path)

        if self.config.mode == "zero_attack":
            if input_path.resolve() != output_path.resolve():
                shutil.copyfile(input_path, output_path)
            epochs_seen: set[str] = set()
            obs_total = 0
            with input_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("OBS,"):
                        parts = line.split(",", 2)
                        if len(parts) >= 2:
                            epochs_seen.add(parts[1])
                        obs_total += 1
            out_sha = _sha256_file(output_path)
            return InjectionSummary(
                mode=self.config.mode,
                seed=self.seed,
                epochs_total=len(epochs_seen),
                obs_total=obs_total,
                obs_modified=0,
                obs_dropped=0,
                max_abs_pr_bias_m=0.0,
                target_sats=[],
                input_sha256=in_sha,
                output_sha256=out_sha,
            )

        # Reset RNG per trace call for deterministic repeatability
        self._rng = np.random.default_rng(self.seed)

        t0: float | None = None
        epochs_seen = set()
        obs_total = 0
        obs_modified = 0
        obs_dropped = 0
        max_abs_pr_bias_m = 0.0
        locked_targets: set[tuple[int, int]] | None = None
        all_targeted: set[tuple[int, int]] = set()

        def flush_epoch(
            epoch_lines: list[tuple[list[str], str]],
            out_fh: Any,
        ) -> None:
            nonlocal obs_modified, obs_dropped, max_abs_pr_bias_m, locked_targets
            if not epoch_lines:
                return
            assert t0 is not None
            ts = float(epoch_lines[0][0][1])
            t_rel = ts - t0
            in_window = self.config.t_start_s <= t_rel <= self.config.t_end_s

            if not in_window:
                for _fields, raw_line in epoch_lines:
                    out_fh.write(raw_line)
                return

            if self.config.mode == "sat_starvation":
                max_sats = max(0, int(self.config.params.get("max_sats", 3)))
                keep_strategy = str(self.config.params.get("keep_strategy", "highest_el"))
                add_pr_noise_std_m = float(self.config.params.get("add_pr_noise_std_m", 0.0))

                active_indices = [
                    idx
                    for idx, (fields, _raw) in enumerate(epoch_lines)
                    if fields[22].strip() not in {"1", "true"}
                ]
                surviving_indices: set[int]
                if len(active_indices) <= max_sats:
                    surviving_indices = set(active_indices)
                elif keep_strategy == "highest_el":
                    ranked = sorted(
                        active_indices,
                        key=lambda idx: (
                            -float(epoch_lines[idx][0][20]),
                            int(epoch_lines[idx][0][2]),
                            int(epoch_lines[idx][0][3]),
                        ),
                    )
                    surviving_indices = set(ranked[:max_sats])
                elif keep_strategy == "random":
                    chosen = self._rng.choice(active_indices, size=max_sats, replace=False)
                    surviving_indices = {int(x) for x in chosen}
                else:
                    msg = (
                        f"Unsupported keep_strategy {keep_strategy!r} for sat_starvation; "
                        "expected 'highest_el' or 'random'"
                    )
                    raise ValueError(msg)

                active_set = set(active_indices)
                for idx, (fields, raw_line) in enumerate(epoch_lines):
                    line_ending = "\r\n" if raw_line.endswith("\r\n") else "\n"
                    if idx in active_set and idx not in surviving_indices:
                        new_fields = list(fields)
                        new_fields[22] = "1"
                        obs_modified += 1
                        obs_dropped += 1
                        all_targeted.add((int(fields[2]), int(fields[3])))
                        out_fh.write(",".join(new_fields) + line_ending)
                    elif idx in surviving_indices and add_pr_noise_std_m > 0.0:
                        new_fields = list(fields)
                        delta = float(self._rng.normal(0.0, add_pr_noise_std_m))
                        pr_new = float(new_fields[5]) + delta
                        new_fields[5] = f"{pr_new:.6f}"
                        if delta != 0.0:
                            obs_modified += 1
                        if abs(delta) > max_abs_pr_bias_m:
                            max_abs_pr_bias_m = abs(delta)
                        out_fh.write(",".join(new_fields) + line_ending)
                    else:
                        out_fh.write(raw_line)
                return

            rows_only = [fields for fields, _ in epoch_lines]
            targets, locked_targets = self._select_epoch_targets(rows_only, locked_targets)
            all_targeted.update(targets)

            for fields, raw_line in epoch_lines:
                sat_key = (int(fields[2]), int(fields[3]))
                if sat_key not in targets:
                    out_fh.write(raw_line)
                    continue
                new_fields, mod, dropped, abs_delta = self._perturb_obs_row(fields, t_rel)
                if mod:
                    obs_modified += 1
                if dropped:
                    obs_dropped += 1
                if abs_delta > max_abs_pr_bias_m:
                    max_abs_pr_bias_m = abs_delta
                line_ending = "\r\n" if raw_line.endswith("\r\n") else "\n"
                out_fh.write(",".join(new_fields) + line_ending)

        pending_epoch_ts: str | None = None
        pending_epoch_lines: list[tuple[list[str], str]] = []

        with (
            input_path.open("r", encoding="utf-8", newline="") as in_fh,
            output_path.open("w", encoding="utf-8", newline="") as out_fh,
        ):
            for raw_line in in_fh:
                if raw_line.startswith("INIT,"):
                    flush_epoch(pending_epoch_lines, out_fh)
                    pending_epoch_lines = []
                    pending_epoch_ts = None
                    if t0 is None:
                        parts = raw_line.rstrip("\r\n").split(",")
                        if len(parts) >= 2:
                            t0 = float(parts[1])
                    out_fh.write(raw_line)
                    continue

                if raw_line.startswith("OBS,"):
                    fields = raw_line.rstrip("\r\n").split(",")
                    if len(fields) < _MIN_OBS_FIELDS:
                        flush_epoch(pending_epoch_lines, out_fh)
                        pending_epoch_lines = []
                        pending_epoch_ts = None
                        out_fh.write(raw_line)
                        continue
                    ts_str = fields[1]
                    if t0 is None:
                        t0 = float(ts_str)
                    epochs_seen.add(ts_str)
                    obs_total += 1
                    if pending_epoch_ts is not None and ts_str != pending_epoch_ts:
                        flush_epoch(pending_epoch_lines, out_fh)
                        pending_epoch_lines = []
                    pending_epoch_ts = ts_str
                    pending_epoch_lines.append((fields, raw_line))
                    continue

                # Any non-OBS line (comments, ORIGIN, LEVER, SAT_FRAME, IMU, blank)
                flush_epoch(pending_epoch_lines, out_fh)
                pending_epoch_lines = []
                pending_epoch_ts = None
                out_fh.write(raw_line)

            flush_epoch(pending_epoch_lines, out_fh)

        out_sha = _sha256_file(output_path)
        return InjectionSummary(
            mode=self.config.mode,
            seed=self.seed,
            epochs_total=len(epochs_seen),
            obs_total=obs_total,
            obs_modified=obs_modified,
            obs_dropped=obs_dropped,
            max_abs_pr_bias_m=max_abs_pr_bias_m,
            target_sats=sorted(all_targeted),
            input_sha256=in_sha,
            output_sha256=out_sha,
        )
