#!/usr/bin/env python3
"""M06 headless benchmark pipeline (prepare / execute / evaluate / all).

IMPORTANT: Top-level imports are strictly Python standard library so that
``--stage execute`` runs inside Docker ``fgo_integrity:dev`` using
``/usr/bin/python3`` without requiring host ``.venv`` packages.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_yaml_stdlib_or_pyyaml(path: Path) -> dict[str, Any]:
    import yaml  # type: ignore[import-untyped]

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return raw


def _make_job_id(tier: str, scenario: str, seed: int, variant: str, *, probe: bool = False) -> str:
    suffix = "__repeat" if probe else ""
    return f"{tier}__{scenario}__s{seed:02d}__{variant}{suffix}"


def _build_runner_cmd(
    *,
    runner_bin: str,
    trace_rel: str,
    out_tum_rel: str,
    out_jsonl_rel: str,
    variant: str,
    hybrid_config: str,
    hybrid_model: str,
    al_h_m: float,
    al_v_m: float,
) -> list[str]:
    cmd = [
        runner_bin,
        "--trace",
        trace_rel,
        "--out",
        out_tum_rel,
        "--out-jsonl",
        out_jsonl_rel,
        "--variant",
        variant,
        "--al-h",
        f"{al_h_m:.3f}",
        "--al-v",
        f"{al_v_m:.3f}",
    ]
    if variant == "m3_hybrid":
        cmd.extend(["--hybrid-config", hybrid_config, "--hybrid-model", hybrid_model])
    return cmd


def _inject_trace_task(
    task: tuple[str, str, int, str, str, str, float | None, float | None],
) -> tuple[tuple[str, str, int], dict[str, Any], dict[str, Any]]:
    """Worker entrypoint for parallel trace preparation."""
    from fgo_integrity.interference import InterferenceInjector, load_interference_config

    tier, scenario, use_seed, yaml_path_s, clean_trace_s, trace_abs_s, t_start_ov, t_end_ov = task
    base_icfg = load_interference_config(Path(yaml_path_s))
    t_start = base_icfg.t_start_s if t_start_ov is None else float(t_start_ov)
    t_end = base_icfg.t_end_s if t_end_ov is None else float(t_end_ov)
    icfg = dataclasses.replace(base_icfg, seed=use_seed, t_start_s=t_start, t_end_s=t_end)
    trace_abs = Path(trace_abs_s)
    summary = InterferenceInjector(icfg, seed=use_seed).inject_trace_csv(
        Path(clean_trace_s), trace_abs
    )
    entry = {
        "seed": use_seed,
        "attack_start_s": t_start,
        "attack_end_s": t_end,
        "mode": icfg.mode,
        "calibration_source": icfg.calibration_source,
    }
    inj_rec = {
        "tier": tier,
        "scenario": scenario,
        "calibration_source": icfg.calibration_source,
        **summary.to_dict(),
        "t_start_s": t_start,
        "t_end_s": t_end,
    }
    return (tier, scenario, use_seed), entry, inj_rec


def stage_prepare(config_path: Path, repo_root: Path, *, workers: int = 1) -> Path:
    """Generate perturbed traces and ``jobs.jsonl`` manifest."""
    from fgo_integrity.interference import InterferenceInjector, load_interference_config

    cfg = _load_yaml_stdlib_or_pyyaml(config_path)
    out_dir = repo_root / str(cfg["output_dir"])
    traces_dir = out_dir / "traces"
    results_dir = out_dir / "runs"
    traces_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    inputs = cfg["inputs"]
    clean_trace_rel = str(inputs["clean_trace"])
    clean_trace_path = repo_root / clean_trace_rel
    interference_dir = repo_root / str(inputs["interference_dir"])
    hybrid_config_rel = str(inputs["hybrid_config"])
    hybrid_model_rel = str(inputs["hybrid_model"])
    runner_bin_rel = str(inputs["runner_bin"])
    variants = [str(v) for v in cfg["variants"]]
    eval_cfg = cfg["eval"]
    al_h_m = float(eval_cfg["al_h_urban_m"])
    al_v_m = float(eval_cfg["al_v_urban_m"])

    # Cache generated traces by (tier, scenario, seed) so all 4 variants share the exact CSV.
    trace_cache: dict[tuple[str, str, int], dict[str, Any]] = {}
    jobs: list[dict[str, Any]] = []
    injection_summaries: list[dict[str, Any]] = []

    def ensure_trace(
        tier: str,
        scenario: str,
        seed: int | None,
        *,
        t_start_override: float | None = None,
        t_end_override: float | None = None,
    ) -> tuple[str, int, float | None, float | None]:
        yaml_path = interference_dir / f"{scenario}.yaml"
        base_icfg = load_interference_config(yaml_path)
        use_seed = base_icfg.seed if seed is None else int(seed)
        key = (tier, scenario, use_seed)
        if key in trace_cache:
            entry = trace_cache[key]
            return (
                str(entry["trace_rel"]),
                int(entry["seed"]),
                entry["attack_start_s"],
                entry["attack_end_s"],
            )

        if base_icfg.mode == "zero_attack":
            entry = {
                "trace_rel": clean_trace_rel,
                "seed": use_seed,
                "attack_start_s": None,
                "attack_end_s": None,
                "mode": base_icfg.mode,
                "calibration_source": base_icfg.calibration_source,
            }
            trace_cache[key] = entry
            return clean_trace_rel, use_seed, None, None

        t_start = base_icfg.t_start_s if t_start_override is None else float(t_start_override)
        t_end = base_icfg.t_end_s if t_end_override is None else float(t_end_override)
        icfg = dataclasses.replace(base_icfg, seed=use_seed, t_start_s=t_start, t_end_s=t_end)
        trace_rel = f"{cfg['output_dir']}/traces/{tier}__{scenario}__s{use_seed:02d}.csv"
        trace_abs = repo_root / trace_rel
        summary = InterferenceInjector(icfg, seed=use_seed).inject_trace_csv(
            clean_trace_path, trace_abs
        )
        entry = {
            "trace_rel": trace_rel,
            "seed": use_seed,
            "attack_start_s": t_start,
            "attack_end_s": t_end,
            "mode": icfg.mode,
            "calibration_source": icfg.calibration_source,
        }
        trace_cache[key] = entry
        injection_summaries.append(
            {
                "tier": tier,
                "scenario": scenario,
                "calibration_source": icfg.calibration_source,
                **summary.to_dict(),
                "t_start_s": t_start,
                "t_end_s": t_end,
            }
        )
        return trace_rel, use_seed, t_start, t_end

    def add_job(
        tier: str,
        scenario: str,
        seed: int,
        variant: str,
        trace_rel: str,
        attack_start_s: float | None,
        attack_end_s: float | None,
        *,
        is_probe: bool = False,
        ref_job_id: str | None = None,
    ) -> None:
        job_id = _make_job_id(tier, scenario, seed, variant, probe=is_probe)
        out_tum_rel = f"{cfg['output_dir']}/runs/{job_id}.tum"
        out_jsonl_rel = f"{cfg['output_dir']}/runs/{job_id}.jsonl"
        jobs.append(
            {
                "job_id": job_id,
                "tier": tier,
                "scenario": scenario,
                "seed": int(seed),
                "variant": variant,
                "trace_rel": trace_rel,
                "out_tum_rel": out_tum_rel,
                "out_jsonl_rel": out_jsonl_rel,
                "attack_start_s": attack_start_s,
                "attack_end_s": attack_end_s,
                "is_probe": is_probe,
                "ref_job_id": ref_job_id,
                "cmd": _build_runner_cmd(
                    runner_bin=runner_bin_rel,
                    trace_rel=trace_rel,
                    out_tum_rel=out_tum_rel,
                    out_jsonl_rel=out_jsonl_rel,
                    variant=variant,
                    hybrid_config=hybrid_config_rel,
                    hybrid_model=hybrid_model_rel,
                    al_h_m=al_h_m,
                    al_v_m=al_v_m,
                ),
            }
        )

    # Tier 1: Canonical 8 profiles x 4 variants.
    for scenario in cfg["tier1_scenarios"]:
        trace_rel, seed_used, t0, t1 = ensure_trace("tier1", str(scenario), None)
        for variant in variants:
            add_job("tier1", str(scenario), seed_used, variant, trace_rel, t0, t1)

    # Tier 2: Monte Carlo sweep (supports explicit `seeds` or `seed_range: [start, stop]`).
    tier2 = cfg["tier2"]
    if "seed_range" in tier2:
        sr = tier2["seed_range"]
        seeds = list(range(int(sr[0]), int(sr[1])))
    else:
        seeds = [int(s) for s in tier2["seeds"]]

    if workers > 1:
        pending_tasks: list[tuple[str, str, int, str, str, str, float | None, float | None]] = []
        planned_rel: dict[tuple[str, str, int], str] = {}
        for sc_entry in tier2["scenarios"]:
            sc_name = str(sc_entry["name"])
            jitter = bool(sc_entry.get("jitter_onset", False))
            yaml_path = interference_dir / f"{sc_name}.yaml"
            for seed in seeds:
                key = ("tier2", sc_name, int(seed))
                if key in trace_cache or key in planned_rel:
                    continue
                t_s = (
                    float(sc_entry["onset_base_s"]) + float(seed) * float(sc_entry["onset_step_s"])
                    if jitter
                    else None
                )
                t_e = (t_s + float(sc_entry["duration_s"])) if t_s is not None else None
                trace_rel = f"{cfg['output_dir']}/traces/tier2__{sc_name}__s{int(seed):02d}.csv"
                planned_rel[key] = trace_rel
                pending_tasks.append(
                    (
                        "tier2",
                        sc_name,
                        int(seed),
                        str(yaml_path),
                        str(clean_trace_path),
                        str(repo_root / trace_rel),
                        t_s,
                        t_e,
                    )
                )
        if pending_tasks:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                for key, entry, inj_rec in pool.map(_inject_trace_task, pending_tasks):
                    entry["trace_rel"] = planned_rel[key]
                    trace_cache[key] = entry
                    injection_summaries.append(inj_rec)

    for sc_entry in tier2["scenarios"]:
        sc_name = str(sc_entry["name"])
        jitter = bool(sc_entry.get("jitter_onset", False))
        for seed in seeds:
            if jitter:
                t_s = float(sc_entry["onset_base_s"]) + float(seed) * float(
                    sc_entry["onset_step_s"]
                )
                t_e = t_s + float(sc_entry["duration_s"])
                trace_rel, seed_used, t0, t1 = ensure_trace(
                    "tier2", sc_name, seed, t_start_override=t_s, t_end_override=t_e
                )
            else:
                trace_rel, seed_used, t0, t1 = ensure_trace("tier2", sc_name, seed)
            for variant in variants:
                add_job("tier2", sc_name, seed_used, variant, trace_rel, t0, t1)

    # Tier 3: Mandatory Failure Modes.
    for scenario in cfg["tier3_failure_modes"]:
        trace_rel, seed_used, t0, t1 = ensure_trace("tier3", str(scenario), None)
        for variant in variants:
            add_job("tier3", str(scenario), seed_used, variant, trace_rel, t0, t1)

    # I8 Repeatability probes.
    for probe in cfg.get("repeatability_probes", []):
        tier = str(probe["tier"])
        scenario = str(probe["scenario"])
        seed = int(probe["seed"])
        variant = str(probe["variant"])
        entry = trace_cache[(tier, scenario, seed)]
        ref_id = _make_job_id(tier, scenario, seed, variant, probe=False)
        add_job(
            tier,
            scenario,
            seed,
            variant,
            str(entry["trace_rel"]),
            entry["attack_start_s"],
            entry["attack_end_s"],
            is_probe=True,
            ref_job_id=ref_id,
        )

    jobs_path = out_dir / "jobs.jsonl"
    with jobs_path.open("w", encoding="utf-8") as fh:
        for job in jobs:
            fh.write(json.dumps(job) + "\n")

    inj_path = out_dir / "injection_summaries.json"
    inj_path.write_text(json.dumps(injection_summaries, indent=2), encoding="utf-8")

    print(
        f"[m06 prepare] prepared {len(jobs)} jobs and {len(injection_summaries)} "
        f"perturbed traces in {out_dir}"
    )
    return jobs_path


def _rewrite_out_args(cmd: list[str], out_tum_tmp: str, out_jsonl_tmp: str) -> list[str]:
    rewritten = list(cmd)
    for i, tok in enumerate(rewritten[:-1]):
        if tok == "--out":
            rewritten[i + 1] = out_tum_tmp
        elif tok == "--out-jsonl":
            rewritten[i + 1] = out_jsonl_tmp
    return rewritten


def _run_one_job(
    job: dict[str, Any],
    repo_root: Path,
    env: dict[str, str],
    force: bool,
    core_queue: queue.Queue[int] | None,
    has_taskset: bool,
) -> tuple[str, bool, float, str]:
    job_id = str(job["job_id"])
    out_jsonl = repo_root / str(job["out_jsonl_rel"])
    out_tum = repo_root / str(job["out_tum_rel"])
    out_jsonl_tmp = repo_root / f"{job['out_jsonl_rel']}.tmp"
    out_tum_tmp = repo_root / f"{job['out_tum_rel']}.tmp"
    if (
        not force
        and out_jsonl.exists()
        and out_jsonl.stat().st_size > 0
        and out_tum.exists()
        and out_tum.stat().st_size > 0
        and not out_jsonl_tmp.exists()
        and not out_tum_tmp.exists()
    ):
        return job_id, True, 0.0, ""

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    cmd = _rewrite_out_args(
        list(job["cmd"]), f"{job['out_tum_rel']}.tmp", f"{job['out_jsonl_rel']}.tmp"
    )
    core_id: int | None = None
    if core_queue is not None:
        core_id = core_queue.get()
    try:
        if has_taskset and core_id is not None:
            cmd = ["taskset", "-c", str(core_id), *cmd]
        t0 = time.monotonic()
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        dt = time.monotonic() - t0
    finally:
        if core_queue is not None and core_id is not None:
            core_queue.put(core_id)

    if proc.returncode != 0:
        for tmp_path in (out_jsonl_tmp, out_tum_tmp):
            if tmp_path.exists():
                tmp_path.unlink()
        err_msg = f"rc={proc.returncode} stderr={proc.stderr.strip()[-400:]}"
        return job_id, False, dt, err_msg

    os.replace(out_tum_tmp, out_tum)
    os.replace(out_jsonl_tmp, out_jsonl)
    return job_id, False, dt, ""


def stage_execute(
    jobs_path: Path,
    repo_root: Path,
    *,
    workers: int = 16,
    shard_index: int = 0,
    num_shards: int = 1,
    force: bool = False,
) -> None:
    """Execute ``jobs.jsonl`` via ``m02_headless_runner`` using stdlib only."""
    os.umask(0)
    all_jobs = [
        json.loads(line)
        for line in jobs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if num_shards > 1:
        jobs = [j for i, j in enumerate(all_jobs) if (i % num_shards) == shard_index]
    else:
        jobs = all_jobs

    # Longest-Job-First scheduling so slow m2_araim runs start immediately.
    variant_prio = {"m2_araim": 0, "m3_hybrid": 1, "m1_robust": 2, "m0_l2": 3}
    jobs.sort(key=lambda j: (variant_prio.get(str(j.get("variant")), 4), str(j["job_id"])))

    n_workers = max(1, workers)
    has_taskset = shutil.which("taskset") is not None
    core_queue: queue.Queue[int] | None = None
    if has_taskset:
        try:
            avail_cores = sorted(os.sched_getaffinity(0))
        except AttributeError:
            avail_cores = list(range(os.cpu_count() or 1))
        if avail_cores:
            core_queue = queue.Queue()
            for i in range(n_workers):
                core_queue.put(avail_cores[i % len(avail_cores)])

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["TBB_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    t_start = time.monotonic()
    done = 0
    ran = 0
    skipped = 0
    failed: list[tuple[str, str]] = []
    total = len(jobs)

    print(
        f"[m06 execute] running {total} jobs (shard {shard_index}/{num_shards}, "
        f"workers={n_workers}, taskset_pinning={has_taskset and core_queue is not None})",
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        future_map = {
            pool.submit(_run_one_job, job, repo_root, env, force, core_queue, has_taskset): job
            for job in jobs
        }
        for fut in concurrent.futures.as_completed(future_map):
            job_id, was_skipped, _dt, err = fut.result()
            done += 1
            if was_skipped:
                skipped += 1
            else:
                ran += 1
            if err:
                failed.append((job_id, err))
                print(f"[m06 execute] FAIL {job_id}: {err}", file=sys.stderr, flush=True)
            if done % 15 == 0 or done == total:
                elapsed = time.monotonic() - t_start
                rate = (elapsed / ran) if ran > 0 else 0.0
                try:
                    load1 = os.getloadavg()[0]
                except OSError:
                    load1 = -1.0
                print(
                    f"[m06 execute] progress {done}/{total} (ran={ran}, skipped={skipped}, "
                    f"failed={len(failed)}, elapsed={elapsed:.1f}s, "
                    f"avg={rate:.2f}s/ran, load1={load1:.1f})",
                    flush=True,
                )

    elapsed_total = time.monotonic() - t_start
    print(
        f"[m06 execute] finished {done}/{total} in {elapsed_total:.1f}s "
        f"(ran={ran}, skipped={skipped}, failed={len(failed)})",
        flush=True,
    )
    if failed:
        raise RuntimeError(f"{len(failed)} benchmark jobs failed; first={failed[0]}")


def _pool_stanford_summary(
    err_h_list: list[Any],
    hpl_list: list[Any],
    al_h_urban: float,
    al_h_tight: float,
) -> dict[str, Any]:
    import numpy as np

    from fgo_integrity.benchmark import bounding_rate_with_cis, classify_stanford

    err_all = np.concatenate(err_h_list)
    hpl_all = np.concatenate(hpl_list)
    st_u = classify_stanford(err_all, hpl_all, al_h_urban)
    st_t = classify_stanford(err_all, hpl_all, al_h_tight)
    cis = bounding_rate_with_cis(err_all, hpl_all)
    return {
        "n_epochs_pooled": int(err_all.size),
        "coverage_ci": cis,
        "stanford_urban": st_u.to_dict(),
        "stanford_tight": st_t.to_dict(),
    }


def stage_evaluate(
    config_path: Path,
    repo_root: Path,
    *,
    cleanup_traces: bool = False,
) -> None:
    """Evaluate all completed runs, audit I3/I4/I5/I8, and write summary tables."""
    import numpy as np

    from fgo_integrity.benchmark import (
        ARAIM_VARIANTS,
        aggregate_seed_metrics,
        compute_roc_auc,
        compute_trajectory_calibration,
        evaluate_single_run,
        load_run_series,
        write_i8_manifest,
        write_summary_tables,
    )

    cfg = _load_yaml_stdlib_or_pyyaml(config_path)
    out_dir = repo_root / str(cfg["output_dir"])
    jobs_path = out_dir / "jobs.jsonl"
    gt_tum = repo_root / str(cfg["inputs"]["gt_tum"])
    eval_cfg = cfg["eval"]
    max_dt_s = float(eval_cfg["max_dt_s"])
    val_window = (float(eval_cfg["val_window_s"][0]), float(eval_cfg["val_window_s"][1]))
    warm_up_s = float(eval_cfg["warm_up_s"])
    al_h_urban = float(eval_cfg["al_h_urban_m"])
    al_h_tight = float(eval_cfg["al_h_tight_m"])
    al_v_urban = float(eval_cfg["al_v_urban_m"])
    al_v_tight = float(eval_cfg["al_v_tight_m"])

    jobs = [
        json.loads(line)
        for line in jobs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    job_by_id = {str(j["job_id"]): j for j in jobs}

    per_run_rows: list[dict[str, Any]] = []
    probe_checks: list[dict[str, Any]] = []

    # Accumulators for pooled ROC, calibration, and Stanford grids (M2_araim vs M3_hybrid).
    roc_acc: dict[str, dict[str, list[Any]]] = {
        v: {"ss": [], "chi2": [], "labels": []} for v in sorted(ARAIM_VARIANTS)
    }
    cal_acc: dict[str, dict[str, list[Any]]] = {
        v: {"err_enu": [], "hpl": [], "vpl": [], "pl_e": [], "pl_n": [], "pl_u": []}
        for v in sorted(ARAIM_VARIANTS)
    }
    stanford_clean: dict[str, dict[str, list[Any]]] = {
        v: {"err_h": [], "hpl": []} for v in sorted(ARAIM_VARIANTS)
    }
    stanford_atk_t2: dict[str, dict[str, list[Any]]] = {
        v: {"err_h": [], "hpl": []} for v in sorted(ARAIM_VARIANTS)
    }
    stanford_by_sc: dict[str, dict[str, dict[str, list[Any]]]] = {}

    invariant_failures: list[str] = []
    tracked_outputs: list[Path] = [config_path, jobs_path]
    inj_path = out_dir / "injection_summaries.json"
    if inj_path.exists():
        tracked_outputs.append(inj_path)

    for job in jobs:
        job_id = str(job["job_id"])
        jsonl_path = repo_root / str(job["out_jsonl_rel"])
        tum_path = repo_root / str(job["out_tum_rel"])
        if not jsonl_path.exists() or not tum_path.exists():
            raise FileNotFoundError(f"Missing output for {job_id}: {jsonl_path}")

        if bool(job.get("is_probe", False)):
            ref_id = str(job["ref_job_id"])
            ref_job = job_by_id[ref_id]
            ref_jsonl = repo_root / str(ref_job["out_jsonl_rel"])
            ref_tum = repo_root / str(ref_job["out_tum_rel"])
            h_j_new = _sha256_file(jsonl_path)
            h_j_ref = _sha256_file(ref_jsonl)
            h_t_new = _sha256_file(tum_path)
            h_t_ref = _sha256_file(ref_tum)
            ok = (h_j_new == h_j_ref) and (h_t_new == h_t_ref)
            probe_checks.append(
                {
                    "probe_job_id": job_id,
                    "ref_job_id": ref_id,
                    "jsonl_sha256_match": h_j_new == h_j_ref,
                    "tum_sha256_match": h_t_new == h_t_ref,
                    "jsonl_sha256": h_j_new,
                    "tum_sha256": h_t_new,
                    "passed": ok,
                }
            )
            if not ok:
                invariant_failures.append(f"I8 probe mismatch: {job_id} vs {ref_id}")
            continue

        series = load_run_series(jsonl_path, gt_tum, max_dt_s=max_dt_s)
        t_start = None if job["attack_start_s"] is None else float(job["attack_start_s"])
        t_end = None if job["attack_end_s"] is None else float(job["attack_end_s"])
        row = evaluate_single_run(
            series,
            scenario=str(job["scenario"]),
            tier=str(job["tier"]),
            seed=int(job["seed"]),
            attack_start_s=t_start,
            attack_end_s=t_end,
            val_window=val_window,
            al_h_urban=al_h_urban,
            al_h_tight=al_h_tight,
            al_v_urban=al_v_urban,
            al_v_tight=al_v_tight,
            warm_up_s=warm_up_s,
        )
        row["job_id"] = job_id
        per_run_rows.append(row)
        if not bool(row["invariants_passed"]):
            invariant_failures.append(
                f"{job_id}: I3={row['i3_violations']} I4={row['i4_violations']} "
                f"I5={row['i5_violations']} NaN={row['nan_count']}"
            )

        v = series.variant
        if v in ARAIM_VARIANTS:
            if str(job["tier"]) == "tier1" and str(job["scenario"]) == "zero_attack":
                stanford_clean[v]["err_h"].append(series.err_h)
                stanford_clean[v]["hpl"].append(series.hpl)
                cal_acc[v]["err_enu"].append(series.err_enu)
                cal_acc[v]["hpl"].append(series.hpl)
                cal_acc[v]["vpl"].append(series.vpl)
                cal_acc[v]["pl_e"].append(series.pl_e)
                cal_acc[v]["pl_n"].append(series.pl_n)
                cal_acc[v]["pl_u"].append(series.pl_u)
            if str(job["tier"]) == "tier2" and t_start is not None and t_end is not None:
                stanford_atk_t2[v]["err_h"].append(series.err_h)
                stanford_atk_t2[v]["hpl"].append(series.hpl)
                sc_name_j = str(job["scenario"])
                sc_bucket = stanford_by_sc.setdefault(sc_name_j, {}).setdefault(
                    v, {"err_h": [], "hpl": []}
                )
                sc_bucket["err_h"].append(series.err_h)
                sc_bucket["hpl"].append(series.hpl)
                # Label epochs post-warmup: 1 inside injected attack window, 0 outside.
                mask_eval = series.t_rel >= warm_up_s
                labels = (series.t_rel[mask_eval] >= t_start) & (series.t_rel[mask_eval] <= t_end)
                roc_acc[v]["ss"].append(series.max_ss_ratio[mask_eval])
                roc_acc[v]["chi2"].append(series.chi2_stat[mask_eval])
                roc_acc[v]["labels"].append(labels)

    tier1_rows = [r for r in per_run_rows if r["tier"] == "tier1"]
    tier2_rows = [r for r in per_run_rows if r["tier"] == "tier2"]
    tier3_rows = [r for r in per_run_rows if r["tier"] == "tier3"]

    agg_metrics = [
        "ate_h_rmse_m",
        "ate_h_median_m",
        "ate_v_rmse_m",
        "val_ate_h_rmse_m",
        "atk_ate_h_rmse_m",
        "rpe_1s_h_rmse_m",
        "rpe_10s_h_rmse_m",
        "med_hpl_m",
        "med_vpl_m",
        "cov_h_full",
        "cov_v_full",
        "cov_h_val",
        "cov_v_val",
        "cov_h_atk",
        "cov_v_atk",
        "cov_h_full_n_eff",
        "st_u_avail",
        "st_u_hmi",
        "st_t_hmi",
        "detection_delay_s",
        "pre_attack_far",
        "attack_tpr",
        "nll_h_gaussian",
        "nll_v_gaussian",
        "ece_h",
        "ece_v",
    ]
    tier2_agg = aggregate_seed_metrics(tier2_rows, ["scenario", "variant"], agg_metrics)

    w_all = write_summary_tables(per_run_rows, out_dir, "all_runs")
    w_t1 = write_summary_tables(tier1_rows, out_dir, "summary_tier1")
    w_t2 = write_summary_tables(tier2_agg, out_dir, "summary_tier2_20seed")
    w_t3 = write_summary_tables(tier3_rows, out_dir, "summary_tier3_failure_modes")

    roc_cal_payload: dict[str, Any] = {
        "al_h_urban_m": al_h_urban,
        "al_h_tight_m": al_h_tight,
        "roc": {},
        "calibration_clean": {},
        "stanford_pooled_clean": {},
        "stanford_pooled_tier2_attacked": {},
        "stanford_pooled_by_scenario": {},
    }
    for sc_name_j, var_map in sorted(stanford_by_sc.items()):
        roc_cal_payload["stanford_pooled_by_scenario"][sc_name_j] = {
            vv: _pool_stanford_summary(d["err_h"], d["hpl"], al_h_urban, al_h_tight)
            for vv, d in sorted(var_map.items())
            if d["err_h"]
        }
    for v in sorted(ARAIM_VARIANTS):
        if roc_acc[v]["labels"]:
            ss_all = np.concatenate(roc_acc[v]["ss"])
            chi2_all = np.concatenate(roc_acc[v]["chi2"])
            lbl_all = np.concatenate(roc_acc[v]["labels"])
            roc_cal_payload["roc"][v] = {
                "max_ss_ratio": compute_roc_auc(ss_all, lbl_all),
                "chi2_stat": compute_roc_auc(chi2_all, lbl_all),
            }
        if cal_acc[v]["err_enu"]:
            roc_cal_payload["calibration_clean"][v] = compute_trajectory_calibration(
                np.vstack(cal_acc[v]["err_enu"]),
                np.concatenate(cal_acc[v]["hpl"]),
                np.concatenate(cal_acc[v]["vpl"]),
                np.concatenate(cal_acc[v]["pl_e"]),
                np.concatenate(cal_acc[v]["pl_n"]),
                np.concatenate(cal_acc[v]["pl_u"]),
            )
        if stanford_clean[v]["err_h"]:
            roc_cal_payload["stanford_pooled_clean"][v] = _pool_stanford_summary(
                stanford_clean[v]["err_h"], stanford_clean[v]["hpl"], al_h_urban, al_h_tight
            )
        if stanford_atk_t2[v]["err_h"]:
            roc_cal_payload["stanford_pooled_tier2_attacked"][v] = _pool_stanford_summary(
                stanford_atk_t2[v]["err_h"], stanford_atk_t2[v]["hpl"], al_h_urban, al_h_tight
            )

    roc_cal_path = out_dir / "roc_calibration.json"
    roc_cal_path.write_text(json.dumps(roc_cal_payload, indent=2), encoding="utf-8")

    # Track summary artifacts and key config inputs for I8 manifest.
    for info in (w_all, w_t1, w_t2, w_t3):
        tracked_outputs.append(Path(str(info["csv"])))
        tracked_outputs.append(Path(str(info["json"])))
    tracked_outputs.append(roc_cal_path)

    manifest_meta = {
        "benchmark": str(cfg["name"]),
        "n_jobs_total": len(jobs),
        "n_runs_evaluated": len(per_run_rows),
        "n_probes": len(probe_checks),
        "probes": probe_checks,
        "all_invariants_passed": len(invariant_failures) == 0,
        "invariant_failures": invariant_failures,
        "parquet_written": bool(w_all["parquet_written"]),
        "parquet_note": w_all["parquet_note"],
    }
    manifest_path = write_i8_manifest(out_dir, manifest_meta, tracked_outputs)

    if cleanup_traces and len(invariant_failures) == 0:
        traces_dir = out_dir / "traces"
        if traces_dir.exists():
            shutil.rmtree(traces_dir)
            print(f"[m06 evaluate] cleaned up intermediate traces in {traces_dir}")

    print(
        f"[m06 evaluate] evaluated {len(per_run_rows)} runs + {len(probe_checks)} I8 probes; "
        f"all_invariants_passed={len(invariant_failures) == 0}; manifest={manifest_path}"
    )
    if invariant_failures:
        for msg in invariant_failures:
            print(f"  INVARIANT FAILURE: {msg}", file=sys.stderr)
        raise RuntimeError(f"{len(invariant_failures)} invariant check(s) failed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M06 headless benchmark pipeline.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/m06_benchmark.yaml"),
        help="Path to M06 benchmark YAML config.",
    )
    parser.add_argument(
        "--stage",
        choices=("prepare", "execute", "evaluate", "all"),
        default="all",
        help="Pipeline stage to run.",
    )
    parser.add_argument("--workers", type=int, default=16, help="Parallel worker count.")
    parser.add_argument("--shard-index", type=int, default=0, help="Slurm shard index.")
    parser.add_argument("--num-shards", type=int, default=1, help="Total Slurm shards.")
    parser.add_argument("--force", action="store_true", help="Re-run completed outputs.")
    parser.add_argument(
        "--cleanup-traces",
        action="store_true",
        help="Delete intermediate perturbed CSV traces after passing evaluation.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    config_path = args.config if args.config.is_absolute() else repo_root / args.config

    if args.stage == "prepare":
        stage_prepare(config_path, repo_root, workers=args.workers)
    elif args.stage == "execute":
        cfg_text = config_path.read_text(encoding="utf-8")
        out_dir_rel = "runs/m06_bench"
        for line in cfg_text.splitlines():
            if line.strip().startswith("output_dir:"):
                out_dir_rel = line.split(":", 1)[1].strip().strip('"').strip("'")
                break
        jobs_path = repo_root / out_dir_rel / "jobs.jsonl"
        stage_execute(
            jobs_path,
            repo_root,
            workers=args.workers,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            force=args.force,
        )
    elif args.stage == "evaluate":
        stage_evaluate(config_path, repo_root, cleanup_traces=args.cleanup_traces)
    else:
        jobs_path = stage_prepare(config_path, repo_root, workers=args.workers)
        stage_execute(
            jobs_path,
            repo_root,
            workers=args.workers,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            force=args.force,
        )
        stage_evaluate(config_path, repo_root, cleanup_traces=args.cleanup_traces)


if __name__ == "__main__":
    main()
