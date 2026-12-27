#!/usr/bin/env python3
"""Clean-room Velodyne HDL-32E 10 Hz chained ICP + Hessian lambda_min extractor.

Reads uncompressed ``#ROSBAG V2.0`` chunks via a single sequential ``CHUNK_INFO``
index read (fast over WSL2 ``/mnt/c/`` 9P), skipping camera records completely.
Chains consecutive 10 Hz scans with Huber point-to-plane Gauss-Newton ICP and
constant-velocity warm start so high-speed segments (12 m/s) stay inside the
correspondence basin, rotates deltas into the Xsens ``+Y Forward`` body frame
using the empirically verified inverse of ``extrinsic.yaml`` (``R_b_l = R_z(-90°)``),
and interleaves ``LIDAR,t,tx,ty,tz,qx,qy,qz,qw,lambda_min,sigma_t,sigma_r`` rows.

Apache-2.0 clean-room implementation (zero GPL/PCL/KISS-ICP dependencies, I7).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path
from typing import BinaryIO

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

# UrbanNav-HK-Data20190428 extrinsic.yaml matrix maps body->LiDAR (R_z(+90°)),
# so R_b_l = R_z(-90°); verified against reference.csv GT over moving turns.
DEFAULT_R_B_L = np.array(
    [[2.67949e-08, 1.0, 0.0], [-1.0, 2.67949e-08, 0.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
DEFAULT_T_B_L = np.array([0.0, 0.0, -0.28], dtype=np.float64)


def _parse_fields(data: bytes | memoryview) -> dict[str, bytes]:
    fields: dict[str, bytes] = {}
    pos = 0
    end = len(data)
    while pos + 4 <= end:
        (flen,) = struct.unpack_from("<I", data, pos)
        pos += 4
        entry = bytes(data[pos : pos + flen])
        pos += flen
        eq = entry.find(b"=")
        if eq >= 0:
            fields[entry[:eq].decode("ascii", errors="replace")] = entry[eq + 1 :]
    return fields


def _read_chunk_index(fh: BinaryIO) -> tuple[dict[int, str], list[tuple[int, float, set[int]]]]:
    if fh.read(13) != b"#ROSBAG V2.0\n":
        raise ValueError("Unsupported rosbag magic (expected #ROSBAG V2.0)")
    bf = _parse_fields(fh.read(struct.unpack("<I", fh.read(4))[0]))
    fh.read(struct.unpack("<I", fh.read(4))[0])
    idx_pos = struct.unpack("<Q", bf["index_pos"])[0]
    conn_cnt = struct.unpack("<I", bf["conn_count"])[0]
    chunk_cnt = struct.unpack("<I", bf["chunk_count"])[0]

    fh.seek(idx_pos)
    tail = memoryview(fh.read())
    pos = 0
    conns: dict[int, str] = {}
    for _ in range(conn_cnt):
        (rhl,) = struct.unpack_from("<I", tail, pos)
        pos += 4
        rh = _parse_fields(tail[pos : pos + rhl])
        pos += rhl
        (rdl,) = struct.unpack_from("<I", tail, pos)
        pos += 4 + rdl
        conns[struct.unpack("<I", rh["conn"])[0]] = rh["topic"].decode("ascii", errors="replace")

    chunks: list[tuple[int, float, set[int]]] = []
    for _ in range(chunk_cnt):
        (rhl,) = struct.unpack_from("<I", tail, pos)
        pos += 4
        rh = _parse_fields(tail[pos : pos + rhl])
        pos += rhl
        (rdl,) = struct.unpack_from("<I", tail, pos)
        pos += 4
        rd = tail[pos : pos + rdl]
        pos += rdl
        if rh.get("op") != b"\x06":
            continue
        cpos = struct.unpack("<Q", rh["chunk_pos"])[0]
        sec, nsec = struct.unpack("<II", rh["start_time"])
        ccnt = struct.unpack("<I", rh["count"])[0]
        cids = {struct.unpack_from("<II", rd, 8 * i)[0] for i in range(ccnt)}
        chunks.append((cpos, sec + nsec * 1e-9, cids))
    return conns, chunks


def _decode_pc2_xyz(md: bytes) -> tuple[float, np.ndarray]:
    sec, nsec = struct.unpack_from("<II", md, 4)
    pos = 12
    pos += 4 + struct.unpack_from("<I", md, pos)[0]
    ht, wd, nf = struct.unpack_from("<III", md, pos)
    pos += 12
    offsets: dict[str, int] = {}
    for _ in range(nf):
        nl = struct.unpack_from("<I", md, pos)[0]
        pos += 4
        nm = md[pos : pos + nl].decode("ascii", errors="replace")
        pos += nl
        off, _dt, _cnt = struct.unpack_from("<IBI", md, pos)
        pos += 9
        offsets[nm] = off
    _big, pstep, _rstep = struct.unpack_from("<BII", md, pos)
    pos += 9
    dlen = struct.unpack_from("<I", md, pos)[0]
    pos += 4
    raw = np.frombuffer(md, dtype=np.uint8, count=min(dlen, ht * wd * pstep), offset=pos).reshape(
        -1, pstep
    )
    xyz = np.empty((raw.shape[0], 3), dtype=np.float64)
    for k, ax in enumerate(("x", "y", "z")):
        o = offsets[ax]
        xyz[:, k] = np.frombuffer(raw[:, o : o + 4].tobytes(), dtype="<f4")
    return sec + nsec * 1e-9, xyz


def _read_pc2_at_chunk(fh: BinaryIO, cpos: int, target_cid: int) -> tuple[float, np.ndarray] | None:
    fh.seek(cpos)
    ch = _parse_fields(fh.read(struct.unpack("<I", fh.read(4))[0]))
    if ch.get("compression", b"none") != b"none":
        raise ValueError(f"Unsupported chunk compression: {ch.get('compression')!r}")
    buf = memoryview(fh.read(struct.unpack("<I", fh.read(4))[0]))
    pos, end = 0, len(buf)
    while pos + 8 <= end:
        (mhl,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        mh = _parse_fields(buf[pos : pos + mhl])
        pos += mhl
        (mdl,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        if mh.get("op") == b"\x02" and struct.unpack("<I", mh["conn"])[0] == target_cid:
            return _decode_pc2_xyz(bytes(buf[pos : pos + mdl]))
        pos += mdl
    return None


def _downsample_and_normals(
    xyz: np.ndarray, voxel_m: float = 0.5, max_pts: int = 2500
) -> tuple[np.ndarray, np.ndarray]:
    pts = xyz[np.isfinite(xyz).all(axis=1)]
    rng = np.linalg.norm(pts, axis=1)
    pts = pts[(rng >= 2.0) & (rng <= 60.0) & (pts[:, 2] >= -2.0) & (pts[:, 2] <= 25.0)]
    if pts.shape[0] < 200:
        return np.empty((0, 3)), np.empty((0, 3))
    keys = np.floor(pts / voxel_m).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    pts = pts[idx]
    if pts.shape[0] > max_pts:
        pts = pts[np.linspace(0, pts.shape[0] - 1, max_pts, dtype=np.int64)]
    tree = cKDTree(pts)
    _, nn = tree.query(pts, k=10)
    nbrs = pts[nn]
    centered = nbrs - nbrs.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", centered, centered) / 10.0
    evals, evecs = np.linalg.eigh(cov)
    planar = evals[:, 0] < 0.08 * np.maximum(evals[:, 2], 1e-6)
    return pts[planar], evecs[planar, :, 0]


def _icp_point_to_plane(
    src: np.ndarray,
    dst: np.ndarray,
    dst_n: np.ndarray,
    *,
    init_r: np.ndarray | None = None,
    init_t: np.ndarray | None = None,
    max_iter: int = 10,
    max_dist_m: float = 1.2,
    huber_m: float = 0.4,
) -> tuple[np.ndarray, np.ndarray, float, float, int]:
    """Return ``(R_dst_src, t_dst_src, lambda_min_H_t, rmse_m, n_inliers)``."""
    tree = cKDTree(dst)
    r_mat = np.eye(3) if init_r is None else init_r.copy()
    t_vec = np.zeros(3) if init_t is None else init_t.copy()
    lam_min, rmse, n_inl = 0.0, math.inf, 0
    for _ in range(max_iter):
        sp = src @ r_mat.T + t_vec
        dists, idx = tree.query(sp, distance_upper_bound=max_dist_m)
        ok = np.isfinite(dists)
        if int(ok.sum()) < 30:
            break
        p, q, n = sp[ok], dst[idx[ok]], dst_n[idx[ok]]
        res = np.sum((p - q) * n, axis=1)
        w = np.where(np.abs(res) <= huber_m, 1.0, huber_m / np.maximum(np.abs(res), 1e-9))
        j_mat = np.hstack([np.cross(p, n), n])
        jw = j_mat * w[:, None]
        try:
            dx = -np.linalg.solve(jw.T @ j_mat + 1e-6 * np.eye(6), jw.T @ res)
        except np.linalg.LinAlgError:
            break
        dr = Rotation.from_rotvec(dx[:3]).as_matrix()
        r_mat = dr @ r_mat
        t_vec = dr @ t_vec + dx[3:]
        lam_min = float(np.linalg.eigvalsh((n * w[:, None]).T @ n)[0])
        rmse = float(np.sqrt(np.mean(res * res)))
        n_inl = int(ok.sum())
        if float(np.linalg.norm(dx)) < 1e-4:
            break
    return r_mat, t_vec, lam_min, rmse, n_inl


def _to_body_delta(r_l0_l1: np.ndarray, t_l0_l1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t_bl = np.eye(4)
    t_bl[:3, :3], t_bl[:3, 3] = DEFAULT_R_B_L, DEFAULT_T_B_L
    t_dl = np.eye(4)
    t_dl[:3, :3], t_dl[:3, 3] = r_l0_l1, t_l0_l1
    t_db = t_bl @ t_dl @ np.linalg.inv(t_bl)
    return t_db[:3, 3], Rotation.from_matrix(t_db[:3, :3]).as_quat()


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 10 Hz chained Velodyne ICP LIDAR rows.")
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--trace-in", type=Path, required=True)
    parser.add_argument("--trace-out", type=Path, required=True)
    parser.add_argument("--trace-degen-out", type=Path, default=None)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--bag-to-trace-offset-s", type=float, default=0.0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--degen-window-s", type=float, nargs=2, default=None)
    parser.add_argument("--degen-bias-mps", type=float, default=8.0)
    parser.add_argument("--sigma-trans-m", type=float, default=0.20)
    parser.add_argument("--sigma-rot-rad", type=float, default=0.025)
    parser.add_argument("--max-epochs", type=int, default=0)
    args = parser.parse_args()

    raw_lines = args.trace_in.read_text(encoding="utf-8").splitlines()
    obs_ts: list[tuple[str, float]] = []
    seen: set[str] = set()
    for line in raw_lines:
        if line.startswith("OBS,"):
            ts_s = line.split(",")[1]
            if ts_s not in seen:
                seen.add(ts_s)
                obs_ts.append((ts_s, float(ts_s)))
    if args.max_epochs > 0:
        obs_ts = obs_ts[: args.max_epochs]
    t0, t_end = obs_ts[0][1], obs_ts[-1][1]

    lidar_rows: dict[str, tuple[str, str]] = {}
    lams: list[float] = []
    rmses: list[float] = []
    inliers: list[int] = []

    with args.bag.open("rb") as fh:
        t_start = time.monotonic()
        conns, chunks = _read_chunk_index(fh)
        vel_cid = next(cid for cid, t in conns.items() if t == "/velodyne_points")
        vel_chunks = [
            (p, t + args.bag_to_trace_offset_s)
            for p, t, cs in chunks
            if vel_cid in cs and (t0 - 0.5) <= (t + args.bag_to_trace_offset_s) <= (t_end + 0.5)
        ][:: max(1, args.stride)]
        print(
            f"Selected {len(vel_chunks)} /velodyne_points chunks (stride={args.stride}) "
            f"in {time.monotonic() - t_start:.2f}s",
            flush=True,
        )

        # Accumulate 10 Hz transforms between consecutive OBS epochs.
        ep_idx = 0
        t_ep = np.eye(4)
        ep_lams: list[float] = []
        ep_rmses: list[float] = []
        ep_inls: list[int] = []
        prev_scan: tuple[np.ndarray, np.ndarray] | None = None
        prev_r, prev_t = np.eye(3), np.zeros(3)
        prev_obs_t: float | None = None

        for ci, (cpos, _ct) in enumerate(vel_chunks):
            if ci > 0 and (ci % 500 == 0 or ci == len(vel_chunks) - 1):
                print(
                    f"[{ci}/{len(vel_chunks)}] epochs={len(lidar_rows)} "
                    f"elapsed={time.monotonic() - t_start:.1f}s",
                    flush=True,
                )
            res = _read_pc2_at_chunk(fh, cpos, vel_cid)
            if res is None:
                continue
            t_scan = res[0] + args.bag_to_trace_offset_s
            pts, nrms = _downsample_and_normals(res[1])
            if pts.shape[0] < 100:
                prev_scan = None
                continue
            if prev_scan is not None:
                r_s, t_s, lam, rmse, n_inl = _icp_point_to_plane(
                    pts, prev_scan[0], prev_scan[1], init_r=prev_r, init_t=prev_t
                )
                if n_inl >= 50 and math.isfinite(rmse) and rmse < 1.0:
                    dt_m = np.eye(4)
                    dt_m[:3, :3], dt_m[:3, 3] = r_s, t_s
                    t_ep = t_ep @ dt_m
                    ep_lams.append(lam)
                    ep_rmses.append(rmse)
                    ep_inls.append(n_inl)
                    prev_r, prev_t = r_s, t_s
                else:
                    prev_r, prev_t = np.eye(3), np.zeros(3)
            prev_scan = (pts, nrms)

            while ep_idx < len(obs_ts) and t_scan >= obs_ts[ep_idx][1] - 0.05:
                ts_str, t_obs = obs_ts[ep_idx]
                if prev_obs_t is not None and ep_lams:
                    db, dq = _to_body_delta(t_ep[:3, :3], t_ep[:3, 3])
                    lam_min = float(min(ep_lams))
                    med_rmse = float(np.median(ep_rmses))
                    med_inl = int(np.median(ep_inls))
                    clean_row = (
                        f"LIDAR,{ts_str},{db[0]:.6f},{db[1]:.6f},{db[2]:.6f},"
                        f"{dq[0]:.6f},{dq[1]:.6f},{dq[2]:.6f},{dq[3]:.6f},"
                        f"{lam_min:.3f},{args.sigma_trans_m:.6f},{args.sigma_rot_rad:.6f}"
                    )
                    degen_row = clean_row
                    t_rel = t_obs - t0
                    if args.degen_window_s and (
                        args.degen_window_s[0] <= t_rel <= args.degen_window_s[1]
                    ):
                        db_d = db.copy()
                        db_d[1] += args.degen_bias_mps * max(1e-3, t_obs - prev_obs_t)
                        degen_row = (
                            f"LIDAR,{ts_str},{db_d[0]:.6f},{db_d[1]:.6f},{db_d[2]:.6f},"
                            f"{dq[0]:.6f},{dq[1]:.6f},{dq[2]:.6f},{dq[3]:.6f},"
                            f"5.000,{args.sigma_trans_m:.6f},{args.sigma_rot_rad:.6f}"
                        )
                    lidar_rows[ts_str] = (clean_row, degen_row)
                    lams.append(lam_min)
                    rmses.append(med_rmse)
                    inliers.append(med_inl)
                t_ep = np.eye(4)
                ep_lams.clear()
                ep_rmses.clear()
                ep_inls.clear()
                prev_obs_t = t_obs
                ep_idx += 1

    def _write_interleaved(out_path: Path, use_degen: bool) -> int:
        out_lines: list[str] = []
        emitted: set[str] = set()
        for line in raw_lines:
            out_lines.append(line)
            if line.startswith("OBS,"):
                ts_str = line.split(",")[1]
                if ts_str in lidar_rows and ts_str not in emitted:
                    out_lines.append(lidar_rows[ts_str][1 if use_degen else 0])
                    emitted.add(ts_str)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        return len(emitted)

    n_clean = _write_interleaved(args.trace_out, False)
    n_degen = _write_interleaved(args.trace_degen_out, True) if args.trace_degen_out else 0
    la = np.asarray(lams, dtype=np.float64) if lams else np.array([0.0])
    ra = np.asarray(rmses, dtype=np.float64) if rmses else np.array([0.0])
    summary = {
        "n_obs_epochs": len(obs_ts),
        "n_lidar_deltas": n_clean,
        "n_degen_trace_deltas": n_degen,
        "stride": args.stride,
        "match_rate": round(n_clean / max(1, len(obs_ts) - 1), 4),
        "lambda_min_min": round(float(la.min()), 2),
        "lambda_min_p10": round(float(np.percentile(la, 10)), 2),
        "lambda_min_median": round(float(np.median(la)), 2),
        "lambda_min_max": round(float(la.max()), 2),
        "icp_rmse_median_m": round(float(np.median(ra)), 4),
        "icp_rmse_p95_m": round(float(np.percentile(ra, 95)), 4),
        "inliers_median": int(np.median(inliers)) if inliers else 0,
    }
    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
