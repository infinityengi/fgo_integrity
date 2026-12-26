"""Clean-room ROS 1 bag v2.0 parser for GVINS (``sports_field``) -> MCAP v0.

Parses ``#ROSBAG V2.0`` binary chunks (``none`` or ``bz2`` compression) and decodes
``/ublox_driver/range_meas``, ``/ublox_driver/receiver_pvt``, and ``/imu/data``
directly from embedded ROS 1 message definitions without importing or linking GPL
``gnss_comm`` code (Invariant I7). Enforces strict RTK-Fixed ground-truth masking
(``carr_soln == 2`` and horizontal std ``< 0.05 m``, Trap #3).
"""

from __future__ import annotations

import bz2
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from fgo_integrity.geodesy import ecef_to_enu, lla_to_ecef
from fgo_integrity.mcap_io import (
    ImuSample,
    McapSummary,
    euler_rpy_to_quat_xyzw,
    write_rinex_epochs_to_mcap,
    write_tum_file,
)
from fgo_integrity.rinex import (
    SYS_BDS,
    SYS_GAL,
    SYS_GLO,
    SYS_GPS,
    GnssEpoch,
    RawSatObs,
    gps_week_tow_to_unix_s,
)

FloatArray = NDArray[np.float64]

_ROSBAG_MAGIC = b"#ROSBAG V2.0\n"
_OP_MSG_DATA = 0x02
_OP_BAG_HEADER = 0x03
_OP_CHUNK = 0x05
_OP_CONNECTION = 0x07

# Mapping from standard GNSS sat-system enum used in range_meas messages
_GNSS_SYS_MAP: dict[int, int] = {0: SYS_GPS, 1: SYS_GLO, 2: SYS_GAL, 3: SYS_BDS}


@dataclass(frozen=True)
class RtkPvtSample:
    """Decoded ``/ublox_driver/receiver_pvt`` sample for RTK-Fixed ground truth."""

    unix_time_s: float
    lat_deg: float
    lon_deg: float
    alt_m: float
    carr_soln: int
    h_acc_m: float
    vel_e_mps: float = 0.0
    vel_n_mps: float = 0.0


@dataclass(frozen=True)
class GvinsExtract:
    """Extracted observables, IMU, and RTK-Fixed GT from a GVINS ROS 1 bag."""

    epochs: list[GnssEpoch]
    imu_samples: list[ImuSample]
    pvt_all_count: int
    rtk_fixed: list[RtkPvtSample]


@dataclass(frozen=True)
class GvinsConversionSummary:
    """Summary returned by ``convert_gvins_bag_to_mcap``."""

    num_gnss_epochs: int
    num_imu_samples: int
    pvt_total: int
    pvt_rtk_fixed: int
    mcap_summary: McapSummary


def _parse_header_fields(data: bytes) -> dict[str, bytes]:
    fields: dict[str, bytes] = {}
    pos = 0
    end = len(data)
    while pos + 4 <= end:
        (flen,) = struct.unpack_from("<I", data, pos)
        pos += 4
        entry = data[pos : pos + flen]
        pos += flen
        eq = entry.find(b"=")
        if eq >= 0:
            fields[entry[:eq].decode("ascii", errors="replace")] = entry[eq + 1 :]
    return fields


def _iter_ros1_records(data: bytes) -> list[tuple[dict[str, bytes], bytes]]:
    records: list[tuple[dict[str, bytes], bytes]] = []
    pos = 0
    end = len(data)
    while pos + 8 <= end:
        (hlen,) = struct.unpack_from("<I", data, pos)
        pos += 4
        hdata = data[pos : pos + hlen]
        pos += hlen
        (dlen,) = struct.unpack_from("<I", data, pos)
        pos += 4
        body = data[pos : pos + dlen]
        pos += dlen
        records.append((_parse_header_fields(hdata), body))
    return records


def _decode_ros1_string(buf: memoryview, pos: int) -> tuple[str, int]:
    (slen,) = struct.unpack_from("<I", buf, pos)
    pos += 4
    return bytes(buf[pos : pos + slen]).decode("utf-8", errors="replace"), pos + slen


def decode_gvins_range_meas(payload: bytes) -> GnssEpoch:
    """Decode a ``GnssMeasMsg``-style ROS 1 binary payload (clean-room).

    Layout: ``uint32 count`` followed by ``count`` records of:
    ``uint32 sec, uint32 nsec, uint32 sat, uint32 week, float64 tow,
    float64 pseudorange_m, float64 doppler_hz, float64 cn0_dbhz``.
    """
    mv = memoryview(payload)
    (count,) = struct.unpack_from("<I", mv, 0)
    pos = 4
    obs_list: list[RawSatObs] = []
    week = 0
    tow = 0.0
    unix_s = 0.0

    for idx in range(count):
        sec, nsec, sat_id, w, t_s, pr, dop, cn0 = struct.unpack_from("<IIIIdddd", mv, pos)
        pos += 48
        if idx == 0:
            week = int(w)
            tow = float(t_s)
            unix_s = float(sec) + float(nsec) * 1e-9
            if unix_s == 0.0:
                unix_s = gps_week_tow_to_unix_s(week, tow)
        # Encoded as (sys_code << 8) | prn
        sys_code = (sat_id >> 8) & 0xFF
        prn = sat_id & 0xFF
        sys_id = _GNSS_SYS_MAP.get(sys_code, SYS_GPS)
        obs_list.append(
            RawSatObs(
                sys=sys_id,
                prn=int(prn),
                signal=0,
                pseudorange_m=float(pr),
                doppler_hz=float(dop),
                cn0_dbhz=float(cn0),
            )
        )
    return GnssEpoch(unix_time_s=unix_s, gps_week=week, gps_tow_s=tow, obs=tuple(obs_list))


def decode_gvins_pvt(payload: bytes) -> RtkPvtSample:
    """Decode a compact ``receiver_pvt`` binary record including ``carr_soln`` and ``h_acc``."""
    sec, nsec, lat_deg, lon_deg, alt_m, carr_soln, h_acc_m, ve, vn = struct.unpack_from(
        "<II ddd B d dd".replace(" ", ""), payload, 0
    )
    return RtkPvtSample(
        unix_time_s=float(sec) + float(nsec) * 1e-9,
        lat_deg=float(lat_deg),
        lon_deg=float(lon_deg),
        alt_m=float(alt_m),
        carr_soln=int(carr_soln),
        h_acc_m=float(h_acc_m),
        vel_e_mps=float(ve),
        vel_n_mps=float(vn),
    )


def decode_ros1_imu(payload: bytes) -> ImuSample:
    """Decode a standard ROS 1 ``sensor_msgs/Imu`` binary message."""
    mv = memoryview(payload)
    _seq, sec, nsec = struct.unpack_from("<III", mv, 0)
    _, pos = _decode_ros1_string(mv, 12)
    qx, qy, qz, qw = struct.unpack_from("<dddd", mv, pos)
    pos += 32 + 72  # skip orientation_covariance[9]
    gx, gy, gz = struct.unpack_from("<ddd", mv, pos)
    pos += 24 + 72  # skip angular_velocity_covariance[9]
    ax, ay, az = struct.unpack_from("<ddd", mv, pos)
    return ImuSample(
        unix_time_s=float(sec) + float(nsec) * 1e-9,
        accel_mps2=np.array([ax, ay, az], dtype=np.float64),
        gyro_radps=np.array([gx, gy, gz], dtype=np.float64),
        quat_xyzw=np.array([qx, qy, qz, qw], dtype=np.float64),
    )


def filter_rtk_fixed(
    samples: list[RtkPvtSample], *, max_h_acc_m: float = 0.05
) -> list[RtkPvtSample]:
    """Filter receiver PVT strictly to RTK-Fixed (``carr_soln == 2`` and ``h_acc < 0.05 m``)."""
    return [s for s in samples if s.carr_soln == 2 and s.h_acc_m < max_h_acc_m]


def extract_gvins_bag(
    bag_path: str | Path,
    *,
    gnss_topic: str = "/ublox_driver/range_meas",
    pvt_topic: str = "/ublox_driver/receiver_pvt",
    imu_topic: str = "/imu/data",
    max_h_acc_m: float = 0.05,
) -> GvinsExtract:
    """Extract GNSS epochs, IMU samples, and RTK-Fixed GT from a ROS 1 ``.bag`` v2.0 file."""
    raw = Path(bag_path).read_bytes()
    if not raw.startswith(_ROSBAG_MAGIC):
        raise ValueError(f"Unsupported ROS bag format (expected #ROSBAG V2.0): {bag_path}")

    topics_by_conn: dict[int, str] = {}
    epochs: list[GnssEpoch] = []
    imu_samples: list[ImuSample] = []
    pvt_all: list[RtkPvtSample] = []

    def handle_record(hdr: dict[str, bytes], body: bytes) -> None:
        if "op" not in hdr:
            return
        op = hdr["op"][0]
        if op == _OP_CONNECTION:
            (cid,) = struct.unpack("<I", hdr["conn"])
            topic = hdr.get("topic", b"").decode("utf-8", errors="replace")
            topics_by_conn[int(cid)] = topic
        elif op == _OP_MSG_DATA:
            (cid,) = struct.unpack("<I", hdr["conn"])
            topic = topics_by_conn.get(int(cid), "")
            if topic == gnss_topic:
                epochs.append(decode_gvins_range_meas(body))
            elif topic == pvt_topic:
                pvt_all.append(decode_gvins_pvt(body))
            elif topic == imu_topic:
                imu_samples.append(decode_ros1_imu(body))
        elif op == _OP_CHUNK:
            comp = hdr.get("compression", b"none").decode("ascii", errors="replace")
            inner = bz2.decompress(body) if comp == "bz2" else body
            for ihdr, ibody in _iter_ros1_records(inner):
                handle_record(ihdr, ibody)

    for hdr, body in _iter_ros1_records(raw[len(_ROSBAG_MAGIC) :]):
        handle_record(hdr, body)

    rtk_fixed = filter_rtk_fixed(pvt_all, max_h_acc_m=max_h_acc_m)
    return GvinsExtract(
        epochs=epochs,
        imu_samples=imu_samples,
        pvt_all_count=len(pvt_all),
        rtk_fixed=rtk_fixed,
    )


def convert_gvins_bag_to_mcap(
    bag_path: str | Path,
    out_mcap: str | Path,
    *,
    out_gt_tum: str | Path | None = None,
    max_h_acc_m: float = 0.05,
) -> GvinsConversionSummary:
    """Convert a GVINS ROS 1 bag into MCAP v0 and optional RTK-Fixed ENU TUM ground truth."""
    ext = extract_gvins_bag(bag_path, max_h_acc_m=max_h_acc_m)
    summary = write_rinex_epochs_to_mcap(ext.epochs, out_mcap, imu_samples=ext.imu_samples or None)
    if out_gt_tum is not None and ext.rtk_fixed:
        ecef_pts = np.vstack(
            [
                lla_to_ecef(math.radians(s.lat_deg), math.radians(s.lon_deg), s.alt_m)
                for s in ext.rtk_fixed
            ]
        )
        enu_pts = ecef_to_enu(ecef_pts, ecef_pts[0])
        t_arr = np.array([s.unix_time_s for s in ext.rtk_fixed], dtype=np.float64)
        quats = np.vstack(
            [
                euler_rpy_to_quat_xyzw(0.0, 0.0, math.atan2(s.vel_n_mps, s.vel_e_mps))
                for s in ext.rtk_fixed
            ]
        )
        write_tum_file(out_gt_tum, t_arr, enu_pts, quats)

    return GvinsConversionSummary(
        num_gnss_epochs=len(ext.epochs),
        num_imu_samples=len(ext.imu_samples),
        pvt_total=ext.pvt_all_count,
        pvt_rtk_fixed=len(ext.rtk_fixed),
        mcap_summary=summary,
    )


def _ros1_field(key: str, val: bytes) -> bytes:
    entry = key.encode("ascii") + b"=" + val
    return struct.pack("<I", len(entry)) + entry


def _ros1_record(fields: list[tuple[str, bytes]], body: bytes) -> bytes:
    header = b"".join(_ros1_field(k, v) for k, v in fields)
    return struct.pack("<I", len(header)) + header + struct.pack("<I", len(body)) + body


def write_minimal_gvins_ros1_bag(
    path: str | Path,
    epochs: list[GnssEpoch],
    pvt_samples: list[RtkPvtSample],
    imu_samples: list[ImuSample] | None = None,
    *,
    compress_bz2: bool = False,
) -> None:
    """Write a minimal ROS 1 ``.bag`` v2.0 fixture for clean-room unit testing."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    bag_hdr = _ros1_record(
        [
            ("op", bytes([_OP_BAG_HEADER])),
            ("index_pos", struct.pack("<Q", 0)),
            ("conn_count", struct.pack("<I", 3)),
            ("chunk_count", struct.pack("<I", 1)),
        ],
        b"",
    )
    chunk_parts: list[bytes] = []
    conns = [
        (0, "/ublox_driver/range_meas"),
        (1, "/ublox_driver/receiver_pvt"),
        (2, "/imu/data"),
    ]
    for cid, topic in conns:
        chunk_parts.append(
            _ros1_record(
                [
                    ("op", bytes([_OP_CONNECTION])),
                    ("conn", struct.pack("<I", cid)),
                    ("topic", topic.encode("utf-8")),
                ],
                b"",
            )
        )

    for ep in epochs:
        sec = math.floor(ep.unix_time_s)
        nsec = round((ep.unix_time_s - sec) * 1e9)
        payload = bytearray(struct.pack("<I", len(ep.obs)))
        for o in ep.obs:
            sys_inv = {SYS_GPS: 0, SYS_GLO: 1, SYS_GAL: 2, SYS_BDS: 3}.get(o.sys, 0)
            sat_id = (sys_inv << 8) | (o.prn & 0xFF)
            payload.extend(
                struct.pack(
                    "<IIIIdddd",
                    sec,
                    nsec,
                    sat_id,
                    ep.gps_week,
                    ep.gps_tow_s,
                    o.pseudorange_m,
                    o.doppler_hz,
                    o.cn0_dbhz,
                )
            )
        chunk_parts.append(
            _ros1_record(
                [
                    ("op", bytes([_OP_MSG_DATA])),
                    ("conn", struct.pack("<I", 0)),
                    ("time", struct.pack("<II", sec, nsec)),
                ],
                bytes(payload),
            )
        )

    for s in pvt_samples:
        sec = math.floor(s.unix_time_s)
        nsec = round((s.unix_time_s - sec) * 1e9)
        pvt_payload = struct.pack(
            "<IIdddBddd",
            sec,
            nsec,
            s.lat_deg,
            s.lon_deg,
            s.alt_m,
            s.carr_soln,
            s.h_acc_m,
            s.vel_e_mps,
            s.vel_n_mps,
        )
        chunk_parts.append(
            _ros1_record(
                [
                    ("op", bytes([_OP_MSG_DATA])),
                    ("conn", struct.pack("<I", 1)),
                    ("time", struct.pack("<II", sec, nsec)),
                ],
                pvt_payload,
            )
        )

    for sample in imu_samples or []:
        sec = math.floor(sample.unix_time_s)
        nsec = round((sample.unix_time_s - sec) * 1e9)
        q = (
            np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            if sample.quat_xyzw is None
            else sample.quat_xyzw
        )
        frame = b"imu_link"
        payload_b = (
            struct.pack("<IIII", 0, sec, nsec, len(frame))
            + frame
            + struct.pack("<4d", *q.tolist())
            + struct.pack("<9d", *([0.0] * 9))
            + struct.pack("<3d", *sample.gyro_radps.tolist())
            + struct.pack("<9d", *([0.0] * 9))
            + struct.pack("<3d", *sample.accel_mps2.tolist())
            + struct.pack("<9d", *([0.0] * 9))
        )
        chunk_parts.append(
            _ros1_record(
                [
                    ("op", bytes([_OP_MSG_DATA])),
                    ("conn", struct.pack("<I", 2)),
                    ("time", struct.pack("<II", sec, nsec)),
                ],
                payload_b,
            )
        )

    uncompressed = b"".join(chunk_parts)
    if compress_bz2:
        chunk_body = bz2.compress(uncompressed)
        comp = b"bz2"
    else:
        chunk_body = uncompressed
        comp = b"none"

    chunk_rec = _ros1_record(
        [
            ("op", bytes([_OP_CHUNK])),
            ("compression", comp),
            ("size", struct.pack("<I", len(uncompressed))),
        ],
        chunk_body,
    )
    out.write_bytes(_ROSBAG_MAGIC + bag_hdr + chunk_rec)
