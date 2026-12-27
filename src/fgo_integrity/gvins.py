"""Clean-room ROS 1 bag v2.0 parser for GVINS (``sports_field``) -> MCAP v0.

Parses ``#ROSBAG V2.0`` binary chunks (``none`` or ``bz2`` compression) and decodes
``/ublox_driver/range_meas``, ``/ublox_driver/receiver_pvt``, and ``/imu/data``
directly from embedded ROS 1 message definitions without importing or linking GPL
``gnss_comm`` code (Invariant I7). Enforces strict RTK-Fixed ground-truth masking
(``carr_soln == 2`` and horizontal std ``< 0.05 m``, Trap #3).
"""

from __future__ import annotations

import bz2
import ctypes
import math
import struct
from dataclasses import dataclass, field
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
    EphemerisRecord,
    GnssEpoch,
    RawSatObs,
    gps_week_tow_to_unix_s,
)

FloatArray = NDArray[np.float64]

_ROSBAG_MAGIC = b"#ROSBAG V2.0\n"
_OP_MSG_DATA = 0x02
_OP_BAG_HEADER = 0x03
_OP_CHUNK = 0x05
_OP_CHUNK_INFO = 0x06
_OP_CONNECTION = 0x07
_L1_FREQ_HZ = 1575.42e6
_SEC_PER_WEEK = 604800.0

# Mapping from standard GNSS sat-system enum used in range_meas messages
_GNSS_SYS_MAP: dict[int, int] = {0: SYS_GPS, 1: SYS_GLO, 2: SYS_GAL, 3: SYS_BDS}
_LZ4_LIB: ctypes.CDLL | None = None
_LZ4_CHECKED = False


def _get_lz4_lib() -> ctypes.CDLL:
    global _LZ4_LIB, _LZ4_CHECKED
    if not _LZ4_CHECKED:
        _LZ4_CHECKED = True
        try:
            lib = ctypes.CDLL("liblz4.so.1")
            lib.LZ4F_createDecompressionContext.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_uint,
            ]
            lib.LZ4F_createDecompressionContext.restype = ctypes.c_size_t
            lib.LZ4F_freeDecompressionContext.argtypes = [ctypes.c_void_p]
            lib.LZ4F_freeDecompressionContext.restype = ctypes.c_size_t
            lib.LZ4F_decompress.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_void_p,
            ]
            lib.LZ4F_decompress.restype = ctypes.c_size_t
            lib.LZ4F_isError.argtypes = [ctypes.c_size_t]
            lib.LZ4F_isError.restype = ctypes.c_uint
            _LZ4_LIB = lib
        except OSError:
            _LZ4_LIB = None
    if _LZ4_LIB is None:
        raise RuntimeError("LZ4-compressed rosbag chunk requires system liblz4.so.1.")
    return _LZ4_LIB


def _lz4_decompress(src: bytes, uncomp_size: int) -> bytes:
    """Decompress a ROS 1 LZ4-frame chunk using stdlib ``ctypes`` + ``liblz4.so.1``."""
    lib = _get_lz4_lib()
    dctx = ctypes.c_void_p()
    if lib.LZ4F_isError(lib.LZ4F_createDecompressionContext(ctypes.byref(dctx), 100)):
        raise RuntimeError("Failed to create LZ4F decompression context.")
    try:
        cap = max(1, uncomp_size)
        out = bytearray(cap)
        dst_buf = (ctypes.c_char * cap).from_buffer(out)
        src_buf = (ctypes.c_char * len(src)).from_buffer_copy(src)
        s_off = 0
        d_off = 0
        while s_off < len(src) and d_off < cap:
            dst_sz = ctypes.c_size_t(cap - d_off)
            src_sz = ctypes.c_size_t(len(src) - s_off)
            ret = lib.LZ4F_decompress(
                dctx,
                ctypes.addressof(dst_buf) + d_off,
                ctypes.byref(dst_sz),
                ctypes.addressof(src_buf) + s_off,
                ctypes.byref(src_sz),
                None,
            )
            if lib.LZ4F_isError(ret):
                raise RuntimeError(f"LZ4F decompression failed with error code {ret}.")
            d_off += int(dst_sz.value)
            s_off += int(src_sz.value)
            if ret == 0:
                break
        return bytes(out[:d_off])
    finally:
        lib.LZ4F_freeDecompressionContext(dctx)


def _decompress_chunk(comp: bytes, body: bytes, uncomp_size: int) -> bytes:
    if comp == b"bz2":
        return bz2.decompress(body)
    if comp == b"lz4":
        return _lz4_decompress(body, uncomp_size)
    if comp == b"none":
        return body
    raise ValueError(f"Unsupported rosbag chunk compression: {comp!r}")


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
    """Extracted observables, IMU, RTK-Fixed GT, and optional ephemerides."""

    epochs: list[GnssEpoch]
    imu_samples: list[ImuSample]
    pvt_all_count: int
    rtk_fixed: list[RtkPvtSample]
    ephemerides: list[EphemerisRecord] = field(default_factory=list)


@dataclass(frozen=True)
class GvinsConversionSummary:
    """Summary returned by ``convert_gvins_bag_to_mcap``."""

    num_gnss_epochs: int
    num_imu_samples: int
    pvt_total: int
    pvt_rtk_fixed: int
    mcap_summary: McapSummary
    num_ephem: int = 0


def _parse_header_fields(data: bytes | memoryview) -> dict[str, bytes]:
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


def _iter_ros1_records(data: bytes | memoryview) -> list[tuple[dict[str, bytes], bytes]]:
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
        body = bytes(data[pos : pos + dlen])
        pos += dlen
        records.append((_parse_header_fields(hdata), body))
    return records


def _map_gnss_comm_sat(sat_id: int) -> tuple[int, int] | None:
    """Map GVINS satellite index to ``(sys, prn)`` for GPS (1..32) and Galileo (60..95)."""
    if 1 <= sat_id <= 32:
        return SYS_GPS, sat_id
    if 60 <= sat_id <= 95:
        return SYS_GAL, sat_id - 59
    return None


def _read_ros1_array(
    buf: memoryview, pos: int, fmt: str, esz: int
) -> tuple[tuple[float, ...], int]:
    (count,) = struct.unpack_from("<I", buf, pos)
    pos += 4
    vals = struct.unpack_from(f"<{count}{fmt}", buf, pos)
    return vals, pos + count * esz


def decode_gnss_comm_meas(payload: bytes) -> GnssEpoch:
    """Decode ``gnss_comm/GnssMeasMsg`` wire format (clean-room, GPS+Galileo L1/E1)."""
    mv = memoryview(payload)
    (count,) = struct.unpack_from("<I", mv, 0)
    pos = 4
    obs_list: list[RawSatObs] = []
    week = 0
    tow = 0.0
    for idx in range(count):
        w, t_s, sat_id = struct.unpack_from("<IdI", mv, pos)
        pos += 16
        if idx == 0:
            week = int(w)
            tow = float(t_s)
        freqs, pos = _read_ros1_array(mv, pos, "d", 8)
        cn0, pos = _read_ros1_array(mv, pos, "d", 8)
        _, pos = _read_ros1_array(mv, pos, "B", 1)  # LLI
        _, pos = _read_ros1_array(mv, pos, "B", 1)  # code
        psr, pos = _read_ros1_array(mv, pos, "d", 8)
        _, pos = _read_ros1_array(mv, pos, "d", 8)  # psr_std
        _, pos = _read_ros1_array(mv, pos, "d", 8)  # cp
        _, pos = _read_ros1_array(mv, pos, "d", 8)  # cp_std
        dopp, pos = _read_ros1_array(mv, pos, "d", 8)
        _, pos = _read_ros1_array(mv, pos, "d", 8)  # dopp_std
        _, pos = _read_ros1_array(mv, pos, "B", 1)  # status
        mapped = _map_gnss_comm_sat(int(sat_id))
        if mapped is None:
            continue
        sys_id, prn = mapped
        for fi, f_hz in enumerate(freqs):
            if abs(f_hz - _L1_FREQ_HZ) < 1.0e6 and fi < len(psr) and psr[fi] > 1.0e6:
                obs_list.append(
                    RawSatObs(
                        sys=sys_id,
                        prn=prn,
                        signal=0,
                        pseudorange_m=float(psr[fi]),
                        doppler_hz=float(dopp[fi]) if fi < len(dopp) else 0.0,
                        cn0_dbhz=float(cn0[fi]) if fi < len(cn0) else 0.0,
                    )
                )
                break
    return GnssEpoch(
        unix_time_s=gps_week_tow_to_unix_s(week, tow),
        gps_week=week,
        gps_tow_s=tow,
        obs=tuple(obs_list),
    )


def decode_gnss_comm_pvt(payload: bytes) -> RtkPvtSample:
    """Decode ``gnss_comm/GnssPVTSolnMsg`` wire format (clean-room)."""
    (
        wk,
        tow,
        _fix,
        _valid,
        _diff,
        carr_soln,
        _num_sv,
        lat_deg,
        lon_deg,
        alt_m,
        _hmsl,
        h_acc_m,
        _v_acc,
        _pdop,
        vel_n,
        vel_e,
        _vel_d,
        _vel_acc,
    ) = struct.unpack_from("<IdBBBBBddddddddddd", payload, 0)
    return RtkPvtSample(
        unix_time_s=gps_week_tow_to_unix_s(int(wk), float(tow)),
        lat_deg=float(lat_deg),
        lon_deg=float(lon_deg),
        alt_m=float(alt_m),
        carr_soln=int(carr_soln),
        h_acc_m=float(h_acc_m),
        vel_e_mps=float(vel_e),
        vel_n_mps=float(vel_n),
    )


def decode_gnss_comm_ephem(payload: bytes) -> EphemerisRecord | None:
    """Decode 252-byte ``gnss_comm/GnssEphemMsg`` into ``EphemerisRecord``."""
    if len(payload) < 252:
        return None
    vals = struct.unpack_from("<IIdIdIddIIIII" + "d" * 23, payload, 0)
    mapped = _map_gnss_comm_sat(int(vals[0]))
    if mapped is None:
        return None
    sys_id, prn = mapped
    health = int(vals[11])
    semi_major_a = float(vals[14])
    if health != 0 or not math.isfinite(semi_major_a) or semi_major_a < 1.0e7:
        return None
    toe_w, toe_t = int(vals[3]), float(vals[4])
    toc_w, toc_t = int(vals[5]), float(vals[6])
    return EphemerisRecord(
        sys=sys_id,
        prn=prn,
        toc_gps_s=toc_w * _SEC_PER_WEEK + toc_t,
        toe_gps_s=toe_w * _SEC_PER_WEEK + toe_t,
        week=int(vals[8]),
        af0=float(vals[29]),
        af1=float(vals[30]),
        af2=float(vals[31]),
        crs=float(vals[26]),
        delta_n=float(vals[20]),
        m0=float(vals[19]),
        cuc=float(vals[23]),
        ecc=float(vals[15]),
        cus=float(vals[24]),
        sqrt_a=math.sqrt(semi_major_a),
        cic=float(vals[27]),
        omega0=float(vals[18]),
        cis=float(vals[28]),
        i0=float(vals[16]),
        crc=float(vals[25]),
        omega=float(vals[17]),
        omega_dot=float(vals[21]),
        idot=float(vals[22]),
        tgd=float(vals[32]),
        health=health,
    )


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


def _extract_gvins_indexed(
    bag_path: Path,
    *,
    gnss_topic: str,
    pvt_topic: str,
    ephem_topic: str,
    imu_topics: tuple[str, ...],
    include_imu: bool,
    gnss_stride: int,
    max_h_acc_m: float,
) -> GvinsExtract:
    """Stream-extract selected topics via ROS 1 ``CHUNK_INFO`` index (skips images)."""
    epochs: list[GnssEpoch] = []
    imu_samples: list[ImuSample] = []
    pvt_all: list[RtkPvtSample] = []
    ephem_map: dict[tuple[int, int, int], EphemerisRecord] = {}
    stride = max(1, gnss_stride)

    with bag_path.open("rb") as fh:
        if fh.read(len(_ROSBAG_MAGIC)) != _ROSBAG_MAGIC:
            raise ValueError(f"Unsupported ROS bag format (expected #ROSBAG V2.0): {bag_path}")
        hl = struct.unpack("<I", fh.read(4))[0]
        bf = _parse_header_fields(fh.read(hl))
        dl = struct.unpack("<I", fh.read(4))[0]
        fh.seek(dl, 1)
        idx_pos = struct.unpack("<Q", bf["index_pos"])[0]
        conn_cnt = struct.unpack("<I", bf["conn_count"])[0]
        chunk_cnt = struct.unpack("<I", bf["chunk_count"])[0]

        fh.seek(idx_pos)
        tail = memoryview(fh.read())
        pos = 0
        conns: dict[int, tuple[str, str]] = {}
        for _ in range(conn_cnt):
            (rhl,) = struct.unpack_from("<I", tail, pos)
            pos += 4
            rh = _parse_header_fields(tail[pos : pos + rhl])
            pos += rhl
            (rdl,) = struct.unpack_from("<I", tail, pos)
            pos += 4
            rd = _parse_header_fields(tail[pos : pos + rdl])
            pos += rdl
            cid = struct.unpack("<I", rh["conn"])[0]
            topic = rh.get("topic", b"").decode("utf-8", errors="replace")
            mtype = rd.get("type", b"").decode("utf-8", errors="replace")
            conns[int(cid)] = (topic, mtype)

        ephem_cids = {c for c, (t, _) in conns.items() if t == ephem_topic}
        gnss_cids = {c for c, (t, _) in conns.items() if t == gnss_topic}
        pvt_cids = {c for c, (t, _) in conns.items() if t == pvt_topic}
        imu_cids = {c for c, (t, _) in conns.items() if include_imu and t in imu_topics}

        selected: list[int] = []
        gnss_seen = 0
        pvt_seen = 0
        for _ in range(chunk_cnt):
            (rhl,) = struct.unpack_from("<I", tail, pos)
            pos += 4
            rh = _parse_header_fields(tail[pos : pos + rhl])
            pos += rhl
            (rdl,) = struct.unpack_from("<I", tail, pos)
            pos += 4
            rd_mv = tail[pos : pos + rdl]
            pos += rdl
            if rh.get("op") != bytes([_OP_CHUNK_INFO]):
                continue
            cpos = struct.unpack("<Q", rh["chunk_pos"])[0]
            ccnt = struct.unpack("<I", rh["count"])[0]
            cids = {struct.unpack_from("<II", rd_mv, 8 * i)[0] for i in range(ccnt)}
            keep = bool(cids & ephem_cids)
            if cids & gnss_cids:
                if gnss_seen % stride == 0:
                    keep = True
                gnss_seen += 1
            if cids & pvt_cids:
                if pvt_seen % stride == 0:
                    keep = True
                pvt_seen += 1
            if include_imu and stride == 1 and (cids & imu_cids):
                keep = True
            if keep:
                selected.append(int(cpos))

        for cpos in sorted(set(selected)):
            fh.seek(cpos)
            ch_hl = struct.unpack("<I", fh.read(4))[0]
            ch = _parse_header_fields(fh.read(ch_hl))
            comp = ch.get("compression", b"none")
            uncomp_size = struct.unpack("<I", ch["size"])[0] if "size" in ch else 0
            cdl = struct.unpack("<I", fh.read(4))[0]
            raw = _decompress_chunk(comp, fh.read(cdl), int(uncomp_size))
            mv = memoryview(raw)
            p2 = 0
            end = len(mv)
            while p2 + 8 <= end:
                (mhl,) = struct.unpack_from("<I", mv, p2)
                p2 += 4
                mh = _parse_header_fields(mv[p2 : p2 + mhl])
                p2 += mhl
                (mdl,) = struct.unpack_from("<I", mv, p2)
                p2 += 4
                if mh.get("op") == bytes([_OP_MSG_DATA]):
                    cid = int(struct.unpack("<I", mh["conn"])[0])
                    if cid in gnss_cids or cid in pvt_cids or cid in ephem_cids or cid in imu_cids:
                        payload = bytes(mv[p2 : p2 + mdl])
                        _topic, mtype = conns[cid]
                        if cid in gnss_cids:
                            ep = (
                                decode_gnss_comm_meas(payload)
                                if mtype == "gnss_comm/GnssMeasMsg"
                                else decode_gvins_range_meas(payload)
                            )
                            epochs.append(ep)
                        elif cid in pvt_cids:
                            pvt = (
                                decode_gnss_comm_pvt(payload)
                                if mtype == "gnss_comm/GnssPVTSolnMsg"
                                else decode_gvins_pvt(payload)
                            )
                            pvt_all.append(pvt)
                        elif cid in ephem_cids:
                            rec = decode_gnss_comm_ephem(payload)
                            if rec is not None:
                                ephem_map[(rec.sys, rec.prn, round(rec.toe_gps_s))] = rec
                        elif cid in imu_cids:
                            imu_samples.append(decode_ros1_imu(payload))
                p2 += mdl

    epochs.sort(key=lambda e: e.unix_time_s)
    pvt_all.sort(key=lambda s: s.unix_time_s)
    imu_samples.sort(key=lambda s: s.unix_time_s)
    rtk_fixed = filter_rtk_fixed(pvt_all, max_h_acc_m=max_h_acc_m)
    return GvinsExtract(
        epochs=epochs,
        imu_samples=imu_samples,
        pvt_all_count=len(pvt_all),
        rtk_fixed=rtk_fixed,
        ephemerides=list(ephem_map.values()),
    )


def extract_gvins_bag(
    bag_path: str | Path,
    *,
    gnss_topic: str = "/ublox_driver/range_meas",
    pvt_topic: str = "/ublox_driver/receiver_pvt",
    imu_topic: str = "/imu/data",
    ephem_topic: str = "/ublox_driver/ephem",
    imu_topics: tuple[str, ...] = ("/imu/data", "/imu0"),
    include_imu: bool = True,
    gnss_stride: int = 1,
    max_h_acc_m: float = 0.05,
) -> GvinsExtract:
    """Extract GNSS epochs, IMU samples, RTK-Fixed GT, and ephemerides from a ROS 1 bag."""
    path = Path(bag_path)
    with path.open("rb") as fh:
        magic = fh.read(len(_ROSBAG_MAGIC))
        if magic != _ROSBAG_MAGIC:
            raise ValueError(f"Unsupported ROS bag format (expected #ROSBAG V2.0): {bag_path}")
        hl = struct.unpack("<I", fh.read(4))[0]
        bf = _parse_header_fields(fh.read(hl))
        idx_pos = struct.unpack("<Q", bf["index_pos"])[0] if "index_pos" in bf else 0

    all_imu_topics = tuple(dict.fromkeys((imu_topic, *imu_topics)))
    if idx_pos > 0:
        return _extract_gvins_indexed(
            path,
            gnss_topic=gnss_topic,
            pvt_topic=pvt_topic,
            ephem_topic=ephem_topic,
            imu_topics=all_imu_topics,
            include_imu=include_imu,
            gnss_stride=gnss_stride,
            max_h_acc_m=max_h_acc_m,
        )

    # Legacy sequential fallback for unindexed synthetic fixture bags (index_pos == 0).
    raw = path.read_bytes()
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
            elif include_imu and topic in all_imu_topics:
                imu_samples.append(decode_ros1_imu(body))
        elif op == _OP_CHUNK:
            comp = hdr.get("compression", b"none")
            uncomp_size = struct.unpack("<I", hdr["size"])[0] if "size" in hdr else 0
            inner = _decompress_chunk(comp, body, int(uncomp_size))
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
    gnss_stride: int = 1,
    include_imu: bool = True,
) -> GvinsConversionSummary:
    """Convert a GVINS ROS 1 bag into MCAP v0 and optional RTK-Fixed ENU TUM ground truth."""
    ext = extract_gvins_bag(
        bag_path,
        max_h_acc_m=max_h_acc_m,
        gnss_stride=gnss_stride,
        include_imu=include_imu,
    )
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
        num_ephem=len(ext.ephemerides),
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
