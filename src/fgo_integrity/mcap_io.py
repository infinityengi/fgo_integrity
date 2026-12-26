"""Pure-Python MCAP v0 writer/reader (ROS 2 CDR) and TUM ground-truth utilities.

Zero external binary or GPL dependencies (Invariant I7). Produces standards-
compliant MCAP v0 files (``profile="ros2"``, ``message_encoding="cdr"``) readable
by ``ros2 bag info``, Rerun, and Lichtblick.
"""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from fgo_integrity.geodesy import (
    YawCheckResult,
    ecef_to_enu,
    lla_to_ecef,
    novatel_azimuth_to_enu_yaw,
    verify_yaw_against_velocity,
)
from fgo_integrity.rinex import GnssEpoch, RawSatObs

FloatArray = NDArray[np.float64]

# MCAP v0 binary format constants
MCAP_MAGIC = b"\x89MCAP0\r\n"
_OP_HEADER = 0x01
_OP_FOOTER = 0x02
_OP_SCHEMA = 0x03
_OP_CHANNEL = 0x04
_OP_MESSAGE = 0x05
_OP_STATISTICS = 0x0B
_OP_SUMMARY_OFFSET = 0x0E
_OP_DATA_END = 0x0F

# XCDR1 little-endian encapsulation header
_CDR_LE_HEADER = b"\x00\x01\x00\x00"

GNSS_OBS_ARRAY_SCHEMA_NAME = "fgo_integrity_msgs/msg/GnssObsArray"
GNSS_OBS_ARRAY_SCHEMA_TEXT = """\
std_msgs/Header header
float64 gps_tow_s
uint16 gps_week
GnssObs[] obs
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
================================================================================
MSG: fgo_integrity_msgs/GnssObs
uint8 SYS_GPS=0
uint8 SYS_GAL=1
uint8 SYS_BDS=2
uint8 SYS_GLO=3
uint8 sys
uint8 prn
uint8 signal
float64 pseudorange_m
float64 doppler_hz
float32 cn0_dbhz
float32 elevation_rad
float32 azimuth_rad
float32 locktime_s
float32 sigma_pr_m
float32 sigma_dop_mps
float32 p_fault
bool excluded
"""

IMU_SCHEMA_NAME = "sensor_msgs/msg/Imu"
IMU_SCHEMA_TEXT = """\
std_msgs/Header header
geometry_msgs/Quaternion orientation
float64[9] orientation_covariance
geometry_msgs/Vector3 angular_velocity
float64[9] angular_velocity_covariance
geometry_msgs/Vector3 linear_acceleration
float64[9] linear_acceleration_covariance
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
================================================================================
MSG: geometry_msgs/Quaternion
float64 x
float64 y
float64 z
float64 w
================================================================================
MSG: geometry_msgs/Vector3
float64 x
float64 y
float64 z
"""


@dataclass(frozen=True)
class ImuSample:
    """Single 6-DoF IMU measurement in the body (``imu_link``) frame."""

    unix_time_s: float
    accel_mps2: FloatArray
    gyro_radps: FloatArray
    quat_xyzw: FloatArray | None = None


@dataclass(frozen=True)
class McapGnssMessage:
    """Decoded ``fgo_integrity_msgs/msg/GnssObsArray`` message from an MCAP bag."""

    topic: str
    log_time_ns: int
    frame_id: str
    epoch: GnssEpoch


@dataclass(frozen=True)
class McapSummary:
    """Lightweight summary mirroring ``ros2 bag info``."""

    profile: str
    message_count: int
    schema_count: int
    channel_count: int
    start_time_ns: int
    end_time_ns: int
    topics: dict[str, tuple[str, int]]
    crc_valid: bool


@dataclass(frozen=True)
class GTTrajectory:
    """Ground-truth trajectory in local ENU coordinates."""

    timestamps_s: FloatArray
    pos_enu_m: FloatArray
    quat_xyzw: FloatArray
    yaw_enu_rad: FloatArray
    origin_ecef_m: FloatArray
    yaw_check: YawCheckResult


class _CdrWriter:
    r"""Minimal little-endian ROS 2 XCDR1 serializer.

    Alignment is measured strictly relative to the start of the payload *after*
    the 4-byte encapsulation header ``\x00\x01\x00\x00``.
    """

    def __init__(self) -> None:
        self._buf = bytearray()

    def _align(self, n: int) -> None:
        rem = len(self._buf) % n
        if rem:
            self._buf.extend(b"\x00" * (n - rem))

    def write_u8(self, v: int) -> None:
        self._buf.append(v & 0xFF)

    def write_bool(self, v: bool) -> None:
        self._buf.append(1 if v else 0)

    def write_u16(self, v: int) -> None:
        self._align(2)
        self._buf.extend(struct.pack("<H", v))

    def write_i32(self, v: int) -> None:
        self._align(4)
        self._buf.extend(struct.pack("<i", v))

    def write_u32(self, v: int) -> None:
        self._align(4)
        self._buf.extend(struct.pack("<I", v))

    def write_f32(self, v: float) -> None:
        self._align(4)
        self._buf.extend(struct.pack("<f", v))

    def write_f64(self, v: float) -> None:
        self._align(8)
        self._buf.extend(struct.pack("<d", v))

    def write_string(self, s: str) -> None:
        raw = s.encode("utf-8") + b"\x00"
        self.write_u32(len(raw))
        self._buf.extend(raw)

    def write_header(self, unix_time_s: float, frame_id: str) -> None:
        sec = math.floor(unix_time_s)
        nanosec = round((unix_time_s - sec) * 1e9)
        if nanosec >= 1_000_000_000:
            sec += 1
            nanosec -= 1_000_000_000
        self.write_i32(sec)
        self.write_u32(nanosec)
        self.write_string(frame_id)

    def to_bytes(self) -> bytes:
        return _CDR_LE_HEADER + bytes(self._buf)


class _CdrReader:
    """Minimal little-endian ROS 2 XCDR1 deserializer matching ``_CdrWriter``."""

    def __init__(self, data: bytes) -> None:
        if len(data) < 4 or data[:2] != b"\x00\x01":
            raise ValueError("Unsupported or truncated CDR encapsulation header.")
        self._buf = memoryview(data)[4:]
        self._pos = 0

    def _align(self, n: int) -> None:
        rem = self._pos % n
        if rem:
            self._pos += n - rem

    def read_u8(self) -> int:
        v = int(self._buf[self._pos])
        self._pos += 1
        return v

    def read_bool(self) -> bool:
        return self.read_u8() != 0

    def read_u16(self) -> int:
        self._align(2)
        (v,) = struct.unpack_from("<H", self._buf, self._pos)
        self._pos += 2
        return int(v)

    def read_i32(self) -> int:
        self._align(4)
        (v,) = struct.unpack_from("<i", self._buf, self._pos)
        self._pos += 4
        return int(v)

    def read_u32(self) -> int:
        self._align(4)
        (v,) = struct.unpack_from("<I", self._buf, self._pos)
        self._pos += 4
        return int(v)

    def read_f32(self) -> float:
        self._align(4)
        (v,) = struct.unpack_from("<f", self._buf, self._pos)
        self._pos += 4
        return float(v)

    def read_f64(self) -> float:
        self._align(8)
        (v,) = struct.unpack_from("<d", self._buf, self._pos)
        self._pos += 8
        return float(v)

    def read_string(self) -> str:
        length = self.read_u32()
        raw = bytes(self._buf[self._pos : self._pos + length])
        self._pos += length
        return raw.rstrip(b"\x00").decode("utf-8", errors="replace")

    def read_header(self) -> tuple[float, str]:
        sec = self.read_i32()
        nanosec = self.read_u32()
        frame_id = self.read_string()
        return float(sec) + float(nanosec) * 1e-9, frame_id


def encode_gnss_obs_array_cdr(
    epoch: GnssEpoch,
    *,
    frame_id: str = "gnss_antenna",
    sigmas_pr_m: dict[tuple[int, int, int], float] | None = None,
    p_fault_default: float = 1e-5,
) -> bytes:
    """Serialize a ``GnssEpoch`` into ROS 2 CDR bytes matching ``GnssObsArray.msg``."""
    w = _CdrWriter()
    w.write_header(epoch.unix_time_s, frame_id)
    w.write_f64(epoch.gps_tow_s)
    w.write_u16(epoch.gps_week)
    w.write_u32(len(epoch.obs))
    for o in epoch.obs:
        sigma_pr = sigmas_pr_m.get((o.sys, o.prn, o.signal), 2.0) if sigmas_pr_m else 2.0
        w.write_u8(o.sys)
        w.write_u8(o.prn)
        w.write_u8(o.signal)
        w.write_f64(o.pseudorange_m)
        w.write_f64(o.doppler_hz)
        w.write_f32(o.cn0_dbhz)
        w.write_f32(0.0)  # elevation_rad (populated downstream in estimator)
        w.write_f32(0.0)  # azimuth_rad
        w.write_f32(o.locktime_s)
        w.write_f32(sigma_pr)
        w.write_f32(0.2)  # sigma_dop_mps
        w.write_f32(p_fault_default)
        w.write_bool(False)
    return w.to_bytes()


def decode_gnss_obs_array_cdr(data: bytes) -> tuple[str, GnssEpoch]:
    """Deserialize ROS 2 CDR bytes of ``fgo_integrity_msgs/msg/GnssObsArray``."""
    r = _CdrReader(data)
    unix_s, frame_id = r.read_header()
    gps_tow_s = r.read_f64()
    gps_week = r.read_u16()
    n_obs = r.read_u32()
    obs: list[RawSatObs] = []
    for _ in range(n_obs):
        sys_id = r.read_u8()
        prn = r.read_u8()
        signal = r.read_u8()
        pseudorange_m = r.read_f64()
        doppler_hz = r.read_f64()
        cn0_dbhz = r.read_f32()
        _el = r.read_f32()
        _az = r.read_f32()
        locktime_s = r.read_f32()
        _sigma_pr = r.read_f32()
        _sigma_dop = r.read_f32()
        _pf = r.read_f32()
        _excl = r.read_bool()
        obs.append(
            RawSatObs(
                sys=sys_id,
                prn=prn,
                signal=signal,
                pseudorange_m=pseudorange_m,
                doppler_hz=doppler_hz,
                cn0_dbhz=cn0_dbhz,
                locktime_s=locktime_s,
            )
        )
    return frame_id, GnssEpoch(
        unix_time_s=unix_s,
        gps_week=gps_week,
        gps_tow_s=gps_tow_s,
        obs=tuple(obs),
    )


def encode_imu_cdr(sample: ImuSample, *, frame_id: str = "imu_link") -> bytes:
    """Serialize an ``ImuSample`` into ROS 2 CDR bytes matching ``sensor_msgs/msg/Imu``."""
    w = _CdrWriter()
    w.write_header(sample.unix_time_s, frame_id)
    q = (
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        if sample.quat_xyzw is None
        else np.asarray(sample.quat_xyzw, dtype=np.float64).reshape(4)
    )
    for val in q:
        w.write_f64(float(val))
    for i in range(9):
        w.write_f64(-1.0 if sample.quat_xyzw is None and i == 0 else 0.0)
    gyro = np.asarray(sample.gyro_radps, dtype=np.float64).reshape(3)
    for val in gyro:
        w.write_f64(float(val))
    for _ in range(9):
        w.write_f64(0.0)
    acc = np.asarray(sample.accel_mps2, dtype=np.float64).reshape(3)
    for val in acc:
        w.write_f64(float(val))
    for _ in range(9):
        w.write_f64(0.0)
    return w.to_bytes()


def decode_imu_cdr(data: bytes) -> tuple[str, ImuSample]:
    """Deserialize ROS 2 CDR bytes of ``sensor_msgs/msg/Imu``."""
    r = _CdrReader(data)
    unix_s, frame_id = r.read_header()
    q = np.array([r.read_f64() for _ in range(4)], dtype=np.float64)
    q_cov = [r.read_f64() for _ in range(9)]
    gyro = np.array([r.read_f64() for _ in range(3)], dtype=np.float64)
    _g_cov = [r.read_f64() for _ in range(9)]
    acc = np.array([r.read_f64() for _ in range(3)], dtype=np.float64)
    _a_cov = [r.read_f64() for _ in range(9)]
    quat = None if q_cov[0] < 0.0 else q
    return frame_id, ImuSample(unix_time_s=unix_s, accel_mps2=acc, gyro_radps=gyro, quat_xyzw=quat)


def _mcap_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def _mcap_map(items: dict[str, str]) -> bytes:
    body = b"".join(_mcap_str(k) + _mcap_str(v) for k, v in items.items())
    return struct.pack("<I", len(body)) + body


def _mcap_record(opcode: int, body: bytes) -> bytes:
    return struct.pack("<BQ", opcode, len(body)) + body


def _read_mcap_str(buf: memoryview, pos: int) -> tuple[str, int]:
    (length,) = struct.unpack_from("<I", buf, pos)
    pos += 4
    s = bytes(buf[pos : pos + length]).decode("utf-8", errors="replace")
    return s, pos + length


class Ros2McapWriter:
    """Standards-compliant MCAP v0 writer for ROS 2 CDR bags."""

    def __init__(self, path: str | Path, *, profile: str = "ros2") -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self._path.open("wb")
        self._profile = profile
        self._schemas: list[bytes] = []
        self._channels: list[bytes] = []
        self._schema_ids: dict[str, int] = {}
        self._channel_ids: dict[str, int] = {}
        self._channel_counts: dict[int, int] = {}
        self._msg_count = 0
        self._start_ns = 0
        self._end_ns = 0
        self._data_crc = 0

        self._fp.write(MCAP_MAGIC)
        header = _mcap_record(_OP_HEADER, _mcap_str(profile) + _mcap_str("fgo_integrity"))
        self._write_data(header)

    def _write_data(self, raw: bytes) -> None:
        self._fp.write(raw)
        self._data_crc = zlib.crc32(raw, self._data_crc) & 0xFFFFFFFF

    def register_schema(self, name: str, encoding: str, text: str) -> int:
        """Register a message schema and return its numeric ID."""
        if name in self._schema_ids:
            return self._schema_ids[name]
        schema_id = len(self._schema_ids) + 1
        data_bytes = text.encode("utf-8")
        body = (
            struct.pack("<H", schema_id)
            + _mcap_str(name)
            + _mcap_str(encoding)
            + struct.pack("<I", len(data_bytes))
            + data_bytes
        )
        rec = _mcap_record(_OP_SCHEMA, body)
        self._schemas.append(rec)
        self._schema_ids[name] = schema_id
        self._write_data(rec)
        return schema_id

    def register_channel(
        self,
        topic: str,
        schema_id: int,
        *,
        message_encoding: str = "cdr",
        metadata: dict[str, str] | None = None,
    ) -> int:
        """Register a topic channel and return its numeric ID."""
        if topic in self._channel_ids:
            return self._channel_ids[topic]
        channel_id = len(self._channel_ids) + 1
        body = (
            struct.pack("<HH", channel_id, schema_id)
            + _mcap_str(topic)
            + _mcap_str(message_encoding)
            + _mcap_map(metadata or {})
        )
        rec = _mcap_record(_OP_CHANNEL, body)
        self._channels.append(rec)
        self._channel_ids[topic] = channel_id
        self._channel_counts[channel_id] = 0
        self._write_data(rec)
        return channel_id

    def write_message(
        self, channel_id: int, data: bytes, log_time_ns: int, sequence: int = 0
    ) -> None:
        """Append one serialized CDR message record."""
        body = struct.pack("<HIQQ", channel_id, sequence, log_time_ns, log_time_ns) + data
        self._write_data(_mcap_record(_OP_MESSAGE, body))
        self._channel_counts[channel_id] = self._channel_counts.get(channel_id, 0) + 1
        self._msg_count += 1
        if self._msg_count == 1 or log_time_ns < self._start_ns:
            self._start_ns = log_time_ns
        if self._msg_count == 1 or log_time_ns > self._end_ns:
            self._end_ns = log_time_ns

    def close(self) -> None:
        """Finalize the MCAP file with DataEnd, Summary, SummaryOffset, and Footer."""
        if self._fp.closed:
            return
        data_end = _mcap_record(_OP_DATA_END, struct.pack("<I", self._data_crc))
        self._fp.write(data_end)

        summary_start = self._fp.tell()
        schema_start = self._fp.tell()
        for rec in self._schemas:
            self._fp.write(rec)
        schema_len = self._fp.tell() - schema_start

        channel_start = self._fp.tell()
        for rec in self._channels:
            self._fp.write(rec)
        channel_len = self._fp.tell() - channel_start

        stats_start = self._fp.tell()
        counts_body = b"".join(
            struct.pack("<HQ", cid, cnt) for cid, cnt in sorted(self._channel_counts.items())
        )
        stats_body = (
            struct.pack(
                "<QHIIIIQQ",
                self._msg_count,
                len(self._schemas),
                len(self._channels),
                0,  # attachment_count
                0,  # metadata_count
                0,  # chunk_count
                self._start_ns,
                self._end_ns,
            )
            + struct.pack("<I", len(counts_body))
            + counts_body
        )
        stats_rec = _mcap_record(_OP_STATISTICS, stats_body)
        self._fp.write(stats_rec)
        stats_len = len(stats_rec)

        summary_offset_start = self._fp.tell()
        offsets = [
            (_OP_SCHEMA, schema_start, schema_len),
            (_OP_CHANNEL, channel_start, channel_len),
            (_OP_STATISTICS, stats_start, stats_len),
        ]
        for op, off, length in offsets:
            if length > 0:
                self._fp.write(
                    _mcap_record(_OP_SUMMARY_OFFSET, struct.pack("<BQQ", op, off, length))
                )

        # Compute summary CRC over [summary_start, end of footer.summary_offset_start]
        summary_end = self._fp.tell()
        footer_prefix = struct.pack("<BQ", _OP_FOOTER, 20) + struct.pack(
            "<QQ", summary_start, summary_offset_start
        )
        self._fp.flush()
        with self._path.open("rb") as rf:
            rf.seek(summary_start)
            summary_bytes = rf.read(summary_end - summary_start)
        summary_crc = zlib.crc32(summary_bytes + footer_prefix) & 0xFFFFFFFF

        footer = footer_prefix + struct.pack("<I", summary_crc)
        self._fp.write(footer)
        self._fp.write(MCAP_MAGIC)
        self._fp.close()

    def __enter__(self) -> Ros2McapWriter:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _iter_mcap_records(path: str | Path) -> tuple[str, list[tuple[int, bytes]], bool]:
    """Read raw MCAP v0 records and verify leading/trailing magic and DataEnd CRC."""
    raw = Path(path).read_bytes()
    if len(raw) < 16 or raw[:8] != MCAP_MAGIC or raw[-8:] != MCAP_MAGIC:
        raise ValueError(f"Invalid MCAP v0 magic bytes: {path}")

    pos = 8
    end = len(raw) - 8
    records: list[tuple[int, bytes]] = []
    data_crc = 0
    in_data = True
    crc_valid = True
    profile = ""

    while pos < end:
        opcode, length = struct.unpack_from("<BQ", raw, pos)
        rec_end = pos + 9 + length
        body = raw[pos + 9 : rec_end]
        if opcode == _OP_DATA_END:
            (expected_crc,) = struct.unpack("<I", body)
            crc_valid = crc_valid and (expected_crc == 0 or expected_crc == data_crc)
            in_data = False
        elif in_data:
            data_crc = zlib.crc32(raw[pos:rec_end], data_crc) & 0xFFFFFFFF
        if opcode == _OP_HEADER:
            profile, _ = _read_mcap_str(memoryview(body), 0)
        records.append((opcode, body))
        pos = rec_end
    return profile, records, crc_valid


def read_mcap_summary(path: str | Path) -> McapSummary:
    """Validate an MCAP v0 bag and return topic/message summary metadata."""
    profile, records, crc_valid = _iter_mcap_records(path)
    schemas: dict[int, str] = {}
    channels: dict[int, tuple[str, str]] = {}
    counts: dict[int, int] = {}
    start_ns = 0
    end_ns = 0
    msg_count = 0

    for opcode, body in records:
        mv = memoryview(body)
        if opcode == _OP_SCHEMA:
            (sid,) = struct.unpack_from("<H", mv, 0)
            name, _ = _read_mcap_str(mv, 2)
            schemas[sid] = name
        elif opcode == _OP_CHANNEL:
            cid, sid = struct.unpack_from("<HH", mv, 0)
            topic, _ = _read_mcap_str(mv, 4)
            channels[cid] = (topic, schemas.get(sid, "unknown"))
            counts.setdefault(cid, 0)
        elif opcode == _OP_MESSAGE:
            cid, _seq, log_ns, _pub_ns = struct.unpack_from("<HIQQ", mv, 0)
            counts[cid] = counts.get(cid, 0) + 1
            msg_count += 1
            if msg_count == 1 or log_ns < start_ns:
                start_ns = log_ns
            if msg_count == 1 or log_ns > end_ns:
                end_ns = log_ns
        elif opcode == _OP_DATA_END:
            break

    topics = {channels[cid][0]: (channels[cid][1], cnt) for cid, cnt in counts.items()}
    return McapSummary(
        profile=profile,
        message_count=msg_count,
        schema_count=len(schemas),
        channel_count=len(channels),
        start_time_ns=start_ns,
        end_time_ns=end_ns,
        topics=topics,
        crc_valid=crc_valid,
    )


def read_gnss_mcap(path: str | Path) -> list[McapGnssMessage]:
    """Read and decode all ``GnssObsArray`` messages from an MCAP v0 bag."""
    _, records, _ = _iter_mcap_records(path)
    schemas: dict[int, str] = {}
    gnss_channels: dict[int, str] = {}
    out: list[McapGnssMessage] = []

    for opcode, body in records:
        mv = memoryview(body)
        if opcode == _OP_SCHEMA:
            (sid,) = struct.unpack_from("<H", mv, 0)
            name, _ = _read_mcap_str(mv, 2)
            schemas[sid] = name
        elif opcode == _OP_CHANNEL:
            cid, sid = struct.unpack_from("<HH", mv, 0)
            topic, _ = _read_mcap_str(mv, 4)
            if schemas.get(sid) == GNSS_OBS_ARRAY_SCHEMA_NAME:
                gnss_channels[cid] = topic
        elif opcode == _OP_MESSAGE:
            cid, _seq, log_ns, _pub_ns = struct.unpack_from("<HIQQ", mv, 0)
            if cid in gnss_channels:
                frame_id, epoch = decode_gnss_obs_array_cdr(body[22:])
                out.append(
                    McapGnssMessage(
                        topic=gnss_channels[cid],
                        log_time_ns=int(log_ns),
                        frame_id=frame_id,
                        epoch=epoch,
                    )
                )
        elif opcode == _OP_DATA_END:
            break
    return out


def read_imu_mcap(path: str | Path) -> list[ImuSample]:
    """Read and decode all ``sensor_msgs/msg/Imu`` messages from an MCAP v0 bag."""
    _, records, _ = _iter_mcap_records(path)
    schemas: dict[int, str] = {}
    imu_channels: set[int] = set()
    out: list[ImuSample] = []

    for opcode, body in records:
        mv = memoryview(body)
        if opcode == _OP_SCHEMA:
            (sid,) = struct.unpack_from("<H", mv, 0)
            name, _ = _read_mcap_str(mv, 2)
            schemas[sid] = name
        elif opcode == _OP_CHANNEL:
            cid, sid = struct.unpack_from("<HH", mv, 0)
            if schemas.get(sid) == IMU_SCHEMA_NAME:
                imu_channels.add(cid)
        elif opcode == _OP_MESSAGE:
            cid, _seq, _log_ns, _pub_ns = struct.unpack_from("<HIQQ", mv, 0)
            if cid in imu_channels:
                _, sample = decode_imu_cdr(body[22:])
                out.append(sample)
        elif opcode == _OP_DATA_END:
            break
    return out


def euler_rpy_to_quat_xyzw(roll_rad: float, pitch_rad: float, yaw_rad: float) -> FloatArray:
    """Convert ZYX Euler angles (roll, pitch, yaw) [rad] to unit quaternion ``(x, y, z, w)``."""
    cr = math.cos(0.5 * roll_rad)
    sr = math.sin(0.5 * roll_rad)
    cp = math.cos(0.5 * pitch_rad)
    sp = math.sin(0.5 * pitch_rad)
    cy = math.cos(0.5 * yaw_rad)
    sy = math.sin(0.5 * yaw_rad)
    return np.array(
        [
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ],
        dtype=np.float64,
    )


def _parse_dms_deg(deg_tok: str, min_tok: str, sec_tok: str) -> float:
    """Convert signed ``(D, M, S)`` string tokens to decimal degrees (preserving ``-0``)."""
    deg = float(deg_tok)
    minutes = float(min_tok)
    seconds = float(sec_tok)
    sign = -1.0 if deg_tok.strip().startswith("-") else 1.0
    return sign * (abs(deg) + abs(minutes) / 60.0 + abs(seconds) / 3600.0)


def _is_novatel_ie_dms_row(tokens: list[str], vals: list[float]) -> bool:
    """Return ``True`` when a row matches NovAtel IE 19/20-column DMS export format."""
    if len(vals) < 19 or len(tokens) < 19:
        return False
    return (
        0.0 <= abs(vals[4]) < 60.0
        and 0.0 <= abs(vals[5]) < 60.0
        and 0.0 <= abs(vals[7]) < 60.0
        and 0.0 <= abs(vals[8]) < 60.0
    )


def parse_novatel_span_txt(
    path: str | Path, *, origin_ecef: FloatArray | None = None
) -> GTTrajectory:
    """Parse an UrbanNav NovAtel SPAN-CPT ground-truth text/CSV file into ENU.

    Supports both:
    - Real **NovAtel Inertial Explorer DMS** exports (19–20 whitespace columns):
      ``UTCTime Week GPSTime Lat(D M S) Lon(D M S) H-Ell VelBdyXYZ AccBdyXYZ Roll Pitch Heading``
    - Compact **decimal-degree** exports (7, 9, or 10+ numeric columns):
      ``timestamp lat_deg lon_deg alt_m [unused ...] roll_deg pitch_deg azimuth_deg``

    Automatically applies ``novatel_azimuth_to_enu_yaw`` and runs the ``< 2 deg``
    velocity-heading verification check (Trap #2).
    """
    rows: list[tuple[list[str], list[float]]] = []
    header_is_dms = False
    for raw_line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("%"):
            continue
        if "(+/-D M S)" in line or "D M S" in line:
            header_is_dms = True
            continue
        cleaned = line.replace(",", " ").split()
        try:
            vals = [float(x) for x in cleaned]
        except ValueError:
            continue
        if len(vals) >= 7:
            rows.append((cleaned, vals))

    if not rows:
        raise ValueError(f"No valid numeric NovAtel SPAN rows found in {path}")

    timestamps: list[float] = []
    ecef_list: list[FloatArray] = []
    yaws_enu: list[float] = []
    quats: list[FloatArray] = []

    for tokens, vals in rows:
        t = vals[0]
        if header_is_dms or _is_novatel_ie_dms_row(tokens, vals):
            if len(vals) < 19:
                continue
            lat_rad = math.radians(_parse_dms_deg(tokens[3], tokens[4], tokens[5]))
            lon_rad = math.radians(_parse_dms_deg(tokens[6], tokens[7], tokens[8]))
            alt_m = vals[9]
            roll_deg, pitch_deg, az_deg = vals[16], vals[17], vals[18]
        else:
            lat_rad = math.radians(vals[1])
            lon_rad = math.radians(vals[2])
            alt_m = vals[3]
            if len(vals) >= 10:
                roll_deg, pitch_deg, az_deg = vals[7], vals[8], vals[9]
            elif len(vals) >= 9:
                roll_deg, pitch_deg, az_deg = vals[6], vals[7], vals[8]
            else:
                roll_deg, pitch_deg, az_deg = vals[4], vals[5], vals[6]
        yaw_enu = float(novatel_azimuth_to_enu_yaw(math.radians(az_deg)))
        timestamps.append(t)
        ecef_list.append(lla_to_ecef(lat_rad, lon_rad, alt_m))
        yaws_enu.append(yaw_enu)
        quats.append(
            euler_rpy_to_quat_xyzw(math.radians(roll_deg), math.radians(pitch_deg), yaw_enu)
        )

    if not timestamps:
        raise ValueError(f"No valid NovAtel SPAN rows matched expected schema in {path}")

    t_arr = np.asarray(timestamps, dtype=np.float64)
    ecef_arr = np.vstack(ecef_list)
    anchor = (
        ecef_arr[0].copy()
        if origin_ecef is None
        else np.asarray(origin_ecef, dtype=np.float64).reshape(3)
    )
    enu_arr = ecef_to_enu(ecef_arr, anchor)
    yaw_arr = np.asarray(yaws_enu, dtype=np.float64)
    quat_arr = np.vstack(quats)
    yaw_check = verify_yaw_against_velocity(t_arr, enu_arr, yaw_arr)

    return GTTrajectory(
        timestamps_s=t_arr,
        pos_enu_m=enu_arr,
        quat_xyzw=quat_arr,
        yaw_enu_rad=yaw_arr,
        origin_ecef_m=anchor,
        yaw_check=yaw_check,
    )


def write_tum_file(
    path: str | Path, timestamps_s: FloatArray, pos_enu: FloatArray, quat_xyzw: FloatArray
) -> None:
    """Write a trajectory in standard TUM format (``t x y z qx qy qz qw``)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    t = np.asarray(timestamps_s, dtype=np.float64).reshape(-1)
    p = np.asarray(pos_enu, dtype=np.float64)
    q = np.asarray(quat_xyzw, dtype=np.float64)
    with out.open("w", encoding="utf-8") as fp:
        for i in range(t.size):
            fp.write(
                f"{t[i]:.6f} {p[i, 0]:.6f} {p[i, 1]:.6f} {p[i, 2]:.6f} "
                f"{q[i, 0]:.8f} {q[i, 1]:.8f} {q[i, 2]:.8f} {q[i, 3]:.8f}\n"
            )


def read_tum_file(path: str | Path) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Read a TUM trajectory file into ``(timestamps_s, pos_enu, quat_xyzw)``."""
    rows: list[list[float]] = []
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        rows.append([float(x) for x in line.split()])
    arr = np.asarray(rows, dtype=np.float64)
    return arr[:, 0], arr[:, 1:4], arr[:, 4:8]


def write_rinex_epochs_to_mcap(
    epochs: list[GnssEpoch],
    out_path: str | Path,
    *,
    gnss_topic: str = "/gnss/obs",
    imu_samples: list[ImuSample] | None = None,
    imu_topic: str = "/imu/data",
    frame_id: str = "gnss_antenna",
) -> McapSummary:
    """Write parsed GNSS epochs (and optional IMU samples) to a ROS 2 MCAP v0 bag."""
    with Ros2McapWriter(out_path) as writer:
        gnss_schema = writer.register_schema(
            GNSS_OBS_ARRAY_SCHEMA_NAME, "ros2msg", GNSS_OBS_ARRAY_SCHEMA_TEXT
        )
        gnss_ch = writer.register_channel(gnss_topic, gnss_schema)
        imu_ch: int | None = None
        if imu_samples:
            imu_schema = writer.register_schema(IMU_SCHEMA_NAME, "ros2msg", IMU_SCHEMA_TEXT)
            imu_ch = writer.register_channel(imu_topic, imu_schema)

        events: list[tuple[int, int, bytes]] = []
        for ep in epochs:
            t_ns = round(ep.unix_time_s * 1e9)
            events.append((t_ns, gnss_ch, encode_gnss_obs_array_cdr(ep, frame_id=frame_id)))
        if imu_samples and imu_ch is not None:
            for sample in imu_samples:
                t_ns = round(sample.unix_time_s * 1e9)
                events.append((t_ns, imu_ch, encode_imu_cdr(sample)))

        events.sort(key=lambda item: item[0])
        for seq, (t_ns, ch, payload) in enumerate(events):
            writer.write_message(ch, payload, log_time_ns=t_ns, sequence=seq)
    return read_mcap_summary(out_path)
