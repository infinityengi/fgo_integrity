from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from fgo_integrity.gvins import (
    RtkPvtSample,
    convert_gvins_bag_to_mcap,
    decode_gnss_comm_ephem,
    decode_gnss_comm_meas,
    decode_gnss_comm_pvt,
    write_minimal_gvins_ros1_bag,
)
from fgo_integrity.mcap_io import (
    ImuSample,
    decode_gnss_obs_array_cdr,
    decode_imu_cdr,
    encode_gnss_obs_array_cdr,
    encode_imu_cdr,
    parse_novatel_span_txt,
    read_gnss_mcap,
    read_imu_mcap,
    read_tum_file,
    write_rinex_epochs_to_mcap,
    write_tum_file,
)
from fgo_integrity.rinex import SYS_GAL, SYS_GPS, GnssEpoch, RawSatObs


def test_cdr_alignment_and_round_trip() -> None:
    ep = GnssEpoch(
        unix_time_s=1715774400.25,
        gps_week=2314,
        gps_tow_s=302418.25,
        obs=(
            RawSatObs(
                sys=SYS_GPS,
                prn=7,
                signal=0,
                pseudorange_m=21543210.75,
                doppler_hz=-1452.125,
                cn0_dbhz=44.5,
                locktime_s=12.0,
            ),
            RawSatObs(
                sys=SYS_GAL,
                prn=14,
                signal=0,
                pseudorange_m=24123456.5,
                doppler_hz=812.25,
                cn0_dbhz=41.0,
                locktime_s=30.0,
            ),
        ),
    )
    # Odd frame_id length stresses XCDR1 relative-to-payload alignment
    raw = encode_gnss_obs_array_cdr(ep, frame_id="gnss1")
    frame_id, decoded = decode_gnss_obs_array_cdr(raw)
    assert frame_id == "gnss1"
    assert decoded.gps_week == ep.gps_week
    assert math.isclose(decoded.gps_tow_s, ep.gps_tow_s, abs_tol=1e-9)
    assert math.isclose(decoded.unix_time_s, ep.unix_time_s, abs_tol=1e-6)
    assert len(decoded.obs) == 2
    assert decoded.obs[0] == ep.obs[0]
    assert decoded.obs[1] == ep.obs[1]

    imu = ImuSample(
        unix_time_s=1715774400.255,
        accel_mps2=np.array([0.1, -0.2, 9.81]),
        gyro_radps=np.array([0.01, -0.02, 0.03]),
    )
    f_imu, imu_dec = decode_imu_cdr(encode_imu_cdr(imu, frame_id="imu"))
    assert f_imu == "imu"
    assert imu_dec.quat_xyzw is None
    np.testing.assert_allclose(imu_dec.accel_mps2, imu.accel_mps2, atol=1e-12)
    np.testing.assert_allclose(imu_dec.gyro_radps, imu.gyro_radps, atol=1e-12)


def test_mcap_v0_write_read_and_crc(tmp_path: Path) -> None:
    ep = GnssEpoch(
        unix_time_s=1715774401.0,
        gps_week=2314,
        gps_tow_s=302419.0,
        obs=(RawSatObs(SYS_GPS, 3, 0, 2.2e7, -500.0, 43.0),),
    )
    imu = ImuSample(1715774401.005, np.array([0.0, 0.0, 9.8]), np.array([0.0, 0.0, 0.01]))
    out = tmp_path / "sample.mcap"
    summary = write_rinex_epochs_to_mcap([ep], out, imu_samples=[imu])

    assert summary.profile == "ros2"
    assert summary.crc_valid
    assert summary.message_count == 2
    assert summary.topics["/gnss/obs"] == ("fgo_integrity_msgs/msg/GnssObsArray", 1)
    assert summary.topics["/imu/data"] == ("sensor_msgs/msg/Imu", 1)

    gnss_msgs = read_gnss_mcap(out)
    imu_msgs = read_imu_mcap(out)
    assert len(gnss_msgs) == 1
    assert gnss_msgs[0].epoch.obs[0].prn == 3
    assert len(imu_msgs) == 1
    assert math.isclose(float(imu_msgs[0].accel_mps2[2]), 9.8, abs_tol=1e-9)


def test_novatel_gt2tum_and_yaw_check(tmp_path: Path) -> None:
    # Drive straight East at ~5 m/s -> NovAtel azimuth = 90 deg, ENU yaw = 0 deg
    lines = ["# timestamp lat_deg lon_deg alt_m roll_deg pitch_deg azimuth_deg"]
    lat0 = 22.3027
    lon0 = 114.1772
    dlon_per_s = 5.0 / (111320.0 * math.cos(math.radians(lat0)))
    for i in range(15):
        t = 100.0 + i * 0.5
        lon = lon0 + (i * 0.5) * dlon_per_s
        lines.append(f"{t:.3f} {lat0:.8f} {lon:.8f} 12.0 0.0 0.0 90.0")
    span_path = tmp_path / "span.txt"
    span_path.write_text("\n".join(lines), encoding="utf-8")

    gt = parse_novatel_span_txt(span_path)
    assert gt.yaw_check.passed
    assert gt.yaw_check.p95_abs_error_deg < 2.0

    tum_path = tmp_path / "gt_enu.tum"
    write_tum_file(tum_path, gt.timestamps_s, gt.pos_enu_m, gt.quat_xyzw)
    t_r, p_r, q_r = read_tum_file(tum_path)
    np.testing.assert_allclose(t_r, gt.timestamps_s, atol=1e-6)
    np.testing.assert_allclose(p_r, gt.pos_enu_m, atol=1e-5)
    np.testing.assert_allclose(q_r, gt.quat_xyzw, atol=1e-7)


def test_gvins_ros1_bag_to_mcap_and_rtk_mask(tmp_path: Path) -> None:
    epochs = [
        GnssEpoch(
            unix_time_s=1715774400.0,
            gps_week=2314,
            gps_tow_s=302418.0,
            obs=(
                RawSatObs(SYS_GPS, 4, 0, 2.1e7, -200.0, 44.0),
                RawSatObs(SYS_GAL, 12, 0, 2.4e7, 300.0, 40.0),
            ),
        )
    ]
    pvt = [
        RtkPvtSample(1715774400.0, 22.3, 114.2, 10.0, carr_soln=2, h_acc_m=0.02, vel_e_mps=3.0),
        RtkPvtSample(1715774400.1, 22.3, 114.2, 10.0, carr_soln=1, h_acc_m=0.02),  # float: drop
        RtkPvtSample(1715774400.2, 22.3, 114.2, 10.0, carr_soln=2, h_acc_m=0.12),  # high std: drop
        RtkPvtSample(1715774400.3, 22.3, 114.2001, 10.0, carr_soln=2, h_acc_m=0.03, vel_e_mps=3.0),
    ]
    imu = [ImuSample(1715774400.01, np.array([0.0, 0.0, 9.81]), np.array([0.0, 0.0, 0.0]))]

    bag_path = tmp_path / "gvins_fixture.bag"
    mcap_path = tmp_path / "gvins.mcap"
    tum_path = tmp_path / "gvins_gt.tum"
    write_minimal_gvins_ros1_bag(bag_path, epochs, pvt, imu_samples=imu, compress_bz2=True)

    summary = convert_gvins_bag_to_mcap(bag_path, mcap_path, out_gt_tum=tum_path)
    assert summary.num_gnss_epochs == 1
    assert summary.num_imu_samples == 1
    assert summary.pvt_total == 4
    assert summary.pvt_rtk_fixed == 2  # only carr_soln == 2 and h_acc < 0.05 m kept
    assert summary.mcap_summary.crc_valid

    gt_t, _, _ = read_tum_file(tum_path)
    assert gt_t.size == 2


def test_gnss_comm_wire_decoders() -> None:
    import struct

    # GnssPVTSolnMsg
    pvt_bytes = struct.pack(
        "<IdBBBBBddddddddddd",
        2140,
        344247.0,
        3,
        1,
        1,
        2,
        31,
        22.335,
        114.264,
        130.7,
        132.1,
        0.014,
        0.01,
        1.17,
        -0.17,
        1.27,
        0.08,
        0.055,
    )
    pvt = decode_gnss_comm_pvt(pvt_bytes)
    assert pvt.carr_soln == 2
    assert pvt.h_acc_m == pytest.approx(0.014)
    assert pvt.vel_e_mps == pytest.approx(1.27)

    # GnssEphemMsg (252 bytes) for Galileo sat=74 -> prn=15
    ep_bytes = struct.pack(
        "<IIdIdIddIIIII" + "d" * 23,
        74,
        2140,
        343000.0,
        2140,
        343800.0,
        2140,
        343800.0,
        343800.0,
        2140,
        10,
        10,
        0,
        0,
        2.0,
        29.6e6,
        0.0004,
        0.99,
        0.1,
        0.2,
        0.3,
        1e-9,
        -1e-9,
        1e-10,
        1e-6,
        2e-6,
        100.0,
        -100.0,
        1e-7,
        -1e-7,
        1e-4,
        1e-12,
        0.0,
        -1e-9,
        0.0,
        0.0,
        0.0,
    )
    ep = decode_gnss_comm_ephem(ep_bytes)
    assert ep is not None
    assert ep.sys == SYS_GAL
    assert ep.prn == 15
    assert ep.sqrt_a == pytest.approx(29.6e6**0.5)
    assert ep.af0 == pytest.approx(1e-4)

    # GnssMeasMsg: 1 GPS sat=24 (L2+L1) + 1 GLO sat=45 (skipped)
    def pack_obs(sat: int, freqs: list[float], pr: list[float], dopp: list[float]) -> bytes:
        def arr_d(xs: list[float]) -> bytes:
            return struct.pack("<I", len(xs)) + struct.pack(f"<{len(xs)}d", *xs)

        def arr_b(xs: list[int]) -> bytes:
            return struct.pack("<I", len(xs)) + struct.pack(f"<{len(xs)}B", *xs)

        n = len(freqs)
        return (
            struct.pack("<IdI", 2140, 344254.9, sat)
            + arr_d(freqs)
            + arr_d([43.0] * n)
            + arr_b([0] * n)
            + arr_b([0] * n)
            + arr_d(pr)
            + arr_d([1.0] * n)
            + arr_d([0.0] * n)
            + arr_d([0.0] * n)
            + arr_d(dopp)
            + arr_d([0.1] * n)
            + arr_b([0] * n)
        )

    meas_bytes = (
        struct.pack("<I", 2)
        + pack_obs(24, [1227.6e6, 1575.42e6], [21.45e6, 21.45e6 + 1.6], [188.4, 241.35])
        + pack_obs(45, [1602.0e6], [20.0e6], [500.0])
    )
    ep_m = decode_gnss_comm_meas(meas_bytes)
    assert len(ep_m.obs) == 1
    assert ep_m.obs[0].sys == SYS_GPS
    assert ep_m.obs[0].prn == 24
    assert ep_m.obs[0].pseudorange_m == pytest.approx(21.45e6 + 1.6)
    assert ep_m.obs[0].doppler_hz == pytest.approx(241.35)
