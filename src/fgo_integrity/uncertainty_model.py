"""Grey-box tabular MLP uncertainty & fault-prior predictor with ONNX opset-13 I/O (M05).

Clean-room Apache-2.0 implementation (Invariant I7). Predicts per-satellite
``(raw_log_sigma_infl, logit_p_fault)`` from online GNSS features, enforces
monotone physical lower bounds (Invariant I3), exports/loads standard ONNX
opset-13 ``Gemm`` + ``Relu``/``Tanh`` protobufs without heavy dependencies,
and calibrates frozen offline split-conformal scales ``s >= 1.0`` (Invariant I5).
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml  # type: ignore[import-untyped]
from numpy.typing import NDArray
from scipy.optimize import minimize

from fgo_integrity.araim import ARAIMConfig, compute_araim_pl
from fgo_integrity.clamping import (
    clamp_conformal_scale,
    clamp_ml_predictions,
    elevation_sigma_floor,
)

Float64Array = NDArray[np.float64]
Float32Array = NDArray[np.float32]

DEFAULT_FEATURE_NAMES: tuple[str, ...] = (
    "elevation_deg",
    "sin_el",
    "cn0_tilde_dbhz",
    "pr_prior_innov_m",
    "abs_pr_prior_innov_m",
    "doppler_prior_innov_mps",
    "abs_doppler_prior_innov_mps",
    "lock_count",
    "constellation_id",
    "n_sats_epoch",
)


@dataclass(frozen=True)
class PhysicalFloorConfig:
    """Monotone physical lower/upper bounds for ML uncertainty & fault priors (I3)."""

    sigma0: float = 1.0
    a: float = 0.3
    b: float = 0.3
    min_el_deg: float = 5.0
    sigma_max_m: float = 100.0
    p_fault_min: float = 1e-5
    p_fault_max: float = 1e-2


@dataclass(frozen=True)
class MLPWeights:
    """Float32 dense MLP layers ``[(W_l, b_l), ...]`` with ``W_l`` shape ``(out, in)``."""

    layers: tuple[tuple[Float32Array, Float32Array], ...]
    activation: str = "Relu"

    def __post_init__(self) -> None:
        if not self.layers:
            raise ValueError("MLPWeights must contain at least one layer.")
        if self.activation not in ("Relu", "Tanh"):
            raise ValueError(f"Unsupported activation '{self.activation}'; expected Relu or Tanh.")
        for idx, (w, b) in enumerate(self.layers):
            if w.ndim != 2 or b.ndim != 1 or w.shape[0] != b.shape[0]:
                raise ValueError(f"Invalid layer {idx} shapes: W={w.shape}, b={b.shape}.")
            if idx > 0 and w.shape[1] != self.layers[idx - 1][0].shape[0]:
                prev_out = self.layers[idx - 1][0].shape[0]
                raise ValueError(f"Layer {idx} input dim {w.shape[1]} != prev output {prev_out}.")

    @property
    def input_dim(self) -> int:
        """Return input feature dimension ``D``."""
        return int(self.layers[0][0].shape[1])

    @property
    def output_dim(self) -> int:
        """Return output dimension (2: log_sigma_infl, logit_p_fault)."""
        return int(self.layers[-1][0].shape[0])

    def forward(self, x: NDArray[np.floating[Any]]) -> Float32Array:
        """Evaluate ``Gemm(transB=1) -> Act -> ... -> Gemm`` in float32."""
        h: Float32Array = np.asarray(x, dtype=np.float32)
        if h.ndim == 1:
            h = h[np.newaxis, :]
        n_layers = len(self.layers)
        for idx, (w, b) in enumerate(self.layers):
            with np.errstate(over="ignore", invalid="ignore"):
                h = h @ np.asarray(w, dtype=np.float32).T + np.asarray(b, dtype=np.float32)
            if idx < n_layers - 1:
                if self.activation == "Relu":
                    # Preserve NaN while zeroing negative values (matches ONNX Relu).
                    h = np.where(np.isnan(h), np.float32(np.nan), np.maximum(h, np.float32(0.0)))
                else:
                    h = np.tanh(h).astype(np.float32)
        return h


def fold_standardization_into_weights(
    weights: MLPWeights,
    feature_mean: NDArray[np.floating[Any]],
    feature_std: NDArray[np.floating[Any]],
) -> MLPWeights:
    """Fold ``(x - mean) / std`` into layer-0 ``Gemm`` so ONNX accepts raw float32 features."""
    mean = np.asarray(feature_mean, dtype=np.float64)
    std = np.maximum(np.asarray(feature_std, dtype=np.float64), 1e-6)
    w0, b0 = weights.layers[0]
    w0_f64 = np.asarray(w0, dtype=np.float64)
    b0_f64 = np.asarray(b0, dtype=np.float64)
    w0_eff = (w0_f64 / std[np.newaxis, :]).astype(np.float32)
    b0_eff = (b0_f64 - w0_f64 @ (mean / std)).astype(np.float32)
    new_layers = ((w0_eff, b0_eff), *weights.layers[1:])
    return MLPWeights(layers=new_layers, activation=weights.activation)


def decode_and_clamp_predictions(
    raw_outputs: NDArray[np.floating[Any]],
    el_rad: NDArray[np.floating[Any]],
    *,
    floor: PhysicalFloorConfig | None = None,
) -> tuple[Float64Array, Float64Array]:
    """Map raw ``[log_sigma_infl, logit_p_fault]`` to monotone-clamped physical params (I3)."""
    cfg = floor if floor is not None else PhysicalFloorConfig()
    raw = np.asarray(raw_outputs, dtype=np.float64)
    if raw.ndim == 1:
        raw = raw[np.newaxis, :]
    el = np.asarray(el_rad, dtype=np.float64)
    el_safe = np.where(np.isfinite(el), el, np.deg2rad(cfg.min_el_deg))
    sig_floor = elevation_sigma_floor(
        el_safe, sigma0=cfg.sigma0, a=cfg.a, b=cfg.b, min_el_deg=cfg.min_el_deg
    )

    r0 = raw[:, 0]
    r1 = raw[:, 1]
    sig_raw = np.where(
        np.isfinite(r0) & np.isfinite(el),
        sig_floor * np.exp(np.clip(np.where(np.isfinite(r0), r0, 0.0), -20.0, 20.0)),
        np.nan,
    )
    pf_raw = np.where(
        np.isfinite(r1),
        1.0 / (1.0 + np.exp(-np.clip(np.where(np.isfinite(r1), r1, 0.0), -40.0, 40.0))),
        np.nan,
    )
    return clamp_ml_predictions(
        sig_raw,
        pf_raw,
        el_safe,
        sigma0=cfg.sigma0,
        a=cfg.a,
        b=cfg.b,
        sigma_max_m=cfg.sigma_max_m,
        p_fault_min=cfg.p_fault_min,
        p_fault_max=cfg.p_fault_max,
    )


@dataclass(frozen=True)
class UncertaintyModel:
    """Complete M05 grey-box uncertainty & fault-prior model (raw-input folded MLP)."""

    weights: MLPWeights
    feature_names: tuple[str, ...]
    feature_mean: Float64Array
    feature_std: Float64Array
    floor: PhysicalFloorConfig = PhysicalFloorConfig()
    model_name: str = "uncert_ublox_mit"
    provenance: str = "UrbanNav-HK Medium-Urban-1 (MIT) + M03 synthetic attacks"
    cn0_p95_open_sky_dbhz: float = 42.0

    def predict_raw(self, x_raw: NDArray[np.floating[Any]]) -> Float32Array:
        """Predict raw ``[log_sigma_infl, logit_p_fault]`` from raw float32 features."""
        return self.weights.forward(x_raw)

    def predict_clamped(
        self, x_raw: NDArray[np.floating[Any]], el_rad: NDArray[np.floating[Any]]
    ) -> tuple[Float64Array, Float64Array]:
        """Predict monotone-clamped ``(sigma_hat_m, p_fault_hat)`` satisfying Invariant I3."""
        return decode_and_clamp_predictions(self.predict_raw(x_raw), el_rad, floor=self.floor)


# ---------------------------------------------------------------------------
# Pure-Python standard ONNX opset-13 protobuf emitter & reader (Apache-2.0)
# ---------------------------------------------------------------------------

_ONNX_FLOAT = 1
_ATTR_FLOAT = 1
_ATTR_INT = 2


def _pb_varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = val & 0x7F
        val >>= 7
        if val:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _pb_tag(field: int, wire: int) -> bytes:
    return _pb_varint((field << 3) | wire)


def _pb_int(field: int, val: int) -> bytes:
    return _pb_tag(field, 0) + _pb_varint(val)


def _pb_bytes(field: int, payload: bytes) -> bytes:
    return _pb_tag(field, 2) + _pb_varint(len(payload)) + payload


def _pb_str(field: int, text: str) -> bytes:
    return _pb_bytes(field, text.encode("utf-8"))


def _pb_float(field: int, val: float) -> bytes:
    return _pb_tag(field, 5) + struct.pack("<f", float(val))


def _encode_tensor_proto(name: str, arr: Float32Array) -> bytes:
    a = np.ascontiguousarray(arr, dtype="<f4")
    parts = [_pb_int(1, int(d)) for d in a.shape]
    parts.append(_pb_int(2, _ONNX_FLOAT))
    parts.append(_pb_str(8, name))
    parts.append(_pb_bytes(9, a.tobytes()))
    return b"".join(parts)


def _encode_value_info(name: str, dim_cols: int) -> bytes:
    dim0 = _pb_str(2, "N")
    dim1 = _pb_int(1, dim_cols)
    shape = _pb_bytes(1, dim0) + _pb_bytes(1, dim1)
    tensor_type = _pb_int(1, _ONNX_FLOAT) + _pb_bytes(2, shape)
    type_proto = _pb_bytes(1, tensor_type)
    return _pb_str(1, name) + _pb_bytes(2, type_proto)


def _encode_attr_float(name: str, val: float) -> bytes:
    return _pb_str(1, name) + _pb_float(2, val) + _pb_int(20, _ATTR_FLOAT)


def _encode_attr_int(name: str, val: int) -> bytes:
    return _pb_str(1, name) + _pb_int(3, val) + _pb_int(20, _ATTR_INT)


def _encode_node(
    op_type: str,
    name: str,
    inputs: list[str],
    outputs: list[str],
    attrs: list[bytes] | None = None,
) -> bytes:
    parts = [_pb_str(1, x) for x in inputs]
    parts.extend(_pb_str(2, y) for y in outputs)
    parts.append(_pb_str(3, name))
    parts.append(_pb_str(4, op_type))
    if attrs:
        parts.extend(_pb_bytes(5, a) for a in attrs)
    return b"".join(parts)


def serialize_mlp_to_onnx_bytes(
    weights: MLPWeights,
    *,
    model_name: str = "uncert_ublox_mit",
    doc_string: str = "fgo_integrity M05 grey-box uncertainty MLP (Apache-2.0)",
) -> bytes:
    """Serialize an ``MLPWeights`` network to standard ONNX opset-13 protobuf bytes."""
    nodes: list[bytes] = []
    inits: list[bytes] = []
    prev_tensor = "features"
    n_layers = len(weights.layers)
    gemm_attrs = [
        _encode_attr_float("alpha", 1.0),
        _encode_attr_float("beta", 1.0),
        _encode_attr_int("transB", 1),
    ]
    for idx, (w, b) in enumerate(weights.layers):
        w_name = f"W{idx}"
        b_name = f"b{idx}"
        inits.append(_encode_tensor_proto(w_name, w))
        inits.append(_encode_tensor_proto(b_name, b))
        is_last = idx == n_layers - 1
        out_gemm = "predictions" if is_last else f"h{idx}_pre"
        nodes.append(
            _encode_node("Gemm", f"fc{idx}", [prev_tensor, w_name, b_name], [out_gemm], gemm_attrs)
        )
        if not is_last:
            out_act = f"h{idx}"
            nodes.append(_encode_node(weights.activation, f"act{idx}", [out_gemm], [out_act]))
            prev_tensor = out_act

    graph_parts = [_pb_bytes(1, n) for n in nodes]
    graph_parts.append(_pb_str(2, model_name))
    graph_parts.extend(_pb_bytes(5, t) for t in inits)
    graph_parts.append(_pb_bytes(11, _encode_value_info("features", weights.input_dim)))
    graph_parts.append(_pb_bytes(12, _encode_value_info("predictions", weights.output_dim)))
    graph_bytes = b"".join(graph_parts)

    opset_bytes = _pb_str(1, "") + _pb_int(2, 13)
    model_parts = [
        _pb_int(1, 8),
        _pb_str(2, "fgo_integrity"),
        _pb_str(3, "1.0.0"),
        _pb_str(4, "ai.fgo_integrity"),
        _pb_int(5, 1),
        _pb_str(6, doc_string),
        _pb_bytes(7, graph_bytes),
        _pb_bytes(8, opset_bytes),
    ]
    return b"".join(model_parts)


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    shift = 0
    val = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    raise ValueError("Truncated protobuf varint.")


def _iter_pb_fields(buf: bytes) -> list[tuple[int, int, int | bytes]]:
    pos = 0
    fields: list[tuple[int, int, int | bytes]] = []
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire = tag & 0x7
        if wire == 0:
            val, pos = _read_varint(buf, pos)
            fields.append((field_num, wire, val))
        elif wire == 1:
            fields.append((field_num, wire, buf[pos : pos + 8]))
            pos += 8
        elif wire == 2:
            length, pos = _read_varint(buf, pos)
            fields.append((field_num, wire, buf[pos : pos + length]))
            pos += length
        elif wire == 5:
            fields.append((field_num, wire, buf[pos : pos + 4]))
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire}.")
    return fields


def _decode_tensor_proto(buf: bytes) -> tuple[str, Float32Array]:
    dims: list[int] = []
    name = ""
    raw_data = b""
    float_data: list[float] = []
    for fnum, wire, val in _iter_pb_fields(buf):
        if fnum == 1 and wire == 0 and isinstance(val, int):
            dims.append(val)
        elif fnum == 1 and wire == 2 and isinstance(val, bytes):
            p = 0
            while p < len(val):
                d, p = _read_varint(val, p)
                dims.append(d)
        elif fnum == 4 and wire == 5 and isinstance(val, bytes):
            float_data.append(struct.unpack("<f", val)[0])
        elif fnum == 4 and wire == 2 and isinstance(val, bytes):
            float_data.extend(np.frombuffer(val, dtype="<f4").tolist())
        elif fnum == 8 and isinstance(val, bytes):
            name = val.decode("utf-8")
        elif fnum == 9 and isinstance(val, bytes):
            raw_data = val
    arr = (
        np.frombuffer(raw_data, dtype="<f4").copy()
        if raw_data
        else np.asarray(float_data, dtype=np.float32)
    )
    return name, arr.reshape(tuple(dims))


def parse_mlp_from_onnx_bytes(data: bytes) -> MLPWeights:
    """Parse ONNX opset-13 ``Gemm`` + ``Relu``/``Tanh`` protobuf into ``MLPWeights``."""
    graph_buf = b""
    for fnum, _wire, val in _iter_pb_fields(data):
        if fnum == 7 and isinstance(val, bytes):
            graph_buf = val
            break
    if not graph_buf:
        raise ValueError("ONNX ModelProto missing GraphProto.")

    tensors: dict[str, Float32Array] = {}
    gemm_nodes: list[tuple[str, str]] = []
    activation = "Relu"
    for fnum, _wire, val in _iter_pb_fields(graph_buf):
        if fnum == 5 and isinstance(val, bytes):
            tname, tarr = _decode_tensor_proto(val)
            tensors[tname] = tarr
        elif fnum == 1 and isinstance(val, bytes):
            n_inputs: list[str] = []
            op_type = ""
            for nf, _nw, nv in _iter_pb_fields(val):
                if nf == 1 and isinstance(nv, bytes):
                    n_inputs.append(nv.decode("utf-8"))
                elif nf == 4 and isinstance(nv, bytes):
                    op_type = nv.decode("utf-8")
            if op_type == "Gemm" and len(n_inputs) >= 3:
                gemm_nodes.append((n_inputs[1], n_inputs[2]))
            elif op_type in ("Relu", "Tanh"):
                activation = op_type

    layers = tuple((tensors[w_name], tensors[b_name]) for w_name, b_name in gemm_nodes)
    return MLPWeights(layers=layers, activation=activation)


def export_mlp_to_onnx(
    weights: MLPWeights,
    path: str | Path,
    *,
    model_name: str = "uncert_ublox_mit",
    doc_string: str = "fgo_integrity M05 grey-box uncertainty MLP (Apache-2.0)",
) -> Path:
    """Write ``weights`` to a standard ONNX opset-13 ``.onnx`` file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(
        serialize_mlp_to_onnx_bytes(weights, model_name=model_name, doc_string=doc_string)
    )
    return out


def load_mlp_from_onnx(path: str | Path) -> MLPWeights:
    """Load an ONNX opset-13 MLP ``.onnx`` file into ``MLPWeights``."""
    return parse_mlp_from_onnx_bytes(Path(path).read_bytes())


def run_onnx_mlp(path: str | Path, x_raw: NDArray[np.floating[Any]]) -> Float32Array:
    """Run ONNX inference using ``onnxruntime`` when installed, else clean-room ONNX parser."""
    x_f32 = np.ascontiguousarray(x_raw, dtype=np.float32)
    if x_f32.ndim == 1:
        x_f32 = x_f32[np.newaxis, :]
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        out_arr = sess.run(None, {in_name: x_f32})[0]
        return np.asarray(out_arr, dtype=np.float32)
    except ImportError:
        return load_mlp_from_onnx(path).forward(x_f32)


# ---------------------------------------------------------------------------
# Prior-conditioned NLL + Cholesky-damped diff-GN + fault-prior L-BFGS trainer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters for deterministic M05 uncertainty & fault-prior MLP training."""

    hidden_dims: tuple[int, ...] = (32, 16)
    activation: str = "Relu"
    seed: int = 42
    l2_reg: float = 2e-3
    gn_weight: float = 0.05
    fault_weight: float = 1.0
    student_t_nu: float = 2.0
    gn_student_t_nu: float = 4.0
    neg_log_infl_penalty: float = 0.05
    residual_cap_m: float = 100.0
    max_iter: int = 250
    prior_precision_pos: float = 0.04
    prior_precision_clk: float = 1e-4
    damping_eps: float = 1e-6


@dataclass(frozen=True)
class TrainMetrics:
    """Training summary statistics."""

    total_loss: float
    obs_nll: float
    gn_nll: float
    fault_bce: float
    mean_sigma_clean_m: float
    mean_sigma_fault_m: float
    mean_pf_clean: float
    mean_pf_fault: float
    n_iter: int
    converged: bool


def _pack_params(layers: list[tuple[Float64Array, Float64Array]]) -> Float64Array:
    return np.concatenate([np.concatenate([w.ravel(), b.ravel()]) for w, b in layers])


def _unpack_params(
    theta: Float64Array, shapes: list[tuple[int, int]]
) -> list[tuple[Float64Array, Float64Array]]:
    layers: list[tuple[Float64Array, Float64Array]] = []
    pos = 0
    for out_d, in_d in shapes:
        w_size = out_d * in_d
        w = theta[pos : pos + w_size].reshape((out_d, in_d))
        pos += w_size
        b = theta[pos : pos + out_d]
        pos += out_d
        layers.append((w, b))
    return layers


def compute_prior_conditioned_gn_loss_and_grad(
    log_sigma_infl: Float64Array,
    sigma_floor: Float64Array,
    r_gt: Float64Array,
    los_enu: Float64Array,
    epoch_ids: NDArray[np.int64],
    *,
    prior_precision_pos: float = 0.04,
    prior_precision_clk: float = 1e-4,
    damping_eps: float = 1e-6,
    residual_cap_m: float = 100.0,
    student_t_nu: float = 4.0,
) -> tuple[float, Float64Array]:
    """Cholesky-damped prior-conditioned diff-GN position NLL & exact gradient (SPEC.md §5).

    Per epoch ``k`` solves ``Lambda_k = Lambda_prior + H_k^T W_k H_k + eps I``
    via Cholesky (never singular even when ``n_sat < 4``) and differentiates
    the Student-t (or Gaussian when ``student_t_nu <= 0``) position NLL
    w.r.t. ``log_sigma_infl``.
    """
    n_obs = log_sigma_infl.shape[0]
    grad = np.zeros(n_obs, dtype=np.float64)
    if n_obs == 0:
        return 0.0, grad

    r_cap = np.clip(r_gt, -residual_cap_m, residual_cap_m)
    log_clamped = np.clip(log_sigma_infl, -4.0, 6.0)
    sigma = sigma_floor * np.exp(log_clamped)
    w_all = 1.0 / np.square(np.maximum(sigma, 1e-6))

    lam_prior = np.diag(
        [
            prior_precision_pos + damping_eps,
            prior_precision_pos + damping_eps,
            prior_precision_pos + damping_eps,
            prior_precision_clk + damping_eps,
        ]
    )

    _, inv_ep = np.unique(epoch_ids, return_inverse=True)
    n_ep = int(np.max(inv_ep)) + 1
    H_all = np.hstack([-los_enu, np.ones((n_obs, 1), dtype=np.float64)])  # (N, 4)

    # Vectorized accumulation of per-epoch (E, 4, 4) information & (E, 4) RHS.
    lam = np.broadcast_to(lam_prior, (n_ep, 4, 4)).copy()
    hh_w = w_all[:, None, None] * (H_all[:, :, None] * H_all[:, None, :])  # (N, 4, 4)
    np.add.at(lam, inv_ep, hh_w)
    lam = 0.5 * (lam + np.swapaxes(lam, 1, 2))

    rhs = np.zeros((n_ep, 4), dtype=np.float64)
    np.add.at(rhs, inv_ep, (w_all * r_cap)[:, None] * H_all)

    # Batched Cholesky solve for both dx (E, 4) and cov = lam^{-1} (E, 4, 4).
    chol_lam = np.linalg.cholesky(lam)  # (E, 4, 4)
    eye4 = np.broadcast_to(np.eye(4, dtype=np.float64), (n_ep, 4, 4))
    rhs_aug = np.concatenate([rhs[:, :, None], eye4], axis=2)  # (E, 4, 5)
    y_aug = np.linalg.solve(chol_lam, rhs_aug)
    sol_aug = np.linalg.solve(np.swapaxes(chol_lam, 1, 2), y_aug)
    dx_ep = sol_aug[:, :, 0]  # (E, 4)
    cov_ep = sol_aug[:, :, 1:]  # (E, 4, 4)

    P_pos = 0.5 * (cov_ep[:, :3, :3] + np.swapaxes(cov_ep[:, :3, :3], 1, 2)) + 1e-9 * np.eye(
        3, dtype=np.float64
    )
    chol_p = np.linalg.cholesky(P_pos)  # (E, 3, 3)
    e_pos = dx_ep[:, :3]  # (E, 3)
    q_vec = np.linalg.solve(np.swapaxes(chol_p, 1, 2), np.linalg.solve(chol_p, e_pos[:, :, None]))[
        :, :, 0
    ]  # (E, 3)
    logdet = 2.0 * np.sum(np.log(np.diagonal(chol_p, axis1=1, axis2=2)), axis=1)  # (E,)
    d2_ep = np.sum(e_pos * q_vec, axis=1)  # (E,)
    if student_t_nu > 0.0:
        quad_loss = 0.5 * (student_t_nu + 3.0) * np.log1p(d2_ep / student_t_nu)
        gamma_ep = (student_t_nu + 3.0) / (student_t_nu + d2_ep)
    else:
        quad_loss = 0.5 * d2_ep
        gamma_ep = np.ones(n_ep, dtype=np.float64)
    total_loss = float(np.mean(quad_loss + 0.5 * logdet))

    # Batched adjoint per observation:
    # g_i = (cov[ep] @ h_i)[:3], nu_i = r_i - h_i^T dx[ep]
    cov_obs = cov_ep[inv_ep]  # (N, 4, 4)
    g_obs = np.einsum("nij,nj->ni", cov_obs[:, :3, :], H_all)  # (N, 3)
    nu_obs = r_cap - np.sum(H_all * dx_ep[inv_ep], axis=1)  # (N,)
    qg_obs = np.sum(q_vec[inv_ep] * g_obs, axis=1)  # (N,)

    # Compute P_pos^{-1} (E, 3, 3) once per epoch for g_i^T P^{-1} g_i.
    eye3 = np.broadcast_to(np.eye(3, dtype=np.float64), (n_ep, 3, 3))
    p_inv_ep = np.linalg.solve(
        np.swapaxes(chol_p, 1, 2), np.linalg.solve(chol_p, eye3)
    )  # (E, 3, 3)
    g_pinv_g = np.einsum("ni,nij,nj->n", g_obs, p_inv_ep[inv_ep], g_obs)

    gamma_obs = gamma_ep[inv_ep]
    dL_dw = gamma_obs * (nu_obs * qg_obs + 0.5 * (qg_obs**2)) - 0.5 * g_pinv_g
    in_range = (log_sigma_infl > -4.0) & (log_sigma_infl < 6.0)
    grad = np.where(in_range, dL_dw * (-2.0 * w_all), 0.0) / float(n_ep)
    return total_loss, grad


def train_uncertainty_model(
    x_train: NDArray[np.floating[Any]],
    r_gt_train: NDArray[np.floating[Any]],
    el_rad_train: NDArray[np.floating[Any]],
    is_fault_train: NDArray[np.bool_] | NDArray[np.integer[Any]],
    *,
    feature_names: tuple[str, ...] = DEFAULT_FEATURE_NAMES,
    floor: PhysicalFloorConfig | None = None,
    cfg: TrainConfig | None = None,
    epoch_ids: NDArray[np.int64] | None = None,
    los_enu: NDArray[np.floating[Any]] | None = None,
    sample_weights: NDArray[np.floating[Any]] | None = None,
    cn0_p95_open_sky_dbhz: float = 42.0,
    model_name: str = "uncert_ublox_mit",
    provenance: str = "UrbanNav-HK Medium-Urban-1 (MIT) + M03 synthetic attacks",
) -> tuple[UncertaintyModel, TrainMetrics]:
    """Train a deterministic prior-conditioned NLL + fault-prior tabular MLP."""
    fl = floor if floor is not None else PhysicalFloorConfig()
    tc = cfg if cfg is not None else TrainConfig()

    X = np.asarray(x_train, dtype=np.float64)
    r_gt = np.asarray(r_gt_train, dtype=np.float64)
    el_rad = np.asarray(el_rad_train, dtype=np.float64)
    y_fault = np.asarray(is_fault_train, dtype=np.float64).clip(0.0, 1.0)
    n_obs, in_dim = X.shape
    if n_obs < 8:
        raise ValueError("Need at least 8 observations to train UncertaintyModel.")

    w_obs = (
        np.ones(n_obs, dtype=np.float64)
        if sample_weights is None
        else np.maximum(np.asarray(sample_weights, dtype=np.float64), 0.0)
    )
    w_sum = float(np.sum(w_obs))
    if w_sum <= 0.0:
        raise ValueError("sample_weights must have positive sum.")
    w_norm = w_obs * (float(n_obs) / w_sum)

    feat_mean = np.mean(X, axis=0)
    feat_std = np.maximum(np.std(X, axis=0), 1e-6)
    Z = (X - feat_mean) / feat_std

    sig_floor = elevation_sigma_floor(
        el_rad, sigma0=fl.sigma0, a=fl.a, b=fl.b, min_el_deg=fl.min_el_deg
    )
    r_cap = np.clip(r_gt, -tc.residual_cap_m, tc.residual_cap_m)
    r_sq_target = np.maximum(r_cap**2, sig_floor**2)
    t_pf = fl.p_fault_min + (fl.p_fault_max - fl.p_fault_min) * y_fault
    pf_scale = 1.0 / max(fl.p_fault_max, 1e-4)
    nu_obs = tc.student_t_nu

    use_gn = tc.gn_weight > 0.0 and epoch_ids is not None and los_enu is not None
    ep_arr = np.asarray(epoch_ids, dtype=np.int64) if epoch_ids is not None else None
    los_arr = np.asarray(los_enu, dtype=np.float64) if los_enu is not None else None

    dims = (in_dim, *tc.hidden_dims, 2)
    shapes = [(dims[i + 1], dims[i]) for i in range(len(dims) - 1)]
    rng = np.random.default_rng(tc.seed)
    init_layers: list[tuple[Float64Array, Float64Array]] = []
    for idx, (out_d, in_d) in enumerate(shapes):
        scale = np.sqrt(2.0 / in_d) if idx < len(shapes) - 1 else 0.05
        w = rng.normal(0.0, scale, size=(out_d, in_d))
        b = np.zeros(out_d, dtype=np.float64)
        if idx == len(shapes) - 1:
            b[0] = 0.5
            p0 = float(np.clip(np.mean(t_pf), fl.p_fault_min, fl.p_fault_max))
            b[1] = float(np.log(p0 / (1.0 - p0)))
        init_layers.append((w, b))
    theta0 = _pack_params(init_layers)
    inv_n = 1.0 / float(n_obs)

    def loss_and_grad(theta: Float64Array) -> tuple[float, Float64Array]:
        layers = _unpack_params(theta, shapes)
        acts: list[Float64Array] = [Z]
        pre_acts: list[Float64Array] = []
        h = Z
        n_l = len(layers)
        for idx, (w, b) in enumerate(layers):
            pre = h @ w.T + b
            pre_acts.append(pre)
            if idx < n_l - 1:
                h = np.maximum(pre, 0.0) if tc.activation == "Relu" else np.tanh(pre)
                acts.append(h)
            else:
                h = pre

        o0 = h[:, 0]
        o1 = h[:, 1]
        o0_c = np.clip(o0, -4.0, 6.0)
        sig_sq = np.square(sig_floor) * np.exp(2.0 * o0_c)
        if nu_obs > 0.0:
            nll_vec = 0.5 * (nu_obs + 1.0) * np.log1p(r_sq_target / (nu_obs * sig_sq)) + o0_c
            d_nll = 1.0 - (nu_obs + 1.0) * r_sq_target / (nu_obs * sig_sq + r_sq_target)
        else:
            nll_vec = 0.5 * (r_sq_target / sig_sq + 2.0 * o0_c)
            d_nll = 1.0 - r_sq_target / sig_sq
        neg_pen = tc.neg_log_infl_penalty * np.square(np.minimum(o0, 0.0))
        obs_loss = float(np.mean(w_norm * (nll_vec + neg_pen)))

        d_o0 = (
            inv_n
            * w_norm
            * (
                np.where((o0 > -4.0) & (o0 < 6.0), d_nll, 0.0)
                + 2.0 * tc.neg_log_infl_penalty * np.minimum(o0, 0.0)
            )
        )

        gn_loss = 0.0
        if use_gn and ep_arr is not None and los_arr is not None:
            gn_loss, gn_grad = compute_prior_conditioned_gn_loss_and_grad(
                o0,
                sig_floor,
                r_gt,
                los_arr,
                ep_arr,
                prior_precision_pos=tc.prior_precision_pos,
                prior_precision_clk=tc.prior_precision_clk,
                damping_eps=tc.damping_eps,
                residual_cap_m=tc.residual_cap_m,
                student_t_nu=tc.gn_student_t_nu,
            )
            d_o0 = d_o0 + tc.gn_weight * gn_grad

        o1_c = np.clip(o1, -30.0, 30.0)
        softplus_o1 = np.logaddexp(0.0, o1_c)
        pf_pred = 1.0 / (1.0 + np.exp(-o1_c))
        bce_loss = float(np.mean(w_norm * (softplus_o1 - t_pf * o1_c))) * pf_scale
        d_o1 = (
            inv_n
            * w_norm
            * tc.fault_weight
            * pf_scale
            * np.where((o1 > -30.0) & (o1 < 30.0), pf_pred - t_pf, 0.0)
        )

        d_h = np.column_stack([d_o0, d_o1])
        grad_layers: list[tuple[Float64Array, Float64Array]] = []
        reg_loss = 0.0
        for idx in range(n_l - 1, -1, -1):
            w, _b = layers[idx]
            a_prev = acts[idx]
            dw = d_h.T @ a_prev + tc.l2_reg * w
            db = np.sum(d_h, axis=0)
            reg_loss += 0.5 * tc.l2_reg * float(np.sum(w * w))
            grad_layers.append((dw, db))
            if idx > 0:
                d_prev = d_h @ w
                pre = pre_acts[idx - 1]
                if tc.activation == "Relu":
                    d_h = d_prev * (pre > 0.0)
                else:
                    d_h = d_prev * (1.0 - np.square(np.tanh(pre)))
        grad_layers.reverse()
        total = obs_loss + tc.gn_weight * gn_loss + tc.fault_weight * bce_loss + reg_loss
        return float(total), _pack_params(grad_layers)

    res = minimize(
        loss_and_grad,
        theta0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": tc.max_iter, "ftol": 1e-9},
    )
    final_layers_f32 = tuple(
        (w.astype(np.float32), b.astype(np.float32)) for w, b in _unpack_params(res.x, shapes)
    )
    std_weights = MLPWeights(layers=final_layers_f32, activation=tc.activation)
    folded_weights = fold_standardization_into_weights(std_weights, feat_mean, feat_std)
    model = UncertaintyModel(
        weights=folded_weights,
        feature_names=tuple(feature_names),
        feature_mean=feat_mean,
        feature_std=feat_std,
        floor=fl,
        model_name=model_name,
        provenance=provenance,
        cn0_p95_open_sky_dbhz=cn0_p95_open_sky_dbhz,
    )

    sig_hat, pf_hat = model.predict_clamped(X, el_rad)
    fault_mask = y_fault >= 0.5
    clean_mask = ~fault_mask
    final_total, _ = loss_and_grad(res.x)
    raw_out = model.predict_raw(X).astype(np.float64)
    o0_f = np.clip(raw_out[:, 0], -4.0, 6.0)
    sig_sq_f = np.square(sig_floor) * np.exp(2.0 * o0_f)
    if nu_obs > 0.0:
        obs_nll_val = float(
            np.mean(
                w_norm * (0.5 * (nu_obs + 1.0) * np.log1p(r_sq_target / (nu_obs * sig_sq_f)) + o0_f)
            )
        )
    else:
        obs_nll_val = float(np.mean(w_norm * 0.5 * (r_sq_target / sig_sq_f + 2.0 * o0_f)))
    gn_nll_val = 0.0
    if use_gn and ep_arr is not None and los_arr is not None:
        gn_nll_val, _ = compute_prior_conditioned_gn_loss_and_grad(
            raw_out[:, 0],
            sig_floor,
            r_gt,
            los_arr,
            ep_arr,
            prior_precision_pos=tc.prior_precision_pos,
            prior_precision_clk=tc.prior_precision_clk,
            damping_eps=tc.damping_eps,
            residual_cap_m=tc.residual_cap_m,
            student_t_nu=tc.gn_student_t_nu,
        )
    o1_f = np.clip(raw_out[:, 1], -30.0, 30.0)
    fault_bce_val = float(np.mean(np.logaddexp(0.0, o1_f) - t_pf * o1_f)) * pf_scale
    metrics = TrainMetrics(
        total_loss=final_total,
        obs_nll=obs_nll_val,
        gn_nll=gn_nll_val,
        fault_bce=fault_bce_val,
        mean_sigma_clean_m=float(np.mean(sig_hat[clean_mask])) if np.any(clean_mask) else 0.0,
        mean_sigma_fault_m=float(np.mean(sig_hat[fault_mask])) if np.any(fault_mask) else 0.0,
        mean_pf_clean=float(np.mean(pf_hat[clean_mask])) if np.any(clean_mask) else 0.0,
        mean_pf_fault=float(np.mean(pf_hat[fault_mask])) if np.any(fault_mask) else 0.0,
        n_iter=int(res.nit),
        converged=bool(res.success),
    )
    return model, metrics


# ---------------------------------------------------------------------------
# Frozen offline split-conformal calibration (I5), adversarial check (I3), I/O
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConformalCalibrationResult:
    """Frozen offline split-conformal inflation result (Invariant I5)."""

    scale_h: float
    scale_v: float
    alpha: float
    n_cal: int
    raw_quantile_h: float
    raw_quantile_v: float
    cal_h_coverage_raw: float
    cal_v_coverage_raw: float
    cal_h_coverage_scaled: float
    cal_v_coverage_scaled: float
    max_scale: float


def _finite_sample_conformal_quantile(ratios: Float64Array, alpha: float) -> float:
    n = int(ratios.size)
    if n == 0:
        raise ValueError("Calibration split must be non-empty.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"Miscoverage alpha must lie in (0, 1); got {alpha}.")
    ordered = np.sort(np.asarray(ratios, dtype=np.float64))
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    idx = min(max(rank - 1, 0), n - 1)
    return float(ordered[idx])


def calibrate_split_conformal(
    err_h: NDArray[np.floating[Any]],
    hpl_raw: NDArray[np.floating[Any]],
    err_v: NDArray[np.floating[Any]],
    vpl_raw: NDArray[np.floating[Any]],
    *,
    alpha: float = 0.05,
    max_scale: float = 10.0,
) -> ConformalCalibrationResult:
    """Calibrate frozen offline horizontal & vertical conformal scales ``s >= 1.0`` (I5)."""
    eh = np.asarray(err_h, dtype=np.float64)
    ev = np.asarray(err_v, dtype=np.float64)
    hr = np.asarray(hpl_raw, dtype=np.float64)
    vr = np.asarray(vpl_raw, dtype=np.float64)
    valid = (
        np.isfinite(eh) & np.isfinite(ev) & np.isfinite(hr) & np.isfinite(vr) & (hr > 0) & (vr > 0)
    )
    eh, ev, hr, vr = eh[valid], ev[valid], hr[valid], vr[valid]
    n_cal = int(eh.size)
    if n_cal == 0:
        raise ValueError("No valid finite calibration epochs with positive HPL/VPL.")

    ratios_h = np.maximum(eh, 0.0) / np.maximum(hr, 1e-6)
    ratios_v = np.maximum(ev, 0.0) / np.maximum(vr, 1e-6)
    raw_qh = _finite_sample_conformal_quantile(ratios_h, alpha)
    raw_qv = _finite_sample_conformal_quantile(ratios_v, alpha)

    scale_h = clamp_conformal_scale(raw_qh, min_scale=1.0, max_scale=max_scale)
    scale_v = clamp_conformal_scale(raw_qv, min_scale=1.0, max_scale=max_scale)
    return ConformalCalibrationResult(
        scale_h=scale_h,
        scale_v=scale_v,
        alpha=float(alpha),
        n_cal=n_cal,
        raw_quantile_h=raw_qh,
        raw_quantile_v=raw_qv,
        cal_h_coverage_raw=float(np.mean(eh <= hr)),
        cal_v_coverage_raw=float(np.mean(ev <= vr)),
        cal_h_coverage_scaled=float(np.mean(eh <= hr * scale_h)),
        cal_v_coverage_scaled=float(np.mean(ev <= vr * scale_v)),
        max_scale=float(max_scale),
    )


def verify_monotone_clamp_adversarial(
    model: UncertaintyModel,
    *,
    n_samples: int = 100_000,
    n_pl_trials: int = 32,
    seed: int = 2026,
) -> dict[str, Any]:
    """Adversarially verify I3 & I5 over ``n_samples`` random/NaN/Inf/extreme inputs."""
    rng = np.random.default_rng(seed)
    d = model.weights.input_dim
    x_adv = rng.uniform(-1e4, 1e4, size=(n_samples, d)).astype(np.float32)
    el_adv = rng.uniform(-0.5, 2.0, size=n_samples)

    # Inject adversarial extremes, negatives, zeros, NaNs, +/-Infs.
    n_edge = min(n_samples // 10, 5000)
    x_adv[:n_edge] = 0.0
    x_adv[n_edge : 2 * n_edge] = -1e12
    x_adv[2 * n_edge : 3 * n_edge] = 1e12
    x_adv[3 * n_edge : 4 * n_edge, 0] = np.float32(np.nan)
    x_adv[4 * n_edge : 5 * n_edge, 1] = np.float32(np.inf)
    x_adv[5 * n_edge : 6 * n_edge, 2] = np.float32(-np.inf)
    el_adv[3 * n_edge : 4 * n_edge] = np.nan
    el_adv[4 * n_edge : 5 * n_edge] = np.inf
    el_adv[5 * n_edge : 6 * n_edge] = -1.0

    sig_hat, pf_hat = model.predict_clamped(x_adv, el_adv)
    el_safe = np.where(np.isfinite(el_adv), el_adv, np.deg2rad(model.floor.min_el_deg))
    sig_floor = elevation_sigma_floor(
        el_safe,
        sigma0=model.floor.sigma0,
        a=model.floor.a,
        b=model.floor.b,
        min_el_deg=model.floor.min_el_deg,
    )
    all_finite = bool(np.all(np.isfinite(sig_hat)) and np.all(np.isfinite(pf_hat)))
    sigma_ok = bool(np.all(sig_hat >= sig_floor - 1e-12))
    pf_ok = bool(
        np.all(pf_hat >= model.floor.p_fault_min - 1e-15)
        and np.all(pf_hat <= model.floor.p_fault_max + 1e-15)
    )

    # Verify PL_M3 >= PL_floor on randomized 8-satellite geometries (I3, I5).
    min_hpl_margin = float("inf")
    min_vpl_margin = float("inf")
    for trial in range(n_pl_trials):
        el_g = np.deg2rad(rng.uniform(12.0, 82.0, size=8))
        az_g = np.deg2rad(np.linspace(0.0, 315.0, 8) + rng.uniform(-10.0, 10.0, size=8))
        u = np.column_stack(
            [np.cos(el_g) * np.sin(az_g), np.cos(el_g) * np.cos(az_g), np.sin(el_g)]
        )
        H = np.hstack([-u, np.ones((8, 1), dtype=np.float64)])
        res = np.zeros(8, dtype=np.float64)
        fl_sig = elevation_sigma_floor(
            el_g,
            sigma0=model.floor.sigma0,
            a=model.floor.a,
            b=model.floor.b,
            min_el_deg=model.floor.min_el_deg,
        )
        prior_lam = np.diag([0.5, 0.5, 0.25, 0.1])
        P_floor = np.linalg.inv(prior_lam + H.T @ np.diag(1.0 / fl_sig**2) @ H)
        pl_floor = compute_araim_pl(
            P_floor,
            H,
            fl_sig,
            res,
            p_faults=np.full(8, model.floor.p_fault_min),
            cfg=ARAIMConfig(
                p_sat_default=model.floor.p_fault_min, b_nom_m=0.0, conformal_scale=1.0
            ),
        )
        x_t = x_adv[trial * 8 : (trial + 1) * 8]
        cs, cp = model.predict_clamped(x_t, el_g)
        P_m3 = np.linalg.inv(prior_lam + H.T @ np.diag(1.0 / cs**2) @ H)
        bad_scale = float(rng.choice([-2.0, 0.0, 0.5, 1.0, 1.8]))
        pl_m3 = compute_araim_pl(
            P_m3,
            H,
            cs,
            res,
            p_faults=cp,
            cfg=ARAIMConfig(
                p_sat_default=model.floor.p_fault_min, b_nom_m=0.0, conformal_scale=bad_scale
            ),
        )
        min_hpl_margin = min(min_hpl_margin, pl_m3.hpl - pl_floor.hpl)
        min_vpl_margin = min(min_vpl_margin, pl_m3.vpl - pl_floor.vpl)

    passed = (
        all_finite
        and sigma_ok
        and pf_ok
        and (min_hpl_margin >= -1e-9)
        and (min_vpl_margin >= -1e-9)
    )
    return {
        "n_samples": int(n_samples),
        "n_pl_trials": int(n_pl_trials),
        "all_finite": all_finite,
        "sigma_ge_floor": sigma_ok,
        "pf_in_bounds": pf_ok,
        "min_hpl_margin_m": float(min_hpl_margin),
        "min_vpl_margin_m": float(min_vpl_margin),
        "passed": bool(passed),
    }


def _json_safe_float(v: float) -> float | None:
    return float(v) if np.isfinite(v) else None


def export_parity_vectors(
    model: UncertaintyModel,
    x_samples: NDArray[np.floating[Any]],
    el_samples: NDArray[np.floating[Any]],
    out_path: str | Path,
    *,
    onnx_path: str = "artifacts/models/uncert_ublox_mit.onnx",
) -> dict[str, Any]:
    """Export float32 parity test vectors (normal + adversarial) for C++ verification."""
    x_f32 = np.asarray(x_samples, dtype=np.float32)
    el_f64 = np.asarray(el_samples, dtype=np.float64)
    raw_out = model.predict_raw(x_f32)
    sig_c, pf_c = decode_and_clamp_predictions(raw_out, el_f64, floor=model.floor)

    rows: list[dict[str, Any]] = []
    for i in range(x_f32.shape[0]):
        rows.append(
            {
                "raw_features": [_json_safe_float(float(v)) for v in x_f32[i]],
                "el_rad": _json_safe_float(float(el_f64[i])),
                "raw_outputs": [_json_safe_float(float(v)) for v in raw_out[i]],
                "sigma_clamped_m": float(sig_c[i]),
                "p_fault_clamped": float(pf_c[i]),
            }
        )

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "model_name": model.model_name,
        "onnx_path": onnx_path,
        "activation": model.weights.activation,
        "input_is_raw_features": True,
        "feature_names": list(model.feature_names),
        "physical_floor": {
            "sigma0": model.floor.sigma0,
            "a": model.floor.a,
            "b": model.floor.b,
            "min_el_deg": model.floor.min_el_deg,
            "sigma_max_m": model.floor.sigma_max_m,
            "p_fault_min": model.floor.p_fault_min,
            "p_fault_max": model.floor.p_fault_max,
        },
        "samples": rows,
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def save_hybrid_config_yaml(
    model: UncertaintyModel,
    out_path: str | Path,
    *,
    onnx_relpath: str = "artifacts/models/uncert_ublox_mit.onnx",
    conformal: ConformalCalibrationResult | None = None,
    train_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write committed non-binary M05 hybrid config YAML (metadata + frozen conformal scales)."""
    conf_dict: dict[str, Any] = {
        "frozen": conformal is not None,
        "scale_h": float(conformal.scale_h) if conformal is not None else 1.0,
        "scale_v": float(conformal.scale_v) if conformal is not None else 1.0,
        "alpha": float(conformal.alpha) if conformal is not None else 0.05,
        "n_cal": int(conformal.n_cal) if conformal is not None else 0,
        "raw_quantile_h": float(conformal.raw_quantile_h) if conformal is not None else 1.0,
        "raw_quantile_v": float(conformal.raw_quantile_v) if conformal is not None else 1.0,
        "cal_h_coverage_raw": float(conformal.cal_h_coverage_raw) if conformal is not None else 0.0,
        "cal_v_coverage_raw": float(conformal.cal_v_coverage_raw) if conformal is not None else 0.0,
        "cal_h_coverage_scaled": (
            float(conformal.cal_h_coverage_scaled) if conformal is not None else 0.0
        ),
        "cal_v_coverage_scaled": (
            float(conformal.cal_v_coverage_scaled) if conformal is not None else 0.0
        ),
        "max_scale": float(conformal.max_scale) if conformal is not None else 10.0,
    }
    doc: dict[str, Any] = {
        "schema_version": "1.0",
        "model_name": model.model_name,
        "license": "Apache-2.0",
        "provenance": model.provenance,
        "onnx_relpath": onnx_relpath,
        "input_is_raw_features": True,
        "activation": model.weights.activation,
        "layer_dims": [
            model.weights.input_dim,
            *[int(w.shape[0]) for w, _ in model.weights.layers],
        ],
        "cn0_p95_open_sky_dbhz": float(model.cn0_p95_open_sky_dbhz),
        "feature_names": list(model.feature_names),
        "feature_mean": [float(v) for v in model.feature_mean],
        "feature_std": [float(v) for v in model.feature_std],
        "physical_floor": {
            "sigma0": float(model.floor.sigma0),
            "a": float(model.floor.a),
            "b": float(model.floor.b),
            "min_el_deg": float(model.floor.min_el_deg),
            "sigma_max_m": float(model.floor.sigma_max_m),
            "p_fault_min": float(model.floor.p_fault_min),
            "p_fault_max": float(model.floor.p_fault_max),
        },
        "conformal": conf_dict,
    }
    if train_summary is not None:
        doc["training"] = train_summary

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return doc


def load_hybrid_config_yaml(path: str | Path) -> dict[str, Any]:
    """Load ``configs/m05_hybrid.yaml`` metadata dictionary."""
    loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {path}.")
    return loaded
