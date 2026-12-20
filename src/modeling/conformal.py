"""Distribution-free probabilistic forecasting core: CQR, Volatility Scaling, and Delayed-Feedback ACI.

Implements:
  - Pointwise quantile rearrangement and non-negative clamping
  - Locally-normalized Asymmetric Conformalized Quantile Regression (CQR)
  - Causal Hotspot-Weighted Local Volatility scaling (EWMA residual + NASA FIRMS 72h proxy)
  - 40-state Delayed-Feedback Adaptive Conformal Inference (8 provinces x 5 horizon buckets)
  - Piecewise-linear CDF interpolation for display-only exceedance probability P(PM2.5 > T)
  - Probabilistic evaluation metrics (PICP, MPIW, Winkler Score, Pinball Loss)
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from app.config import PROVINCES, TIMEZONE
except ImportError:  # pragma: no cover - fallback when app/ is directly on sys.path
    from config import PROVINCES, TIMEZONE

from src.preprocessing.build_features import HORIZON_BUCKETS, get_horizon_bucket

QUANTILE_LEVELS: tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95)

PROBABILISTIC_PRED_COLS: list[str] = [
    "pm25_p50",
    "ci50_lower",
    "ci50_upper",
    "ci90_lower",
    "ci90_upper",
    "prob_gt_37_5",
    "prob_gt_75_0",
]

PROBABILISTIC_HISTORY_COLS: list[str] = [
    "horizon_bucket",
    "pm25_p50",
    "ci50_lower",
    "ci50_upper",
    "ci90_lower",
    "ci90_upper",
    "alpha_lo_used",
    "alpha_hi_used",
    "sigma_used",
]

PROBABILISTIC_METRICS_COLS: list[str] = [
    "picp_90",
    "picp_50",
    "mpiw_90",
    "winkler_90",
]

DEFAULT_ALPHA_TARGET: float = 0.10
DEFAULT_ALPHA_MIN: float = 0.0025
DEFAULT_ALPHA_MAX: float = 0.25
DEFAULT_ETA: float = 0.15
DEFAULT_W_VOL: float = 0.5
DEFAULT_EPS_V: float = 1.0
DEFAULT_SIGMA_MIN: float = 0.5
DEFAULT_SIGMA_MAX: float = 3.0
DEFAULT_FIRE_CLIP_MAX: float = 2.0

DEFAULT_GAMMA_BY_BUCKET: dict[str, float] = {
    "h1_6": 0.02,
    "h7_24": 0.02,
    "h25_48": 0.01,
    "h49_72": 0.01,
    "h73_168": 0.005,
}

DEFAULT_LAMBDA_BY_BUCKET: dict[str, float] = {
    "h1_6": 0.0,
    "h7_24": 0.0,
    "h25_48": 0.0,
    "h49_72": 0.0,
    "h73_168": 0.0,
}


def _to_naive_bangkok_ts(ts: pd.Timestamp | datetime | str) -> pd.Timestamp:
    """Convert timestamp-like value to naive Asia/Bangkok Timestamp."""
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is not None:
        parsed = parsed.tz_convert(TIMEZONE).tz_localize(None)
    return parsed


def _to_naive_bangkok_series(series: pd.Series) -> pd.Series:
    """Parse datetime series into naive Asia/Bangkok timestamps."""
    dt = pd.to_datetime(series, errors="coerce")
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_convert(TIMEZONE).dt.tz_localize(None)
    return dt


def rearrange_quantiles(q_raw: np.ndarray) -> np.ndarray:
    """Clip predicted PM2.5 quantiles at 0 and sort row-wise to prevent crossing."""
    arr = np.asarray(q_raw, dtype=float)
    if arr.ndim == 0 or arr.shape[-1] != len(QUANTILE_LEVELS):
        raise ValueError(
            f"Expected last dimension {len(QUANTILE_LEVELS)} for quantiles, got shape {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError("q_raw contains non-finite values.")
    clipped = np.clip(arr, 0.0, None)
    return np.sort(clipped, axis=-1)


def compute_fire_intensity(
    hs_roll_72h: np.ndarray | float,
    frp_roll_72h: np.ndarray | float,
    s_hs_cal: float,
    s_frp_cal: float,
    clip_max: float = DEFAULT_FIRE_CLIP_MAX,
) -> np.ndarray:
    """Compute causal normalized 72h fire intensity H_{p,t0} in [0, clip_max]."""
    hs_arr = np.maximum(
        np.nan_to_num(np.asarray(hs_roll_72h, dtype=float), nan=0.0, posinf=0.0, neginf=0.0),
        0.0,
    )
    frp_arr = np.maximum(
        np.nan_to_num(np.asarray(frp_roll_72h, dtype=float), nan=0.0, posinf=0.0, neginf=0.0),
        0.0,
    )
    s_hs_val = float(s_hs_cal)
    s_frp_val = float(s_frp_cal)
    clip_val = float(clip_max)
    if not math.isfinite(s_hs_val) or s_hs_val <= 0.0:
        s_hs_val = 1.0
    if not math.isfinite(s_frp_val) or s_frp_val <= 0.0:
        s_frp_val = 1.0
    if not math.isfinite(clip_val) or clip_val < 0.0:
        clip_val = DEFAULT_FIRE_CLIP_MAX
    h_hs = np.log1p(hs_arr) / max(s_hs_val, 1e-6)
    h_frp = np.log1p(frp_arr) / max(s_frp_val, 1e-6)
    return np.asarray(np.clip(0.5 * (h_hs + h_frp), 0.0, clip_val), dtype=float)


def compute_local_sigma(
    v_current: np.ndarray | float,
    v_cal: np.ndarray | float,
    fire_intensity: np.ndarray | float,
    lambda_b: float,
    *,
    w_vol: float = DEFAULT_W_VOL,
    eps_v: float = DEFAULT_EPS_V,
    sigma_min: float = DEFAULT_SIGMA_MIN,
    sigma_max: float = DEFAULT_SIGMA_MAX,
) -> np.ndarray:
    """Combine causal residual volatility ratio and NASA FIRMS fire intensity into local scale."""
    eps = float(eps_v)
    if not math.isfinite(eps) or eps <= 0.0:
        eps = DEFAULT_EPS_V
    v_cur_arr = np.maximum(
        np.nan_to_num(np.asarray(v_current, dtype=float), nan=eps, posinf=eps, neginf=eps),
        eps,
    )
    v_cal_arr = np.maximum(
        np.nan_to_num(np.asarray(v_cal, dtype=float), nan=eps, posinf=eps, neginf=eps),
        eps,
    )
    r_vol = v_cur_arr / v_cal_arr
    fi_arr = np.maximum(
        np.nan_to_num(
            np.asarray(fire_intensity, dtype=float),
            nan=0.0,
            posinf=DEFAULT_FIRE_CLIP_MAX,
            neginf=0.0,
        ),
        0.0,
    )
    w = float(w_vol)
    if not math.isfinite(w):
        w = DEFAULT_W_VOL
    lam = float(lambda_b)
    if not math.isfinite(lam):
        lam = 0.0
    lam = max(lam, 0.0)
    s_min = float(sigma_min)
    if not math.isfinite(s_min) or s_min <= 0.0:
        s_min = DEFAULT_SIGMA_MIN
    s_max = float(sigma_max)
    if not math.isfinite(s_max) or s_max < s_min:
        s_max = max(DEFAULT_SIGMA_MAX, s_min)
    sigma = (w * r_vol + (1.0 - w)) * (1.0 + lam * fi_arr)
    return np.asarray(np.clip(sigma, s_min, s_max), dtype=float)


class HotspotVolatilityScaler:
    """Causal volatility scaler combining EWMA residual error and 72h FIRMS fire activity."""

    def __init__(
        self,
        *,
        s_hs_cal: float = 1.0,
        s_frp_cal: float = 1.0,
        v_cal_by_province_bucket: Mapping[str, Mapping[str, float]] | None = None,
        lambda_by_bucket: Mapping[str, float] | None = None,
        eta: float = DEFAULT_ETA,
        w_vol: float = DEFAULT_W_VOL,
        eps_v: float = DEFAULT_EPS_V,
        sigma_min: float = DEFAULT_SIGMA_MIN,
        sigma_max: float = DEFAULT_SIGMA_MAX,
        fire_clip_max: float = DEFAULT_FIRE_CLIP_MAX,
    ) -> None:
        self.s_hs_cal = max(float(s_hs_cal), 1.0)
        self.s_frp_cal = max(float(s_frp_cal), 1.0)
        self.v_cal_by_province_bucket: dict[str, dict[str, float]] = {
            str(prov): {str(b): float(v) for b, v in b_map.items()}
            for prov, b_map in (v_cal_by_province_bucket or {}).items()
        }
        self.lambda_by_bucket: dict[str, float] = {
            str(b): float(v)
            for b, v in (lambda_by_bucket or DEFAULT_LAMBDA_BY_BUCKET).items()
        }
        self.eta = float(eta)
        self.w_vol = float(w_vol)
        self.eps_v = float(eps_v)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.fire_clip_max = float(fire_clip_max)

    @classmethod
    def fit(
        cls,
        y_true: np.ndarray,
        q50_pred: np.ndarray,
        provinces: Sequence[str],
        buckets: Sequence[str],
        hs_roll_72h: np.ndarray,
        frp_roll_72h: np.ndarray,
        *,
        lambda_by_bucket: Mapping[str, float] | None = None,
        eta: float = DEFAULT_ETA,
        w_vol: float = DEFAULT_W_VOL,
        eps_v: float = DEFAULT_EPS_V,
        sigma_min: float = DEFAULT_SIGMA_MIN,
        sigma_max: float = DEFAULT_SIGMA_MAX,
        fire_clip_max: float = DEFAULT_FIRE_CLIP_MAX,
    ) -> HotspotVolatilityScaler:
        """Fit baseline 90th-percentile fire scales and per-(province, bucket) MAE on calibration."""
        hs_clean = np.log1p(np.maximum(np.nan_to_num(np.asarray(hs_roll_72h, dtype=float), nan=0.0), 0.0))
        frp_clean = np.log1p(np.maximum(np.nan_to_num(np.asarray(frp_roll_72h, dtype=float), nan=0.0), 0.0))
        s_hs = max(float(np.percentile(hs_clean, 90)), 1.0) if len(hs_clean) else 1.0
        s_frp = max(float(np.percentile(frp_clean, 90)), 1.0) if len(frp_clean) else 1.0

        abs_err = np.abs(np.asarray(y_true, dtype=float) - np.asarray(q50_pred, dtype=float))
        prov_arr = np.asarray(list(provinces), dtype=object)
        buck_arr = np.asarray(list(buckets), dtype=object)
        global_mae = float(np.mean(abs_err)) if len(abs_err) else 5.0

        v_cal: dict[str, dict[str, float]] = {}
        for prov in sorted(set(prov_arr.tolist())):
            v_cal[str(prov)] = {}
            p_mask = prov_arr == prov
            for b_name, _, _ in HORIZON_BUCKETS:
                pb_mask = p_mask & (buck_arr == b_name)
                if pb_mask.any():
                    v_cal[str(prov)][b_name] = float(np.mean(abs_err[pb_mask]))
                else:
                    b_mask = buck_arr == b_name
                    v_cal[str(prov)][b_name] = float(np.mean(abs_err[b_mask])) if b_mask.any() else global_mae

        return cls(
            s_hs_cal=s_hs,
            s_frp_cal=s_frp,
            v_cal_by_province_bucket=v_cal,
            lambda_by_bucket=lambda_by_bucket,
            eta=eta,
            w_vol=w_vol,
            eps_v=eps_v,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            fire_clip_max=fire_clip_max,
        )

    def get_v_cal(self, province: str, bucket: str) -> float:
        """Return calibration baseline MAE for (province, bucket)."""
        return float(self.v_cal_by_province_bucket.get(province, {}).get(bucket, 5.0))

    def compute_sigma(
        self,
        province: str,
        bucket: str,
        v_current: float | np.ndarray,
        hs_roll_72h: float | np.ndarray,
        frp_roll_72h: float | np.ndarray,
    ) -> np.ndarray:
        """Compute local volatility scale for one forecast batch."""
        fire = compute_fire_intensity(
            hs_roll_72h,
            frp_roll_72h,
            self.s_hs_cal,
            self.s_frp_cal,
            clip_max=self.fire_clip_max,
        )
        v_cal = self.get_v_cal(province, bucket)
        lam = self.lambda_by_bucket.get(bucket, 0.0)
        return compute_local_sigma(
            v_current,
            v_cal,
            fire,
            lam,
            w_vol=self.w_vol,
            eps_v=self.eps_v,
            sigma_min=self.sigma_min,
            sigma_max=self.sigma_max,
        )

    def update_residual(self, v_prev: float, matured_abs_errors: np.ndarray) -> float:
        """Update EWMA residual error scale using newly matured absolute errors."""
        errs = np.asarray(matured_abs_errors, dtype=float)
        errs = errs[np.isfinite(errs)]
        if len(errs) == 0:
            return float(v_prev)
        return float((1.0 - self.eta) * float(v_prev) + self.eta * float(np.mean(errs)))

    def to_dict(self) -> dict[str, Any]:
        """Serialize volatility configuration to JSON-safe dictionary."""
        return {
            "eta": self.eta,
            "w_vol": self.w_vol,
            "eps_v": self.eps_v,
            "sigma_min": self.sigma_min,
            "sigma_max": self.sigma_max,
            "fire_clip_max": self.fire_clip_max,
            "s_hs_cal": self.s_hs_cal,
            "s_frp_cal": self.s_frp_cal,
            "lambda_by_bucket": dict(self.lambda_by_bucket),
            "v_cal_by_province_bucket": {
                k: dict(v) for k, v in self.v_cal_by_province_bucket.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> HotspotVolatilityScaler:
        """Reconstruct HotspotVolatilityScaler from serialized dictionary."""
        return cls(
            s_hs_cal=float(payload.get("s_hs_cal", 1.0)),
            s_frp_cal=float(payload.get("s_frp_cal", 1.0)),
            v_cal_by_province_bucket=payload.get("v_cal_by_province_bucket"),
            lambda_by_bucket=payload.get("lambda_by_bucket"),
            eta=float(payload.get("eta", DEFAULT_ETA)),
            w_vol=float(payload.get("w_vol", DEFAULT_W_VOL)),
            eps_v=float(payload.get("eps_v", DEFAULT_EPS_V)),
            sigma_min=float(payload.get("sigma_min", DEFAULT_SIGMA_MIN)),
            sigma_max=float(payload.get("sigma_max", DEFAULT_SIGMA_MAX)),
            fire_clip_max=float(payload.get("fire_clip_max", DEFAULT_FIRE_CLIP_MAX)),
        )


def build_score_grid(scores: np.ndarray, grid_size: int = 1001) -> list[float]:
    """Compress a 1D nonconformity score vector into a compact sorted quantile lookup grid."""
    if grid_size < 2:
        raise ValueError(f"grid_size must be >= 2, got {grid_size}")
    arr = np.asarray(scores, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        raise ValueError("Cannot build score grid from empty/non-finite scores.")
    probs = np.linspace(0.0, 1.0, int(grid_size))
    grid = np.quantile(arr, probs, method="higher")
    return np.round(grid, 5).tolist()


def lookup_conformal_quantile(
    score_grid: Sequence[float],
    n_cal: int,
    beta: float,
    *,
    tail_cap_factor: float = 1.25,
    alpha_min: float = DEFAULT_ALPHA_MIN,
) -> float:
    """Evaluate finite-sample conformal quantile Q(1 - beta) with bounded extreme-tail safety."""
    grid = np.asarray(score_grid, dtype=float)
    if grid.ndim != 1 or len(grid) == 0:
        raise ValueError("score_grid must be a non-empty 1D sequence.")
    n = max(int(n_cal), 1)
    b = float(np.clip(beta, 0.0, 1.0))
    q_level = min(1.0, max(0.0, math.ceil((n + 1) * (1.0 - b)) / n))
    p_grid = np.linspace(0.0, 1.0, len(grid))
    val = float(np.interp(q_level, p_grid, grid))
    if b <= float(alpha_min):
        if val >= 0.0:
            cap = max(float(grid[-1]) * float(tail_cap_factor), val)
            val = min(val * 1.10, cap)
        else:
            val = float(grid[-1])
    return float(val)


def fit_cqr_bucket_calibration(
    y_true: np.ndarray,
    q_rearranged: np.ndarray,
    sigma: np.ndarray | float = 1.0,
    *,
    grid_size: int = 1001,
) -> dict[str, Any]:
    """Fit asymmetric normalized 90% and 50% CQR score grids for a single horizon bucket."""
    y = np.asarray(y_true, dtype=float)
    q = rearrange_quantiles(q_rearranged)
    if q.ndim != 2 or len(q) != len(y):
        raise ValueError(f"Shape mismatch between y_true {y.shape} and q_rearranged {q.shape}")

    sig = np.asarray(sigma, dtype=float)
    if sig.ndim == 0:
        sig = np.full(len(y), float(sig), dtype=float)
    if sig.shape != y.shape:
        raise ValueError(f"sigma shape {sig.shape} does not match y_true shape {y.shape}")
    if (sig <= 0.0).any() or not np.isfinite(sig).all():
        raise ValueError("sigma must be strictly positive and finite.")
    if not np.isfinite(y).all():
        raise ValueError("y_true contains non-finite values.")

    s90_lo = (q[:, 0] - y) / sig
    s90_hi = (y - q[:, 4]) / sig
    s50_lo = (q[:, 1] - y) / sig
    s50_hi = (y - q[:, 3]) / sig

    return {
        "n_cal": int(len(y)),
        "scores_90_lo_grid": build_score_grid(s90_lo, grid_size=grid_size),
        "scores_90_hi_grid": build_score_grid(s90_hi, grid_size=grid_size),
        "scores_50_lo_grid": build_score_grid(s50_lo, grid_size=grid_size),
        "scores_50_hi_grid": build_score_grid(s50_hi, grid_size=grid_size),
        "scores_90_lo_max": round(float(np.max(s90_lo)), 5),
        "scores_90_hi_max": round(float(np.max(s90_hi)), 5),
    }


def construct_conformal_bands(
    q_rearranged: np.ndarray,
    bucket_cal: Mapping[str, Any],
    sigma: np.ndarray | float,
    alpha_lo: float,
    alpha_hi: float,
    *,
    alpha_target: float = DEFAULT_ALPHA_TARGET,
    alpha_min: float = DEFAULT_ALPHA_MIN,
) -> dict[str, np.ndarray]:
    """Construct monotonic, non-negative 50% and 90% CQR intervals centered at p50."""
    q_in = np.asarray(q_rearranged, dtype=float)
    if q_in.ndim == 1:
        q_arr = rearrange_quantiles(q_in[None, :])
    else:
        q_arr = rearrange_quantiles(q_in)

    n_rows = len(q_arr)
    sig = np.asarray(sigma, dtype=float)
    if sig.ndim == 0:
        sig = np.full(n_rows, float(sig), dtype=float)
    elif sig.shape != (n_rows,):
        raise ValueError(f"sigma shape {sig.shape} does not match rows ({n_rows},)")
    if not np.isfinite(sig).all() or (sig <= 0.0).any():
        raise ValueError("sigma must be strictly positive and finite.")
    if not (math.isfinite(float(alpha_lo)) and math.isfinite(float(alpha_hi))):
        raise ValueError("alpha_lo and alpha_hi must be finite.")

    n_cal = int(bucket_cal["n_cal"])
    q90_lo = lookup_conformal_quantile(
        bucket_cal["scores_90_lo_grid"], n_cal, alpha_lo, alpha_min=alpha_min
    )
    q90_hi = lookup_conformal_quantile(
        bucket_cal["scores_90_hi_grid"], n_cal, alpha_hi, alpha_min=alpha_min
    )

    half_target = max(float(alpha_target) / 2.0, 1e-6)
    beta50_lo = float(np.clip(0.25 * (float(alpha_lo) / half_target), 0.05, 0.45))
    beta50_hi = float(np.clip(0.25 * (float(alpha_hi) / half_target), 0.05, 0.45))

    q50_lo = lookup_conformal_quantile(
        bucket_cal["scores_50_lo_grid"], n_cal, beta50_lo, alpha_min=0.05
    )
    q50_hi = lookup_conformal_quantile(
        bucket_cal["scores_50_hi_grid"], n_cal, beta50_hi, alpha_min=0.05
    )

    p50 = q_arr[:, 2].copy()
    ci90_lower = np.minimum(p50, np.maximum(0.0, q_arr[:, 0] - sig * q90_lo))
    ci90_upper = np.maximum(p50, q_arr[:, 4] + sig * q90_hi)
    ci50_lower = np.clip(q_arr[:, 1] - sig * q50_lo, ci90_lower, p50)
    ci50_upper = np.clip(q_arr[:, 3] + sig * q50_hi, p50, ci90_upper)

    return {
        "pm25_p50": p50,
        "ci50_lower": ci50_lower,
        "ci50_upper": ci50_upper,
        "ci90_lower": ci90_lower,
        "ci90_upper": ci90_upper,
    }


class AsymmetricCQRCalibrator:
    """Container for per-bucket Asymmetric CQR score tables and interval generation."""

    def __init__(
        self,
        buckets: Mapping[str, Mapping[str, Any]],
        *,
        alpha_target: float = DEFAULT_ALPHA_TARGET,
        alpha_min: float = DEFAULT_ALPHA_MIN,
        grid_size: int = 1001,
    ) -> None:
        self.buckets: dict[str, dict[str, Any]] = {
            str(k): dict(v) for k, v in buckets.items()
        }
        self.alpha_target = float(alpha_target)
        self.alpha_min = float(alpha_min)
        self.grid_size = int(grid_size)

    @classmethod
    def fit(
        cls,
        bucket_data: Mapping[str, Mapping[str, np.ndarray]],
        *,
        alpha_target: float = DEFAULT_ALPHA_TARGET,
        alpha_min: float = DEFAULT_ALPHA_MIN,
        grid_size: int = 1001,
    ) -> AsymmetricCQRCalibrator:
        """Fit CQR calibration score grids for every horizon bucket."""
        fitted: dict[str, dict[str, Any]] = {}
        for b_name, payload in bucket_data.items():
            fitted[str(b_name)] = fit_cqr_bucket_calibration(
                payload["y_true"],
                payload["q_rearranged"],
                payload.get("sigma", 1.0),
                grid_size=grid_size,
            )
        return cls(
            fitted,
            alpha_target=alpha_target,
            alpha_min=alpha_min,
            grid_size=grid_size,
        )

    def calibrate_bands(
        self,
        bucket: str,
        q_rearranged: np.ndarray,
        sigma: np.ndarray | float = 1.0,
        alpha_lo: float | None = None,
        alpha_hi: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Construct calibrated 50% and 90% conformal bands for one horizon bucket."""
        if bucket not in self.buckets:
            raise KeyError(f"Bucket {bucket!r} not found in calibrator.")
        half = self.alpha_target / 2.0
        return construct_conformal_bands(
            q_rearranged,
            self.buckets[bucket],
            sigma,
            half if alpha_lo is None else float(alpha_lo),
            half if alpha_hi is None else float(alpha_hi),
            alpha_target=self.alpha_target,
            alpha_min=self.alpha_min,
        )

    def to_dict(self) -> dict[str, dict[str, Any]]:
        """Return JSON-serializable bucket score grids."""
        return {k: dict(v) for k, v in self.buckets.items()}

    @classmethod
    def from_dict(cls, calibration_payload: Mapping[str, Any]) -> AsymmetricCQRCalibrator:
        """Load AsymmetricCQRCalibrator from conformal_calibration.json payload."""
        aci_cfg = calibration_payload.get("aci", {})
        return cls(
            buckets=calibration_payload.get("buckets", {}),
            alpha_target=float(calibration_payload.get("alpha_target", DEFAULT_ALPHA_TARGET)),
            alpha_min=float(aci_cfg.get("alpha_min", DEFAULT_ALPHA_MIN)),
            grid_size=int(calibration_payload.get("prob_grid_size", 1001)),
        )


def compute_exceedance_prob(bands_matrix: np.ndarray, threshold: float) -> np.ndarray:
    """Compute display-only exceedance probability P(Y > T) via piecewise-linear CDF knots.

    ``bands_matrix`` must have shape ``(N, 5)`` or ``(5,)`` ordered as:
    ``[ci90_lower, ci50_lower, pm25_p50, ci50_upper, ci90_upper]`` matching
    cumulative probabilities ``[0.05, 0.25, 0.50, 0.75, 0.95]``.
    """
    arr = np.asarray(bands_matrix, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != 5:
        raise ValueError(f"bands_matrix must have shape (N, 5) or (5,), got {arr.shape}")

    probs = np.full(len(arr), np.nan, dtype=float)
    t = float(threshold)
    if not math.isfinite(t) or len(arr) == 0:
        return probs

    valid_rows = np.isfinite(arr).all(axis=1)
    if not valid_rows.any():
        return probs

    q = np.sort(arr[valid_rows], axis=1)
    taus = np.array(QUANTILE_LEVELS, dtype=float)

    cdf = np.full(len(q), np.nan, dtype=float)
    below_mask = t < q[:, 0]
    above_mask = t > q[:, 4]
    cdf[below_mask] = taus[0]
    cdf[above_mask] = taus[4]

    mid_mask = ~(below_mask | above_mask)
    if mid_mask.any():
        q_mid = q[mid_mask]
        eq_mask = q_mid == t
        has_eq = eq_mask.any(axis=1)

        cdf_mid = np.full(len(q_mid), np.nan, dtype=float)
        if has_eq.any():
            # For tied knots, take the highest quantile index matching T so F(T) is right-continuous
            rev_argmax = np.argmax(eq_mask[has_eq][:, ::-1], axis=1)
            highest_idx = 4 - rev_argmax
            cdf_mid[has_eq] = taus[highest_idx]

        strict_mask = ~has_eq
        if strict_mask.any():
            q_s = q_mid[strict_mask]
            cdf_s = np.full(len(q_s), np.nan, dtype=float)
            for k in range(4):
                in_iv = (q_s[:, k] < t) & (t < q_s[:, k + 1])
                if in_iv.any():
                    frac = (t - q_s[in_iv, k]) / (q_s[in_iv, k + 1] - q_s[in_iv, k])
                    cdf_s[in_iv] = taus[k] + (taus[k + 1] - taus[k]) * frac
            cdf_mid[strict_mask] = cdf_s

        cdf[mid_mask] = cdf_mid

    probs[valid_rows] = np.clip(1.0 - cdf, 0.05, 0.95)
    return probs


def winkler_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = DEFAULT_ALPHA_TARGET,
) -> np.ndarray:
    """Compute per-sample Winkler interval score (lower is better)."""
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    a = float(alpha)
    if a <= 0.0 or a >= 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    width = hi - lo
    pen_lo = (2.0 / a) * np.maximum(lo - y, 0.0)
    pen_hi = (2.0 / a) * np.maximum(y - hi, 0.0)
    return width + pen_lo + pen_hi


def pinball_loss(
    y_true: np.ndarray,
    q_pred: np.ndarray,
    tau: float,
) -> np.ndarray:
    """Compute per-sample pinball (quantile) loss for quantile level tau."""
    y = np.asarray(y_true, dtype=float)
    q = np.asarray(q_pred, dtype=float)
    t = float(tau)
    diff = y - q
    return np.where(diff >= 0.0, t * diff, (t - 1.0) * diff)


def summarize_interval_metrics(
    y_true: np.ndarray,
    bands: Mapping[str, np.ndarray],
    *,
    alpha: float = DEFAULT_ALPHA_TARGET,
) -> dict[str, float | int]:
    """Compute comprehensive probabilistic interval metrics for an evaluation slice."""
    y = np.asarray(y_true, dtype=float)
    lo90 = np.asarray(bands["ci90_lower"], dtype=float)
    hi90 = np.asarray(bands["ci90_upper"], dtype=float)

    valid = np.isfinite(y) & np.isfinite(lo90) & np.isfinite(hi90)
    if not valid.any():
        return {
            "n_samples": 0,
            "picp_90": float("nan"),
            "cov_err_90": float("nan"),
            "lower_miss_90": float("nan"),
            "upper_miss_90": float("nan"),
            "mpiw_90": float("nan"),
            "winkler_90": float("nan"),
            "picp_50": float("nan"),
            "mpiw_50": float("nan"),
            "winkler_50": float("nan"),
            "avg_pinball": float("nan"),
        }

    yv = y[valid]
    l9 = lo90[valid]
    h9 = hi90[valid]

    picp90 = float(np.mean((yv >= l9) & (yv <= h9)))
    lo_miss90 = float(np.mean(yv < l9))
    hi_miss90 = float(np.mean(yv > h9))
    mpiw90 = float(np.mean(h9 - l9))
    wink90 = float(np.mean(winkler_score(yv, l9, h9, alpha=alpha)))

    has_50 = "ci50_lower" in bands and "ci50_upper" in bands
    if has_50:
        l5 = np.asarray(bands["ci50_lower"], dtype=float)[valid]
        h5 = np.asarray(bands["ci50_upper"], dtype=float)[valid]
        picp50 = float(np.mean((yv >= l5) & (yv <= h5)))
        mpiw50 = float(np.mean(h5 - l5))
        wink50 = float(np.mean(winkler_score(yv, l5, h5, alpha=0.50)))
    else:
        picp50 = float("nan")
        mpiw50 = float("nan")
        wink50 = float("nan")

    pinballs: list[float] = []
    if has_50 and "pm25_p50" in bands:
        p50 = np.asarray(bands["pm25_p50"], dtype=float)[valid]
        for q_arr, tau in zip((l9, l5, p50, h5, h9), QUANTILE_LEVELS):
            pinballs.append(float(np.mean(pinball_loss(yv, q_arr, tau))))
    elif "pm25_p50" in bands:
        p50 = np.asarray(bands["pm25_p50"], dtype=float)[valid]
        for q_arr, tau in zip((l9, p50, h9), (0.05, 0.50, 0.95)):
            pinballs.append(float(np.mean(pinball_loss(yv, q_arr, tau))))
    avg_pinball = float(np.mean(pinballs)) if pinballs else float("nan")

    return {
        "n_samples": int(len(yv)),
        "picp_90": picp90,
        "cov_err_90": abs(picp90 - (1.0 - float(alpha))),
        "lower_miss_90": lo_miss90,
        "upper_miss_90": hi_miss90,
        "mpiw_90": mpiw90,
        "winkler_90": wink90,
        "picp_50": picp50,
        "mpiw_50": mpiw50,
        "winkler_50": wink50,
        "avg_pinball": avg_pinball,
    }


class DelayedFeedbackACI:
    """Manages 40 independent (province x horizon_bucket) causal Delayed-Feedback ACI states."""

    def __init__(self, state_dict: dict[str, Any]) -> None:
        self.state = state_dict

    @classmethod
    def from_calibration(
        cls,
        calibration: Mapping[str, Any] | None = None,
        provinces: Sequence[str] = PROVINCES,
    ) -> DelayedFeedbackACI:
        """Initialize fresh 40-state ACI dictionary from calibration parameters."""
        cal = calibration or {}
        aci_cfg = cal.get("aci", {})
        vol_cfg = cal.get("volatility", {})

        alpha_target = float(cal.get("alpha_target", DEFAULT_ALPHA_TARGET))
        alpha_min = float(aci_cfg.get("alpha_min", DEFAULT_ALPHA_MIN))
        alpha_max = float(aci_cfg.get("alpha_max", DEFAULT_ALPHA_MAX))
        gamma_raw = aci_cfg.get("gamma_by_bucket", DEFAULT_GAMMA_BY_BUCKET)
        gamma_by_bucket = {
            b_name: float(gamma_raw.get(b_name, DEFAULT_GAMMA_BY_BUCKET[b_name]))
            for b_name, _, _ in HORIZON_BUCKETS
        }
        v_cal_map = vol_cfg.get("v_cal_by_province_bucket", {})

        half_alpha = alpha_target / 2.0
        prov_states: dict[str, dict[str, dict[str, Any]]] = {}
        for prov in provinces:
            prov_states[str(prov)] = {}
            for b_name, _, _ in HORIZON_BUCKETS:
                v_init = float(v_cal_map.get(prov, {}).get(b_name, 5.0))
                prov_states[str(prov)][b_name] = {
                    "alpha_lo": half_alpha,
                    "alpha_hi": half_alpha,
                    "rolling_abs_residual_ema": v_init,
                    "last_matured_target_datetime": None,
                    "n_updates": 0,
                    "rolling_picp_90": None,
                }

        state_dict: dict[str, Any] = {
            "schema_version": 1,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "alpha_target": alpha_target,
            "alpha_min": alpha_min,
            "alpha_max": alpha_max,
            "gamma_by_bucket": gamma_by_bucket,
            "provinces": prov_states,
        }
        return cls(state_dict)

    @classmethod
    def load(
        cls,
        path: Path | str,
        calibration: Mapping[str, Any] | None = None,
        provinces: Sequence[str] = PROVINCES,
    ) -> DelayedFeedbackACI:
        """Load persisted ACI state JSON, gracefully initializing missing files/entries."""
        p = Path(path)
        base = cls.from_calibration(calibration, provinces=provinces)
        if not p.exists() or p.stat().st_size == 0:
            return base

        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, ValueError) as exc:
            print(
                f"WARN: Failed to parse ACI state JSON {p} ({exc}); "
                "falling back to fresh calibration-initialized state."
            )
            return base
        if not isinstance(loaded, dict):
            return base

        merged = base.state
        for key in ("schema_version", "updated_at_utc", "alpha_target", "alpha_min", "alpha_max"):
            if key in loaded:
                merged[key] = loaded[key]
        if isinstance(loaded.get("gamma_by_bucket"), Mapping):
            for b_name, val in loaded["gamma_by_bucket"].items():
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fval):
                    merged["gamma_by_bucket"][str(b_name)] = fval

        loaded_provs = loaded.get("provinces", {})
        if isinstance(loaded_provs, Mapping):
            for prov, b_map in loaded_provs.items():
                if not isinstance(b_map, Mapping):
                    continue
                prov_entry = merged["provinces"].setdefault(str(prov), {})
                for b_name, st_val in b_map.items():
                    if not isinstance(st_val, Mapping):
                        continue
                    target_entry = prov_entry.setdefault(
                        str(b_name),
                        {
                            "alpha_lo": merged["alpha_target"] / 2.0,
                            "alpha_hi": merged["alpha_target"] / 2.0,
                            "rolling_abs_residual_ema": 5.0,
                            "last_matured_target_datetime": None,
                            "n_updates": 0,
                            "rolling_picp_90": None,
                        },
                    )
                    target_entry.update(st_val)

        return cls(merged)

    def save(self, path: Path | str) -> None:
        """Persist ACI state atomically to UTF-8 JSON."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        payload = json.dumps(self.state, indent=2, ensure_ascii=False) + "\n"
        with tempfile.NamedTemporaryFile(
            "w", dir=str(p.parent), encoding="utf-8", delete=False, suffix=".tmp"
        ) as tmp:
            tmp.write(payload)
            tmp_path = Path(tmp.name)
        os.replace(tmp_path, p)

    def get_state(self, province: str, bucket: str) -> dict[str, Any]:
        """Return state entry for (province, bucket), initializing safely if unseen."""
        prov_map = self.state["provinces"].setdefault(str(province), {})
        if bucket not in prov_map:
            half = float(self.state["alpha_target"]) / 2.0
            prov_map[bucket] = {
                "alpha_lo": half,
                "alpha_hi": half,
                "rolling_abs_residual_ema": 5.0,
                "last_matured_target_datetime": None,
                "n_updates": 0,
                "rolling_picp_90": None,
            }
        return prov_map[bucket]

    def update_from_matured_df(
        self,
        matched_df: pd.DataFrame,
        now_dt: pd.Timestamp | datetime | str,
        *,
        eta: float = DEFAULT_ETA,
    ) -> int:
        """Apply causal, idempotent Delayed-Feedback ACI updates for target_datetime <= now_dt."""
        if matched_df is None or matched_df.empty:
            return 0

        required_cols = {"Province", "target_datetime", "PM25", "pm25_p50", "ci90_lower", "ci90_upper"}
        if not required_cols.issubset(matched_df.columns):
            missing = sorted(required_cols - set(matched_df.columns))
            raise ValueError(f"matched_df missing required columns: {missing}")

        now_ts = _to_naive_bangkok_ts(now_dt)
        df = matched_df.copy()
        df["target_datetime"] = _to_naive_bangkok_series(df["target_datetime"])
        for col in ("PM25", "pm25_p50", "ci90_lower", "ci90_upper"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        def _safe_bucket_from_h(h_val: Any) -> str | None:
            if pd.isna(h_val):
                return None
            try:
                return get_horizon_bucket(int(h_val), HORIZON_BUCKETS)
            except (TypeError, ValueError):
                return None

        # Resolve horizon_bucket from column or horizon_h (safely skipping out-of-range horizons)
        if "horizon_bucket" not in df.columns:
            if "horizon_h" not in df.columns:
                raise ValueError("matched_df must provide either 'horizon_bucket' or 'horizon_h'.")
            df["horizon_h"] = pd.to_numeric(df["horizon_h"], errors="coerce")
            df = df[df["horizon_h"].notna()].copy()
            df["horizon_bucket"] = df["horizon_h"].map(_safe_bucket_from_h)
        else:
            missing_b = df["horizon_bucket"].isna()
            if missing_b.any():
                if "horizon_h" in df.columns:
                    h_vals = pd.to_numeric(df.loc[missing_b, "horizon_h"], errors="coerce")
                    df.loc[missing_b, "horizon_bucket"] = h_vals.map(_safe_bucket_from_h)

        # Strict maturity & validity filter: NEVER consume target_datetime > now_ts
        valid_mask = (
            df["Province"].notna()
            & df["horizon_bucket"].notna()
            & df["target_datetime"].notna()
            & (df["target_datetime"] <= now_ts)
            & df["PM25"].notna()
            & df["pm25_p50"].notna()
            & df["ci90_lower"].notna()
            & df["ci90_upper"].notna()
        )
        df = df[valid_mask].copy()
        if df.empty:
            return 0

        half_alpha = float(self.state["alpha_target"]) / 2.0
        alpha_min = float(self.state["alpha_min"])
        alpha_max = float(self.state["alpha_max"])
        gamma_map = self.state["gamma_by_bucket"]
        eta_val = float(eta)
        updates_applied = 0

        for (prov, b_name), sub in df.groupby(["Province", "horizon_bucket"], sort=True):
            st_entry = self.get_state(str(prov), str(b_name))
            last_dt_raw = st_entry.get("last_matured_target_datetime")
            if last_dt_raw is not None:
                last_dt = _to_naive_bangkok_ts(last_dt_raw)
                sub = sub[sub["target_datetime"] > last_dt]
            if sub.empty:
                continue

            sub = sub.sort_values("target_datetime").copy()
            # Group matured rows into 24-hour evaluation cycles anchored to now_ts so each daily
            # run performs exactly 1 ACI step per (province, bucket) even when h=12 (Day D 17:00)
            # and h=24 (Day D+1 05:00) straddle midnight, while multi-day catch-ups remain sequential.
            age_hours = (now_ts - sub["target_datetime"]).dt.total_seconds() / 3600.0
            sub["_eval_cycle"] = -(np.floor(np.maximum(age_hours, 0.0) / 24.0).astype(int))

            gamma_b = float(gamma_map.get(str(b_name), DEFAULT_GAMMA_BY_BUCKET.get(str(b_name), 0.01)))
            a_lo = float(st_entry["alpha_lo"])
            a_hi = float(st_entry["alpha_hi"])
            v_ema = float(st_entry["rolling_abs_residual_ema"])
            r_picp = st_entry.get("rolling_picp_90")
            n_upd = int(st_entry.get("n_updates", 0))

            for _, day_grp in sub.groupby("_eval_cycle", sort=True):
                y_true = day_grp["PM25"].to_numpy(dtype=float)
                p50 = day_grp["pm25_p50"].to_numpy(dtype=float)
                lo90 = day_grp["ci90_lower"].to_numpy(dtype=float)
                hi90 = day_grp["ci90_upper"].to_numpy(dtype=float)

                err_lo = float(np.mean(y_true < lo90))
                err_hi = float(np.mean(y_true > hi90))

                a_lo = float(np.clip(a_lo + gamma_b * (half_alpha - err_lo), alpha_min, alpha_max))
                a_hi = float(np.clip(a_hi + gamma_b * (half_alpha - err_hi), alpha_min, alpha_max))

                mae_batch = float(np.mean(np.abs(y_true - p50)))
                v_ema = (1.0 - eta_val) * v_ema + eta_val * mae_batch

                picp_batch = float(np.mean((y_true >= lo90) & (y_true <= hi90)))
                r_picp = (
                    picp_batch
                    if r_picp is None
                    else (1.0 - eta_val) * float(r_picp) + eta_val * picp_batch
                )
                n_upd += 1
                updates_applied += 1

            st_entry["alpha_lo"] = a_lo
            st_entry["alpha_hi"] = a_hi
            st_entry["rolling_abs_residual_ema"] = v_ema
            st_entry["rolling_picp_90"] = r_picp
            st_entry["n_updates"] = n_upd
            st_entry["last_matured_target_datetime"] = pd.Timestamp(
                sub["target_datetime"].max()
            ).isoformat()

        return updates_applied
