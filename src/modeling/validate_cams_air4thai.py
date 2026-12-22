"""Reproducible historical cross-validation: Open-Meteo CAMS vs Air4Thai PCD.

Offline research/thesis utility (does NOT touch production models, CI artifacts,
or live daily pipeline outputs). Supports:

1. Optional strict-TLS (+ RFC 5280 AIA intermediate chasing) download of official
   Air4Thai annual daily-average PM2.5 Excel workbooks (``air4thai.net``).
2. Daily-level external validation of Open-Meteo CAMS (``~45 km`` grid) against
   all 14 core PCD ``T`` stations across 8 Northern Thailand provinces (overall,
   by year, season, Thailand PCD color regime, province, individual station, and
   Orange/Red threshold detection).
3. Leak-free post-processing bias-correction ablation (``Train 2023-2024 -> Test 2025``,
   plus ``2023 -> 2024`` and ``2024 -> 2025`` cross-year stability checks).

Example usage::

    # Download 2023-2026 Excel files into gitignored data/raw/ and save CSV reports
    python -m src.modeling.validate_cams_air4thai --download

    # Re-run offline using local Excel files without writing output files
    python -m src.modeling.validate_cams_air4thai --xlsx-dir path/to/xlsx --dry-run
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import certifi
import numpy as np
import pandas as pd
import requests
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import PROVINCE_COORDS, PROVINCES  # noqa: E402
from app.thai_obs import (  # noqa: E402
    RETRYABLE_STATUS_CODES,
    _atomic_write_csv,
    _atomic_write_json,
    _fetch_aia_intermediate_pems,
    _haversine_km,
    _parse_retry_after,
)
from src.preprocessing.build_features import resolve_merged_dataset_path  # noqa: E402

AIR4THAI_DAILY_XLSX_URL_TEMPLATE = "https://air4thai.net/daily_download/PM2.5/{year}.xlsx"
DEFAULT_XLSX_DIR = REPO_ROOT / "data" / "raw" / "air4thai_daily_xlsx"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "air4thai_historical_validation"
DEFAULT_YEARS: tuple[int, ...] = (2023, 2024, 2025, 2026)

# All 14 official PCD ground stations (`T`) covering 8/8 Northern Thailand provinces.
STATION_PROVINCE: dict[str, str] = {
    "35T": "Chiang Mai",
    "36T": "Chiang Mai",
    "37T": "Lampang",
    "38T": "Lampang",
    "39T": "Lampang",
    "40T": "Lampang",
    "57T": "Chiang Rai",
    "73T": "Chiang Rai",
    "67T": "Nan",
    "75T": "Nan",
    "68T": "Lamphun",
    "69T": "Phrae",
    "70T": "Phayao",
    "58T": "Mae Hong Son",
}

# Nearest official PCD `T` station to each province center in `app.config.PROVINCE_COORDS`.
PRIMARY_STATIONS: dict[str, str] = {
    "Chiang Mai": "36T",
    "Chiang Rai": "57T",
    "Lampang": "37T",
    "Lamphun": "68T",
    "Mae Hong Son": "58T",
    "Nan": "67T",
    "Phayao": "70T",
    "Phrae": "69T",
}

DEFAULT_ABLATION_SPLITS: tuple[tuple[tuple[int, ...], int], ...] = (
    ((2023, 2024), 2025),
    ((2023,), 2024),
    ((2024,), 2025),
)

MIN_DAILY_CAMS_HOURS = 18
HAZE_MONTHS: tuple[int, ...] = (1, 2, 3, 4)


def _download_bytes_strict_tls(
    url: str,
    *,
    timeout: int = 30,
    retries: int = 3,
    backoff: float = 2.0,
) -> tuple[bytes, bool]:
    """Download binary content via strict TLS with optional RFC 5280 AIA fallback.

    Never disables TLS certificate verification (``verify=False`` is forbidden).
    """
    verify_bundle: str | None = None
    tmp_bundle_path: str | None = None
    aia_used = False

    try:
        for attempt in range(1, retries + 1):
            try:
                if verify_bundle is not None:
                    resp = requests.get(url, timeout=timeout, verify=verify_bundle)
                else:
                    resp = requests.get(url, timeout=timeout)
            except requests.exceptions.SSLError:
                if aia_used:
                    raise
                parsed_url = urlparse(url)
                host = parsed_url.hostname or ""
                port = parsed_url.port or 443
                inter_pems = _fetch_aia_intermediate_pems(host, port=port, timeout=float(timeout))
                if not inter_pems:
                    raise
                certifi_pem = Path(certifi.where()).read_text(encoding="utf-8")
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", suffix=".pem", delete=False
                ) as tmp:
                    tmp.write(certifi_pem.rstrip() + "\n" + "\n".join(inter_pems) + "\n")
                    tmp_bundle_path = tmp.name
                verify_bundle = tmp_bundle_path
                aia_used = True
                resp = requests.get(url, timeout=timeout, verify=verify_bundle)
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
                if attempt == retries:
                    raise
                time.sleep(backoff * (2 ** (attempt - 1)))
                continue

            if resp.status_code in RETRYABLE_STATUS_CODES:
                if attempt == retries:
                    resp.raise_for_status()
                retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                wait = retry_after if retry_after is not None else backoff * (2 ** (attempt - 1))
                time.sleep(wait)
                continue

            resp.raise_for_status()
            return bytes(resp.content), aia_used

        raise RuntimeError(f"Exhausted {retries} attempts for {url}")
    finally:
        if tmp_bundle_path and os.path.exists(tmp_bundle_path):
            try:
                os.unlink(tmp_bundle_path)
            except OSError:
                pass


def _atomic_write_bytes(data: bytes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(data)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _resolve_xlsx_path(xlsx_dir: Path, year: int) -> Path | None:
    """Locate an annual Air4Thai workbook using standard filename conventions."""
    candidates = [
        xlsx_dir / f"air4thai_pm25_{year}.xlsx",
        xlsx_dir / f"{year}.xlsx",
    ]
    for path in candidates:
        if path.exists() and path.stat().st_size > 0:
            return path
    return None


def download_air4thai_daily_xlsx(
    years: list[int],
    xlsx_dir: Path,
    *,
    force: bool = False,
) -> dict[int, Path]:
    """Download Air4Thai annual daily PM2.5 Excel files into ``xlsx_dir``."""
    xlsx_dir.mkdir(parents=True, exist_ok=True)
    downloaded: dict[int, Path] = {}
    for year in years:
        existing = _resolve_xlsx_path(xlsx_dir, year)
        if existing is not None and not force:
            print(f"  [cache] {year}: {existing.name} ({existing.stat().st_size:,} B)")
            downloaded[year] = existing
            continue
        url = AIR4THAI_DAILY_XLSX_URL_TEMPLATE.format(year=year)
        content, aia_used = _download_bytes_strict_tls(url)
        if len(content) < 1000:
            raise ValueError(f"Unexpectedly small workbook downloaded for {year}: {len(content)} bytes")
        out_path = xlsx_dir / f"air4thai_pm25_{year}.xlsx"
        _atomic_write_bytes(content, out_path)
        print(f"  [fetch] {year}: {out_path.name} ({len(content):,} B, aia={aia_used})")
        downloaded[year] = out_path
        time.sleep(0.5)
    return downloaded


def _find_data_sheet_name(sheet_names: list[str]) -> str:
    """Handle Air4Thai's inconsistent annual sheet naming ('PM2.5', 'Data', 'DATA')."""
    preferred = ("pm2.5", "data")
    for name in sheet_names:
        if name.strip().lower() in preferred:
            return name
    return sheet_names[0]


def load_air4thai_daily_xlsx(
    xlsx_dir: Path,
    years: list[int],
) -> pd.DataFrame:
    """Parse annual Air4Thai daily-average PM2.5 Excel files for the 14 core PCD stations."""
    try:
        import openpyxl  # lazy import: not installed in lean CI/pipeline environments
    except ImportError as exc:
        raise ImportError(
            "openpyxl is required to read Air4Thai .xlsx files. Install it with: pip install openpyxl"
        ) from exc

    frames: list[pd.DataFrame] = []
    for year in years:
        path = _resolve_xlsx_path(xlsx_dir, year)
        if path is None:
            continue
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            sheet_name = _find_data_sheet_name(list(wb.sheetnames))
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))
        finally:
            wb.close()

        if not rows:
            continue
        header = [str(cell).strip().upper() if cell is not None else "" for cell in rows[0]]
        col_index = {code: idx for idx, code in enumerate(header) if code}

        records: list[dict[str, Any]] = []
        for row in rows[1:]:
            if not row or not isinstance(row[0], (datetime.datetime, datetime.date)):
                continue
            obs_dt = row[0].date() if isinstance(row[0], datetime.datetime) else row[0]
            obs_ts = pd.Timestamp(obs_dt)
            for sid, prov in STATION_PROVINCE.items():
                idx_opt = col_index.get(sid)
                if idx_opt is None or idx_opt >= len(row):
                    continue
                val = row[idx_opt]
                if isinstance(val, (int, float)) and not isinstance(val, bool) and np.isfinite(val) and val >= 0.0:
                    records.append(
                        {
                            "obs_date": obs_ts,
                            "station_id": sid,
                            "Province": prov,
                            "air4thai_pm25": float(val),
                        }
                    )
        if records:
            frames.append(pd.DataFrame(records))

    if not frames:
        return pd.DataFrame(columns=["obs_date", "station_id", "Province", "air4thai_pm25"])

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["obs_date", "station_id"], keep="last")
    return df.sort_values(["obs_date", "Province", "station_id"]).reset_index(drop=True)


def load_cams_daily_features(
    merged_path: Path | None = None,
    raw_openmeteo_path: Path | None = None,
    *,
    min_hours: int = MIN_DAILY_CAMS_HOURS,
) -> pd.DataFrame:
    """Aggregate hourly Open-Meteo CAMS + weather + FIRMS data to daily province level."""
    usecols = [
        "Datetime",
        "Province",
        "PM25",
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "surface_pressure",
        "wind_speed_10m",
        "hotspot_count",
        "frp_sum",
    ]
    resolved_merged = merged_path if merged_path is not None else resolve_merged_dataset_path()
    df = pd.read_csv(resolved_merged, usecols=usecols)
    df["Datetime"] = pd.to_datetime(df["Datetime"])

    if raw_openmeteo_path is not None and raw_openmeteo_path.exists():
        raw_df = pd.read_csv(raw_openmeteo_path, usecols=["Datetime", "Province", "PM25"])
        raw_df["Datetime"] = pd.to_datetime(raw_df["Datetime"])
        extra = raw_df.merge(
            df[["Datetime", "Province"]].drop_duplicates(),
            on=["Datetime", "Province"],
            how="left",
            indicator=True,
        )
        extra = extra[extra["_merge"] == "left_only"].drop(columns=["_merge"])
        if not extra.empty:
            df = pd.concat([df, extra], ignore_index=True)

    df["obs_date"] = df["Datetime"].dt.normalize()
    daily = (
        df.groupby(["obs_date", "Province"], as_index=False)
        .agg(
            cams=("PM25", "mean"),
            cams_n_hours=("PM25", "count"),
            temp=("temperature_2m", "mean"),
            rh=("relative_humidity_2m", "mean"),
            precip=("precipitation", "sum"),
            press=("surface_pressure", "mean"),
            wind=("wind_speed_10m", "mean"),
            hotspots=("hotspot_count", "first"),
            frp_sum=("frp_sum", "first"),
        )
    )
    daily = daily[daily["cams_n_hours"] >= min_hours].copy()
    daily["hotspots_log"] = np.log1p(daily["hotspots"].fillna(0.0).clip(lower=0.0))
    daily["frp_log"] = np.log1p(daily["frp_sum"].fillna(0.0).clip(lower=0.0))
    daily["year"] = daily["obs_date"].dt.year.astype(int)
    daily["month"] = daily["obs_date"].dt.month.astype(int)
    daily["is_haze"] = daily["month"].isin(HAZE_MONTHS).astype(float)
    return daily.sort_values(["obs_date", "Province"]).reset_index(drop=True)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute Bias (pred - true), MAE, RMSE, and Pearson r on finite pairs."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[mask]
    yp = yp[mask]
    n = int(len(yt))
    if n == 0:
        return {
            "n_days": 0,
            "air4thai_mean": float("nan"),
            "pred_mean": float("nan"),
            "bias": float("nan"),
            "mae": float("nan"),
            "rmse": float("nan"),
            "pearson_r": float("nan"),
        }
    err = yp - yt
    corr = float(np.corrcoef(yt, yp)[0, 1]) if n > 1 and np.std(yt) > 0 and np.std(yp) > 0 else float("nan")
    return {
        "n_days": n,
        "air4thai_mean": float(np.mean(yt)),
        "pred_mean": float(np.mean(yp)),
        "bias": float(np.mean(err)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "pearson_r": corr,
    }


def compute_threshold_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute exceedance confusion matrix and Recall/Precision/F1 at ``threshold``."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    mask = np.isfinite(yt) & np.isfinite(yp)
    t_pos = yt[mask] >= threshold
    p_pos = yp[mask] >= threshold
    tp = int((t_pos & p_pos).sum())
    fn = int((t_pos & ~p_pos).sum())
    fp = int((~t_pos & p_pos).sum())
    tn = int((~t_pos & ~p_pos).sum())
    recall = tp / max(1, tp + fn)
    precision = tp / max(1, tp + fp)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "n_days": int(mask.sum()),
        "actual_pos_days": int(t_pos.sum()),
        "pred_pos_days": int(p_pos.sum()),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "recall": float(recall),
        "precision": float(precision),
        "f1": float(f1),
    }


def evaluate_cams_vs_air4thai(
    cams_daily: pd.DataFrame,
    air4thai_station_daily: pd.DataFrame,
    *,
    eval_years: tuple[int, ...] = (2023, 2024, 2025),
    station_coords: dict[str, tuple[float, float]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build daily paired dataset and thesis-ready validation summary tables.

    Returns ``(paired_df, summary_df, station_df, threshold_df, annual_context_df)``.
    """
    primary_rows = air4thai_station_daily[
        air4thai_station_daily.apply(
            lambda r: PRIMARY_STATIONS.get(str(r["Province"])) == str(r["station_id"]),
            axis=1,
        )
    ][["obs_date", "Province", "air4thai_pm25", "station_id"]].rename(
        columns={"air4thai_pm25": "a4t_primary", "station_id": "primary_station_id"}
    )

    province_agg = (
        air4thai_station_daily.groupby(["obs_date", "Province"], as_index=False)
        .agg(
            a4t_median=("air4thai_pm25", "median"),
            a4t_max=("air4thai_pm25", "max"),
            n_stations=("station_id", "count"),
        )
    )

    paired = (
        cams_daily.merge(primary_rows, on=["obs_date", "Province"], how="inner")
        .merge(province_agg, on=["obs_date", "Province"], how="inner")
    )
    paired["season"] = np.where(paired["is_haze"] == 1.0, "Haze (Jan-Apr)", "Non-Haze (May-Dec)")

    eval_df = paired[paired["year"].isin(eval_years)].copy()

    summary_rows: list[dict[str, Any]] = []

    def _add_summary(slice_type: str, slice_label: str, target_col: str, frame: pd.DataFrame) -> None:
        m = compute_regression_metrics(frame[target_col].to_numpy(), frame["cams"].to_numpy())
        summary_rows.append(
            {
                "slice_type": slice_type,
                "slice_label": slice_label,
                "target": target_col,
                **m,
            }
        )

    _add_summary("overall", f"{min(eval_years)}-{max(eval_years)}", "a4t_primary", eval_df)
    _add_summary("overall", f"{min(eval_years)}-{max(eval_years)}", "a4t_median", eval_df)

    for year in sorted(paired["year"].unique()):
        _add_summary("year", str(int(year)), "a4t_primary", paired[paired["year"] == year])

    for season in ("Haze (Jan-Apr)", "Non-Haze (May-Dec)"):
        _add_summary("season", season, "a4t_primary", eval_df[eval_df["season"] == season])

    regime_masks: list[tuple[str, pd.Series]] = [
        ("< 37.5 (Normal)", eval_df["a4t_primary"] < 37.5),
        ("37.5 - 75.0 (Orange)", (eval_df["a4t_primary"] >= 37.5) & (eval_df["a4t_primary"] <= 75.0)),
        ("> 75.0 (Red)", eval_df["a4t_primary"] > 75.0),
    ]
    for label, mask in regime_masks:
        _add_summary("pcd_regime", label, "a4t_primary", eval_df[mask])

    for prov in PROVINCES:
        sub = eval_df[eval_df["Province"] == prov]
        _add_summary("province", f"{prov} ({PRIMARY_STATIONS[prov]})", "a4t_primary", sub)

    summary_df = pd.DataFrame(summary_rows)

    # Individual station breakdown across eval_years
    st_paired = air4thai_station_daily[
        air4thai_station_daily["obs_date"].dt.year.isin(eval_years)
    ].merge(cams_daily[["obs_date", "Province", "cams"]], on=["obs_date", "Province"], how="inner")

    station_rows: list[dict[str, Any]] = []
    for sid in sorted(STATION_PROVINCE):
        prov = STATION_PROVINCE[sid]
        sub = st_paired[st_paired["station_id"] == sid]
        dist_km = float("nan")
        if station_coords and sid in station_coords:
            plat, plon = PROVINCE_COORDS[prov]["lat"], PROVINCE_COORDS[prov]["lon"]
            slat, slon = station_coords[sid]
            dist_km = round(_haversine_km(plat, plon, slat, slon), 2)
        m = compute_regression_metrics(sub["air4thai_pm25"].to_numpy(), sub["cams"].to_numpy())
        station_rows.append(
            {
                "station_id": sid,
                "Province": prov,
                "is_primary": PRIMARY_STATIONS[prov] == sid,
                "distance_km": dist_km,
                **m,
            }
        )
    station_df = pd.DataFrame(station_rows)

    threshold_rows: list[dict[str, Any]] = []
    for thr in (37.5, 75.0):
        tm = compute_threshold_metrics(eval_df["a4t_primary"].to_numpy(), eval_df["cams"].to_numpy(), thr)
        threshold_rows.append({"target": "a4t_primary", "scope": f"{min(eval_years)}-{max(eval_years)}", **tm})
    threshold_df = pd.DataFrame(threshold_rows)

    annual_rows: list[dict[str, Any]] = []
    for year, grp in eval_df.groupby("year"):
        a4t_m = float(grp["a4t_primary"].mean())
        cams_m = float(grp["cams"].mean())
        annual_rows.append(
            {
                "year": int(year),
                "n_province_days": int(len(grp)),
                "air4thai_mean": a4t_m,
                "cams_mean": cams_m,
                "ratio_a4t_to_cams": (a4t_m / cams_m) if cams_m > 0 else float("nan"),
                "hotspot_count_mean": float(grp["hotspots"].mean()),
                "frp_sum_mean": float(grp["frp_sum"].mean()),
                "precip_mean": float(grp["precip"].mean()),
                "rh_mean": float(grp["rh"].mean()),
                "wind_mean": float(grp["wind"].mean()),
            }
        )
    annual_context_df = pd.DataFrame(annual_rows)

    return paired, summary_df, station_df, threshold_df, annual_context_df


def fit_predict_bias_corrections(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Fit 9 leak-free CAMS->Air4Thai calibrators strictly on ``train_df`` and predict ``test_df``."""
    tr = train_df.reset_index(drop=True)
    te = test_df.reset_index(drop=True)
    preds: dict[str, np.ndarray] = {}

    preds["0_Raw_CAMS"] = te["cams"].to_numpy(dtype=float)

    offset = float(np.mean(tr["a4t_primary"] - tr["cams"]))
    preds["1_Global_Offset"] = np.clip(te["cams"].to_numpy(dtype=float) + offset, 0.0, None)

    glob_lm = LinearRegression().fit(tr[["cams"]], tr["a4t_primary"])
    preds["2_Global_Linear"] = np.clip(glob_lm.predict(te[["cams"]]), 0.0, None)

    params: dict[str, float] = {
        "global_offset": offset,
        "global_linear_slope": float(glob_lm.coef_[0]),
        "global_linear_intercept": float(glob_lm.intercept_),
    }

    p_pred = np.zeros(len(te), dtype=float)
    for prov, grp in te.groupby("Province"):
        sub_tr = tr[tr["Province"] == prov]
        if sub_tr.empty:
            p_pred[grp.index] = preds["2_Global_Linear"][grp.index]
            continue
        lm = LinearRegression().fit(sub_tr[["cams"]], sub_tr["a4t_primary"])
        p_pred[grp.index] = np.clip(lm.predict(grp[["cams"]]), 0.0, None)
    preds["3_Prov_Linear"] = p_pred

    ps_pred = np.zeros(len(te), dtype=float)
    for (prov, hz), grp in te.groupby(["Province", "is_haze"]):
        sub_tr = tr[(tr["Province"] == prov) & (tr["is_haze"] == hz)]
        if sub_tr.empty:
            sub_tr = tr[tr["Province"] == prov]
        if sub_tr.empty:
            ps_pred[grp.index] = preds["2_Global_Linear"][grp.index]
            continue
        lm = LinearRegression().fit(sub_tr[["cams"]], sub_tr["a4t_primary"])
        ps_pred[grp.index] = np.clip(lm.predict(grp[["cams"]]), 0.0, None)
    preds["4_Prov_Season_Linear"] = ps_pred

    qm_pred = np.zeros(len(te), dtype=float)
    q_grid = np.linspace(0.0, 1.0, 201)
    for prov, grp in te.groupby("Province"):
        sub_tr = tr[tr["Province"] == prov]
        if sub_tr.empty:
            qm_pred[grp.index] = preds["2_Global_Linear"][grp.index]
            continue
        x_q = np.quantile(sub_tr["cams"].to_numpy(dtype=float), q_grid)
        y_q = np.quantile(sub_tr["a4t_primary"].to_numpy(dtype=float), q_grid)
        ux, idx = np.unique(x_q, return_index=True)
        uy = y_q[idx]
        qm_pred[grp.index] = np.clip(np.interp(grp["cams"].to_numpy(dtype=float), ux, uy), 0.0, None)
    preds["5_Prov_QuantileMap"] = qm_pred

    iso_pred = np.zeros(len(te), dtype=float)
    for prov, grp in te.groupby("Province"):
        sub_tr = tr[tr["Province"] == prov]
        if sub_tr.empty:
            iso_pred[grp.index] = preds["2_Global_Linear"][grp.index]
            continue
        iso = IsotonicRegression(y_min=0.0, out_of_bounds="clip")
        iso.fit(sub_tr["cams"].to_numpy(dtype=float), sub_tr["a4t_primary"].to_numpy(dtype=float))
        iso_pred[grp.index] = np.clip(iso.predict(grp["cams"].to_numpy(dtype=float)), 0.0, None)
    preds["6_Prov_Isotonic"] = iso_pred

    feat_cols = ["cams", "is_haze", "temp", "rh", "precip", "press", "wind", "hotspots_log", "frp_log"]
    if all(col in tr.columns and col in te.columns for col in feat_cols) and tr[feat_cols].notna().all().all():
        tr_d = pd.get_dummies(tr[feat_cols + ["Province"]], columns=["Province"], dtype=float)
        te_d = pd.get_dummies(te[feat_cols + ["Province"]], columns=["Province"], dtype=float).reindex(
            columns=tr_d.columns, fill_value=0.0
        )
        te_d = te_d.fillna(tr_d.median())
        sc = StandardScaler().fit(tr_d)
        ridge = Ridge(alpha=50.0).fit(sc.transform(tr_d), tr["a4t_primary"])
        preds["7_CAMS+Met+Fire_Ridge"] = np.clip(ridge.predict(sc.transform(te_d)), 0.0, None)

        tr_d2 = tr_d.copy()
        te_d2 = te_d.copy()
        tr_d2["cams_log"] = np.log1p(tr["cams"].clip(lower=0.0))
        te_d2["cams_log"] = np.log1p(te["cams"].clip(lower=0.0))
        sc2 = StandardScaler().fit(tr_d2)
        ridge_log = Ridge(alpha=50.0).fit(sc2.transform(tr_d2), np.log1p(tr["a4t_primary"]))
        preds["8_CAMS+Met+Fire_LogRidge"] = np.clip(
            np.expm1(ridge_log.predict(sc2.transform(te_d2))),
            0.0,
            None,
        )

    return preds, params


def run_bias_correction_ablation(
    paired_df: pd.DataFrame,
    splits: tuple[tuple[tuple[int, ...], int], ...] = DEFAULT_ABLATION_SPLITS,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Run strictly chronological bias-correction ablation across ``splits``."""
    rows: list[dict[str, Any]] = []
    learned_params: dict[str, dict[str, float]] = {}

    for train_years, test_year in splits:
        tr = paired_df[paired_df["year"].isin(train_years)].reset_index(drop=True)
        te = paired_df[paired_df["year"] == test_year].reset_index(drop=True)
        if tr.empty or te.empty:
            continue
        split_label = f"{'-'.join(str(y) for y in train_years)}->{test_year}"
        preds, params = fit_predict_bias_corrections(tr, te)
        learned_params[split_label] = params

        y_true = te["a4t_primary"].to_numpy(dtype=float)
        haze_mask = te["is_haze"].to_numpy(dtype=float) == 1.0
        for method, y_pred in preds.items():
            reg = compute_regression_metrics(y_true, y_pred)
            haze_reg = compute_regression_metrics(y_true[haze_mask], y_pred[haze_mask])
            t37 = compute_threshold_metrics(y_true, y_pred, 37.5)
            t75 = compute_threshold_metrics(y_true, y_pred, 75.0)
            rows.append(
                {
                    "split": split_label,
                    "n_train": int(len(tr)),
                    "n_test": int(len(te)),
                    "method": method,
                    "bias": reg["bias"],
                    "mae": reg["mae"],
                    "rmse": reg["rmse"],
                    "pearson_r": reg["pearson_r"],
                    "haze_mae": haze_reg["mae"],
                    "haze_bias": haze_reg["bias"],
                    "recall_37_5": t37["recall"],
                    "precision_37_5": t37["precision"],
                    "f1_37_5": t37["f1"],
                    "fp_37_5": t37["fp"],
                    "recall_75_0": t75["recall"],
                    "precision_75_0": t75["precision"],
                    "f1_75_0": t75["f1"],
                    "fp_75_0": t75["fp"],
                }
            )

    return pd.DataFrame(rows), learned_params


def _print_console_summary(
    summary_df: pd.DataFrame,
    threshold_df: pd.DataFrame,
    annual_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
) -> None:
    print("\n=== Historical Validation: Open-Meteo CAMS vs Air4Thai PCD ===")
    print(summary_df.round(3).to_string(index=False))
    print("\n=== Threshold Detection (CAMS vs Air4Thai Primary) ===")
    print(threshold_df.round(4).to_string(index=False))
    print("\n=== Annual Fire/Weather Context ===")
    print(annual_df.round(2).to_string(index=False))
    if not ablation_df.empty:
        print("\n=== Leak-Free Bias-Correction Ablation ===")
        cols = [
            "split",
            "method",
            "bias",
            "mae",
            "rmse",
            "pearson_r",
            "f1_37_5",
            "f1_75_0",
            "fp_75_0",
        ]
        print(ablation_df[cols].round(3).to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline historical validation: Open-Meteo CAMS vs Air4Thai PCD daily Excel archives.",
    )
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=list(DEFAULT_YEARS),
        help="Annual Air4Thai Excel years to load (default: 2023 2024 2025 2026).",
    )
    parser.add_argument(
        "--eval-years",
        nargs="+",
        type=int,
        default=[2023, 2024, 2025],
        help="Years included in overall/season/regime/province/station summaries (default: 2023 2024 2025).",
    )
    parser.add_argument(
        "--xlsx-dir",
        type=Path,
        default=DEFAULT_XLSX_DIR,
        help="Directory holding Air4Thai annual .xlsx workbooks (default: data/raw/air4thai_daily_xlsx).",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download missing Air4Thai annual .xlsx files via strict TLS + RFC 5280 AIA.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download Air4Thai annual .xlsx files even if cached locally.",
    )
    parser.add_argument(
        "--merged-path",
        type=Path,
        default=None,
        help="Optional override path for openmeteo_firms_merged.csv(.gz).",
    )
    parser.add_argument(
        "--raw-openmeteo-path",
        type=Path,
        default=None,
        help="Optional raw Open-Meteo CSV extending CAMS coverage beyond merged dataset (e.g., 2026 H1).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where CSV/JSON summary tables will be saved.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print metrics to stdout without writing output files.",
    )
    args = parser.parse_args(argv)

    if args.download or args.force_download:
        print(f"Downloading Air4Thai annual PM2.5 Excel files into {args.xlsx_dir} ...")
        download_air4thai_daily_xlsx(args.years, args.xlsx_dir, force=bool(args.force_download))

    air4thai_df = load_air4thai_daily_xlsx(args.xlsx_dir, args.years)
    if air4thai_df.empty:
        print(
            f"No Air4Thai Excel data found in {args.xlsx_dir}. "
            "Pass --download or place air4thai_pm25_<YYYY>.xlsx files there.",
            file=sys.stderr,
        )
        return 1

    cams_df = load_cams_daily_features(
        merged_path=args.merged_path,
        raw_openmeteo_path=args.raw_openmeteo_path,
    )
    paired_df, summary_df, station_df, threshold_df, annual_df = evaluate_cams_vs_air4thai(
        cams_df,
        air4thai_df,
        eval_years=tuple(args.eval_years),
    )
    ablation_df, learned_params = run_bias_correction_ablation(paired_df)

    _print_console_summary(summary_df, threshold_df, annual_df, ablation_df)

    if args.dry_run:
        print("\n[dry-run] No output files written.")
        return 0

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_csv(summary_df, out_dir / "cams_vs_air4thai_summary.csv")
    _atomic_write_csv(station_df, out_dir / "cams_vs_air4thai_stations.csv")
    _atomic_write_csv(threshold_df, out_dir / "cams_vs_air4thai_thresholds.csv")
    _atomic_write_csv(annual_df, out_dir / "cams_vs_air4thai_annual_context.csv")
    _atomic_write_csv(ablation_df, out_dir / "bias_correction_ablation.csv")

    metadata: dict[str, Any] = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "years_requested": [int(y) for y in args.years],
        "eval_years": [int(y) for y in args.eval_years],
        "n_paired_province_days": int(len(paired_df)),
        "cams_date_min": str(cams_df["obs_date"].min().date()),
        "cams_date_max": str(cams_df["obs_date"].max().date()),
        "air4thai_date_min": str(air4thai_df["obs_date"].min().date()),
        "air4thai_date_max": str(air4thai_df["obs_date"].max().date()),
        "primary_stations": PRIMARY_STATIONS,
        "station_count": len(STATION_PROVINCE),
        "learned_global_params": learned_params,
    }
    _atomic_write_json(metadata, out_dir / "validation_metadata.json")
    print(f"\nSaved validation reports to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
