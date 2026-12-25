# PROGRESS.md — Probabilistic PM2.5 Upgrade Tracker

> Active Branch: `main` | Baseline Commit: `f041f3c` | Last Updated: `2026-12-25`

---

## 1. Locked Decisions Log

| # | Decision | Selected Choice | Confirmed On |
|---|---|---|---|
| D1 | Chronological Split (`M0`–`M4`) | **Option B:** `Train: 2023`, `Cal: 2024`, `Online Test: 2025` (full-year seasonal calibration for fair Static CQR baseline) | 2026-12-13 |
| D2 | Point vs. Quantile Architecture | **Option B:** Separate Point `.ubj` (5 buckets) + Multi-Quantile `.ubj` (5 buckets, $\tau \in \{0.05, 0.25, 0.50, 0.75, 0.95\}$) under `artifacts/ <= 15 MiB`; Fan Chart centered on `p50` with `ci50` & `ci90` | 2026-12-13 |
| D3 | ACI State & Workflow Order | **40 states** (`8 provinces × 5 horizon buckets`) at `predictions/aci_state.json`; run `evaluate_daily.py` **before** `predict.py` in `.github/workflows/daily_fetch.yml` | 2026-12-13 |
| D4 | Risk-Based Alerting (`notify.py`) | Trigger on conformal `ci90_upper` + `p50` at `37.5` & `75.0` µg/m³ (`Watch`: `p50 < T` & `ci90_upper >= T`; `Confirmed Alert`: `p50 >= T`); display-only interpolated $P(\text{PM2.5} > T)$ | 2026-12-13 |
| D5 | `Train 2023` Tree Selection | 4-fold Blocked Temporal CV (7-day purge gap) inside `2023` to pick `best_n_estimators[b]` across all seasons, then refit on 100% of `Train 2023` | 2026-12-13 |
| D6 | Province Target Encoding Boundary | Production `train_quantile.py` defaults to `PROVINCE_MEAN_MAP` (`app/config.py`) so `app/predict.py` builds 1 shared `X` matrix; Phase 3 passes strict `2023`-only `province_mean_map_2023` | 2026-12-13 |
| D7 | `Cal 2024` Tuning `(lambda_b, gamma_b)` | 4-fold Quarterly OOF Blocked Temporal CV (7-day purge gap) × Joint 2D Grid (30 combos/bucket) via shared causal simulator; objective `Winkler_90 + 50.0 * |PICP_90 - 0.90|` | 2026-12-13 |
| D8 | Size Budget & Promotion Safety | `max_depth=4`, CV cap `220`, target `<= 14.0 MiB` (`<= 15.0 MiB` hard gate) with auto-shrink `200->180->160->140` (+ `depth=3` fallback); temp staging + bundle smoke test; `--init-aci-state` refuses overwrite when `n_updates > 0` without `--force-reset-aci` | 2026-12-13 |
| D9 | Phase 3 Point Baseline Training (`M0`/`M1`) | 4-fold Blocked Temporal CV inside `Train 2023` (7-day purge gap, `eval_metric="mae"`, `max_depth=5`, `cv_cap=500`) + full-2023 refit with strict `province_mean_map_2023` (apples-to-apples with `M2–M4`) | 2026-12-13 |
| D10 | Phase 3 Online Test 2025 Init | Clean Cold-Start at `2025-01-01` (`alpha=0.05`, `v_ema=v_cal`) via shared `simulate_causal_bucket_aci()` | 2026-12-13 |
| D11 | Phase 3 Statistical Scope | `by_season` by `target_dt` month; Paired Wilcoxon + Holm–Bonferroni across `overall`, `by_bucket`, and `burning_jan_apr`; Cost-Sensitive Alerting across `point`, `p50`, and `M0–M4` `ci90_upper` | 2026-12-13 |
| D12 | Phase 3 Province Breakdown & Tests | Include `by_province` (8 provinces) in `probabilistic_backtest_metrics.json` (9 top-level keys, `< 500 KB`) and add fast unit test suite `tests/test_benchmark_probabilistic.py` | 2026-12-13 |
| D13 | Phase 4 Actuals Resolution (`evaluate_daily.py`) | **Union + Raw Override:** default mode unions `dashboard_data.csv` (`is_predicted=False`) with `openmeteo_all_provinces.csv` (`Datetime < cutoff_now`, `keep="last"`); explicit `--raw-data-path` reads raw only; explicit custom `--data-path` reads dashboard only | 2026-12-13 |
| D14 | Phase 4 ACI State Save Guard | Persist `predictions/aci_state.json` ONLY when `updates_applied > 0` or the target file does not yet exist (zero noisy diffs on Day-1 legacy rows or idempotent re-runs) | 2026-12-13 |
| D15 | Phase 4 Sanity Check Scope | 3-point backward-compatible validation in `app/sanity_check.py`: `predictions_7d.csv` (7 prob cols), `predictions_history.csv` latest origin (bands + `sigma_used > 0` + `alpha`), and `predictions/aci_state.json` (40 states + bounds + EMA > 0) | 2026-12-13 |
| D16 | Phase 4 Local Test Suite Layout | Add non-`geopandas` `tests/test_sanity_check_probabilistic.py` + expand `tests/test_evaluate_daily.py` & `tests/test_model_and_predict.py` (including E2E `evaluate_daily -> predict -> sanity_check`), keeping `tests/test_geo_and_sanity.py` intact for CI | 2026-12-13 |
| D17 | Phase 4 Live Repo CSV Policy | Do NOT overwrite committed live CSVs (`predictions/*.csv`, `dashboard_data.csv`, `aci_state.json`) during Phase 4; verify `python app/sanity_check.py` backward compatibility on live files + full v3 E2E in `tmp_path` via `pytest` | 2026-12-13 |
| D18 | Phase 5 Alert Threshold & Summary (`notify.py`) | v3 default `(37.5, 75.0)` (`>=`); explicit `threshold`/`NOTIFY_THRESHOLD` overrides Orange threshold (if `>= 75.0`, Red-only); Alert lists only `Watch`/`Confirmed` provinces like v2; calm `--daily-summary` lists all 8 provinces when all `NORMAL`; legacy fallback keeps `> 50` untouched | 2026-12-13 |
| D19 | Phase 5 Dashboard Probabilistic Scope | Upgrade Tab 1 + Tab 5 per `PLAN.md` plus non-breaking `90% Upper` sub-label on KPI Card #2 and `90% Upper` + `Watch`/`Confirmed` badge on Tab 0 (`render_province_overview` 24h aligned with `notify.py`); keep Tab 2 untouched in Phase 5 | 2026-12-13 |
| D20 | Phase 5 Tab 5 Calibration Layout | 3 blocks: (1) Live Probabilistic KPIs (`PICP 90%`/`50%`, `MPIW 90%`, `Winkler 90%` with waiting notice while `NaN`, fixing `eval_df` merge clobber), (2) `M0`–`M4` chart & Overall table (column `"Model"`, never `"Method"`) + Expanders (Regime/Season & Cost-Sensitive 24h Alerting), (3) Expander for 40-State Live ACI Snapshot | 2026-12-13 |
| D21 | Phase 5 Live CSV Policy & Test Expansion | Keep live repo CSVs untouched (D17); add `now_th` kwarg to `run_notify()` and `--data-path` CLI arg; fix date-hardcoded `test_notify.py` case and expand `test_notify.py` + `test_dashboard_theme.py` (v3 Fan Chart Light/Dark, 5 Risk Tiers, display-only `prob_gt_*`, Tab 5 backtest/ACI) in Phase 5 | 2026-12-13 |
| D22 | Phase 6 Local Geo Env Parity | Install pinned `geopandas==1.2.1` and `shapely==2.2.0` locally so bare `python -m pytest -v` executes 100% of all 9 test suites (including `tests/test_geo_and_sanity.py`) matching GitHub Actions CI | 2026-12-13 |
| D23 | Phase 6 Targeted Gaps & CI Gate | Avoid duplicating Phase 2–5 tests; add only (1) v3 `AppTest` in `tests/test_dashboard_theme.py` via cache-keyed optional env path overrides in `app/main.py`, (2) plain-text causal order test for `daily_fetch.yml` in `tests/test_sanity_check_probabilistic.py`, and (3) `python app/sanity_check.py` step in `.github/workflows/ci.yml` | 2026-12-13 |
| D24 | Phase 6 `README.md` `v3.0.0` Sync | Upgrade `README.md` to `v3.0.0` (preserve Phase 2 point tables + add verified `M0`–`M4` Overall/Regime/Season/Wilcoxon/Cost-Sensitive Alerting tables, `.ubj` `11.31 MiB` tree, causal pipeline order, two-tier alerting, `v2→v3` changelog, and links to `MATH_SPEC.md`, `docs/audit_summary.md`, `PROGRESS.md`) | 2026-12-13 |
| D25 | Phase 6 Release Commit & Push Policy | Keep live repo CSVs untouched (D17); finish with local commit `chore(release): ...` on `main` (no auto `git push`), report all 7 commits & Exit Gate results for user approval before pushing and triggering GitHub Actions daily workflow | 2026-12-13 |
| D26 | `v3.0.1` Hardening — No Retrain Policy | Keep `artifacts/*.ubj` (`11,855,122 B`), `conformal_calibration.json`, and `probabilistic_backtest_metrics.json` 100% untouched; defer next model retrain (`Train 2023–2024 / Cal 2025 / Test 2026`) to `v3.1` after full 2026 data closes | 2026-12-20 |
| D27 | `v3.0.1` Pipeline & ACI Stability | Remove redundant `fetch_forecast.py`, bump `fetch_open_meteo()` to `forecast_days=8`, upsert composite keys + atomic CSV writes, commit & push before `notify.py`, and group matured ACI errors by 24h `_eval_cycle` anchored to `now_ts` | 2026-12-20 |
| D28 | `v3.0.1` UI Parity, Border Map & Perf | Upgrade Expert Tab 2 + KPI #2 to CQR-ACI, add WCAG AA Light/Dark palettes & `theme=None` on all Plotly charts, replace rectangular border heuristic with Shapely polygon check, add `if tab.open:` lazy tabs, mtime-keyed cache, and `load_quantiles=False` in dashboard | 2026-12-20 |
| D29 | `v3.0.1` Repo Hygiene & CI Gates | Split `requirements-notebooks.txt`, add `pyproject.toml` (`ruff` + `pytest`) & `LICENSE` (MIT), ignore local `docs/` thesis drafts, and expand `ci.yml` with `ruff check`, artifact size gate, `pytest -v`, `sanity_check.py`, and `notify.py --dry-run --daily-summary` | 2026-12-20 |
| D30 | `v3.0.2` FIRMS Migration & Pipeline Speedup | Migrate retired `VIIRS_SNPP_NRT`/`SP` (ended `2026-11-02`) to single-satellite **`VIIRS_NOAA20_NRT`** (1:1 training scale parity) with automatic **`VIIRS_NOAA21_NRT`** failover and `FIRMS_SOURCE` override; soft-fail with `data/processed/firms_status.json`, GitHub `::warning::`, `sanity_check.py` check (+ `--strict-firms`), and `notify.py` degraded note on `status=="error"`; trim daily workflow via lean `requirements-pipeline.txt` and bounded retries | 2026-12-20 |
| D31 | `v3.0.3` Legacy Cleanup & Archiving | Remove unused OOP wrappers (`HotspotVolatilityScaler`, `AsymmetricCQRCalibrator`) from `src/modeling/conformal.py` (retaining pure CQR functions + full interval metric coverage in `tests/test_conformal_aci.py`); archive Phase 1 assets (`notebooks/`, `picture/`, `pm25_features.json`, `xgb_predictions_test.csv`) to `archive/phase1/` with README | 2026-12-20 |
| D32 | `v3.0.3` Dataset Compression & Offline Tests | Losslessly compress `data/processed/openmeteo_firms_merged.csv` (`17.64 MiB`) to `.csv.gz` (`2.82 MiB`, exact `assert_frame_equal` parity) without rewriting `.git` history; add `resolve_merged_dataset_path()` wired across all 4 modeling callers; add mocked `tests/test_offline_scripts.py` (12 suites total) | 2026-12-20 |
| D33 | `v3.0.3` Modular Streamlit UI (`app/ui/`) | Split `app/main.py` (`2,768` lines) & `app/components.py` (`2,433` lines) into 6 cohesive modules under `app/ui/` (`theme`, `data_loader`, `charts`, `cards`, `tabs_simple`, `tabs_expert`); retain thin backward-compatible facades (keeping singleton `import streamlit as st` for test monkeypatches) and expand AST `theme=None` check across `app/main.py` + `app/ui/*.py` | 2026-12-20 |
| D34 | `v3.0.3` Dev Tooling & CI Security Gates | Add `.env.example`, `.pre-commit-config.yaml`, gradual `[tool.mypy]` (`mypy==2.5.0`, blocking gate in `ci.yml`, `explicit_package_bases=true`, `disable_error_code=["no-redef"]` for dual-import shims), and advisory `pip-audit==2.10.1` (`continue-on-error: true` in `ci.yml`) | 2026-12-20 |
| D35 | `v3.0.4` ACI Cycle Anchor & `17:17 ICT` Schedule | Anchor `DelayedFeedbackACI` 24h evaluation cycles to `sub["target_datetime"].max()` instead of `now_ts` (eliminates `h1_6` double-stepping under cron jitter while keeping multi-day catch-ups sequential and `h73_168` single-stepped); move `daily_fetch.yml` cron from `06:23 ICT` (`23 23 * * *`) to `17:17 ICT` (`17 10 * * *`) so afternoon VIIRS NOAA-20/21 overpasses arrive in NRT before forecasting the next morning peak (`h=13..17`) | 2026-12-21 |
| D36 | `v3.0.4` 4-Day Hotspot Proxy & Day-D Guard | Align `app/predict.py` future hotspot proxy window from 3 days (`>`) to exact 4 calendar days (`>=`) matching `build_features.py` `rolling(4)`; add double-layer Day-D guard in `fetch_daily.py` (`drop_incomplete_today_zeros=True`) and `predict.py` ignoring premature all-zero `today` rows before `15:00 ICT` | 2026-12-21 |
| D37 | `v3.0.4` `168h` Forecast Cap & Dashboard Accuracy | Cap `run_direct_predict()` strictly at `max_horizon_h = 168` (keeping `forecast_days=8` buffer in `fetch_daily.py`) and align `plot_7day_forecast()` to 7d actual + 168h forecast; fix Expert KPI #3 to exact latest `acq_date` (`24h`), bind Simple/Expert hotspot map sliders dynamically to CSV calendar span (fixing `+1` off-by-one), and keep `firms_recent_hotspots.csv` at 5 days | 2026-12-21 |
| D38 | `v3.0.4` Notify Cache & Tab 5 Metric Hygiene | Cache `predictions/.notify_state.json` across ephemeral GitHub Actions runners via `actions/cache/restore@v4` & `save@v4` (plus `workflow_dispatch.inputs.force_notify`); append `n_samples_prob` to `model_metrics.csv` for accurate probabilistic KPI weighting on transition rows and mask `h <= 1` Open-Meteo AQ (CAMS analysis-time leakage) | 2026-12-21 |
| D39 | `v3.0.4` Lint, Spec Sync & Offline Scripts | Add `extend-exclude = ["archive"]` in `pyproject.toml` and fix `B904` in `font_setup.py` for clean `ruff check .`; sync `MATH_SPEC.md` Tail Safety to `conformal.py` (`tail_cap_factor=1.25`), update `backtest_metrics.json` metadata paths (zero numeric edits), harden `fetch_nasa_firms.py` (MAP_KEY redaction + repo-relative output) and `merge_raw_data.py` (empty glob guard + output name) | 2026-12-21 |
| D40 | `v3.0.5` Thai Cross-Check Scope & Soft-Fail | Integrate **both Air4Thai (PCD ground stations) + GISTDA PM2.5 (satellite province-level)** in decoupled `app/thai_obs.py`, each soft-failing independently via `data/processed/thai_obs_status.json`; keep `artifacts/`, `model_metrics.csv`, `aci_state.json`, and `app/notify.py` 100% untouched | 2026-12-22 |
| D41 | `v3.0.5` Strict TLS + RFC 5280 AIA Resolver | Never disable TLS (`verify=False` forbidden). On `SSLCertVerificationError` from `air4thai.pcd.go.th` (missing `YR1 -> ISRG Root YR` intermediates), dynamically walk `caIssuers` AIA URLs (max 3 hops, allowlisted public CA hosts such as `*.lencr.org`) and verify strictly against `certifi` root CAs | 2026-12-22 |
| D42 | `v3.0.5` Spatial Mapping, 24h Freshness & Dual CSV | Map Air4Thai stations via Point-in-Polygon against `northern_8_provinces.geojson` (excluding false positives like `86t` Phitsanulok), drop stale stations `>24h` with automatic nearest-fresh fallback (`58t` → `o64`), map GISTDA strictly via `pv_idn` + ICT timestamp fix, and persist both daily 8-province summary (`thai_observations.csv`, non-clobbering upsert) and 22-station snapshot (`air4thai_stations_latest.csv`) | 2026-12-22 |
| D43 | `v3.0.5` Apples-to-Apples Ground-Truth Validation | Add decoupled `evaluate_thai_validation()` in `app/evaluate_daily.py` matching Air4Thai/GISTDA 24h averages against trailing 24h means (`>=18h`) of CAMS actuals and yesterday's `predictions_7d.csv` (before `predict.py` overwrites it) plus 1h GISTDA pairs; non-destructive upsert to `predictions/thai_validation_metrics.csv` | 2026-12-22 |
| D44 | `v3.0.5` Dashboard Views, Sanity Gate & Provenance | Add theme-aware Air4Thai comparison card + station expander in Simple Mode (`tabs_simple.py`/`cards.py`), Block 4 Cross-Check (8-province table, accumulated MAE/Bias KPIs + `theme=None` chart, 22-station expander) in Expert Tab 5 (`tabs_expert.py`), `--strict-thai-obs` gate in `sanity_check.py`, and clarify CAMS proxy vs Thai ground truth in UI & `README.md` | 2026-12-22 |
| D45 | `v3.0.6` Ops Reliability Scope | Bundle Open-Meteo batch/fallback + Telegram `if: failure()` workflow alert + Node 24 GitHub Actions bump (`daily_fetch.yml`, `ci.yml`) + FIRMS NRT `'type'` log polish; keep external cron-job.org trigger out of scope | 2026-12-25 |
| D46 | `v3.0.6` Open-Meteo Batch-First & Fallback | Replace 16 sequential calls with 2 batch calls (`forecast` 8d + `air-quality` 7d) normalized for N=1 dict & N>1 list; decoupled per-endpoint fallback (`timeout=60s`, `retries=4`, `backoff=3.0s`, `0.5s` pacing) + `10s` cooldown retry pass 2 | 2026-12-25 |
| D47 | `v3.0.6` Admin Telegram Failure Alert | Add `--failure-alert` CLI mode to `app/notify.py` defaulting to admin-only `--channel telegram` (bypasses CSV loading & SHA-256 dedup, reuses `send_telegram()` retry/redaction), wired via `if: failure()` + `continue-on-error: true` in `daily_fetch.yml` | 2026-12-25 |
| D48 | `v3.0.6` Git Handoff Policy | Rebase local `main` onto `origin/main` (`59be180`) first, commit locally as modular Conventional Commits, pass all CI gates locally, and stop before `git push` | 2026-12-25 |

---

## 2. Phase Checklist

### Phase 0 — Codebase Audit & Project Documentation
- [x] Inspect `src/`, `app/`, `artifacts/`, `data/processed/`, `predictions/`, `tests/`, `.github/workflows/`, `requirements.txt`
- [x] Verify `xgboost==3.2.0` multi-quantile `reg:quantileerror` + `.ubj` compression ratio (`~0.73x`)
- [x] Audit seasonal PM2.5 regime counts across `2023–2025` and baseline Phase 2 metrics
- [x] Lock design specs D1–D4 with user
- [x] Create `GEMINI.md`, `MATH_SPEC.md`, `PLAN.md`, `PROGRESS.md`, `docs/audit_summary.md`

### Phase 1 — Conformal & Delayed-Feedback ACI Core
- [x] Add `scipy==1.17.1` pin to `requirements.txt` (local `geopandas`/`shapely` still pending for full local `test_geo_and_sanity.py`)
- [x] Implement `src/modeling/conformal.py` (rearrangement, Asymmetric CQR, Hotspot-Weighted Volatility, 40-state Delayed-Feedback ACI, display-only $P(\text{PM2.5} > T)$)
- [x] Implement `tests/test_conformal_aci.py` (monotonicity, zero future leakage, idempotency, tail safety — `6 passed in 2.51s`)

### Phase 2 — Multi-Quantile XGBoost & `.ubj` Bundle
- [x] Extend `load_model_bundle()` in `src/preprocessing/build_features.py` (preserve v2 keys + add `quantiles`, `quantile_models`, `calibration`)
- [x] Implement `src/modeling/train_quantile.py` (2023 4-fold blocked CV + refit, Joint 2D OOF Cal 2024 tuning, idempotent `.json`→`.ubj` parity, auto-shrink staging, safe `--init-aci-state`)
- [x] Add `tests/test_train_quantile.py` & update `tests/test_model_and_predict.py` (`xgb_h1_6.ubj`, quantile/calibration assertions, v2 fallback test)
- [x] Run `train_quantile.py --promote --init-aci-state` and verify `artifacts/` `<= 15.0 MiB` (`11,855,122 B / 11.31 MiB` LF cross-platform, `10` `.ubj` + `0` legacy `.json` + `40` ACI states)
- [x] Run Phase 2 pytest suites (`29 passed`, `0` Phase 1–2 or dashboard/predict failures; 1 unrelated date-hardcoded baseline failure in `tests/test_notify.py::test_daily_summary_mode_and_threshold_override`, scheduled for Phase 5)

### Phase 3 — Offline Ablation Benchmark (`M0`–`M4`)
- [x] Implement `src/modeling/benchmark_probabilistic.py` (strict 2023 `province_mean_map_2023`, 4-fold Blocked CV for `M0/M1`, reuse `train_quantile.py` for `M2–M4`, Clean Cold-Start on `Online Test 2025`)
- [x] Add fast unit test suite `tests/test_benchmark_probabilistic.py` and verify pass before full benchmark (`15 passed, 1 skipped` pre-benchmark; `29 passed` across Phase 1–3, model/predict, and dashboard suites post-benchmark)
- [x] Run strict chronological `M0`–`M4` evaluation on `Online Test 2025` (`481,152` points: `M4` overall `Winkler_90=35.43 / PICP_90=0.8883` vs `M0` `44.96 / 0.8509`; `>75.0` regime `391.08 / 0.3290` vs `M0` `659.60 / 0.0687`; Burning Jan–Apr `61.72 / 0.8249` vs `M0` `85.55 / 0.6608`; Wilcoxon Holm `p_holm < 0.05` across overall & burning; 24h peak recall at `37.5`/`75.0` jumps from `65.7%/39.2%` to `95.6%/83.8%`)
- [x] Save reproducible results to `data/processed/probabilistic_backtest_metrics.json` (`79,063` bytes, 9 top-level keys, `artifacts/` & `predictions/` untouched) and create local commit `feat(benchmark): ...`

### Phase 4 — Production Pipeline Integration
- [x] Upgrade `app/evaluate_daily.py` (Union + Raw Override actuals `< cutoff_now`, rolling `picp_90`/`picp_50`/`mpiw_90`/`winkler_90`, causal `predictions/aci_state.json` update saved only when `updates_applied > 0` or missing)
- [x] Upgrade `app/predict.py` (backward-compatible probabilistic columns in `predictions_7d.csv`, `dashboard_data.csv`, `predictions_history.csv` with 7-col legacy backfill; preserve `Predicted_PM25` & `TreeSHAP`)
- [x] Upgrade `app/sanity_check.py` (3-point backward-compatible validation: `predictions_7d.csv`, `predictions_history.csv` latest origin, and `predictions/aci_state.json`)
- [x] Reorder `.github/workflows/daily_fetch.yml` (`evaluate_daily.py` before `predict.py`)
- [x] Add `tests/test_sanity_check_probabilistic.py`, expand `tests/test_evaluate_daily.py` & `tests/test_model_and_predict.py` (including E2E `evaluate_daily -> predict -> sanity_check`), verify `python app/sanity_check.py`, and create local commit `feat(pipeline): ...`

### Phase 5 — Dashboard Fan Charts & Risk-Based Alerts
- [x] Upgrade `app/notify.py` (`classify_risk_tier` + `format_prob_display`, two-tier `Watch`/`Confirmed` at `37.5`/`75.0` with Orange threshold override, display-only $P(\text{PM2.5} > T)$, `run_notify(now_th=...)`, `--data-path` CLI arg, legacy `> 50` fallback)
- [x] Upgrade `app/components.py` (`get_theme_palette` fan tokens, `plot_7day_forecast()` linear 50%/90% Fan Chart centered on `pm25_p50` with forecast-only peak & legacy fallback, `render_province_overview()` 24h `90% Upper` + risk badge)
- [x] Upgrade `app/main.py` (KPI Card #2 `90% Upper` sub-label, Tab 1 daily P50/CI90/risk table, Tab 5 Live prob metrics merge fix + `M0`–`M4` chart/Overall `"Model"` table + Regime/Season/Alerting & 40-State ACI expanders)
- [x] Fix & expand `tests/test_notify.py` and `tests/test_dashboard_theme.py` (5 tiers, display-only `prob_gt_*`, Light/Dark v3 Fan Chart, Tab 5 backtest/ACI, AppTest), run verification commands (`54 passed`), and create local commit `feat(ui,notify): ...`

### Phase 6 — Final Coverage Gaps, CI Hardening, E2E Verification & Docs Sync
- [x] Install pinned `geopandas==1.2.1` & `shapely==2.2.0` locally for 100% CI test parity
- [x] Add cache-keyed optional path overrides in `app/main.py` + v3 `AppTest` in `tests/test_dashboard_theme.py` + `daily_fetch.yml` causal order test in `tests/test_sanity_check_probabilistic.py`
- [x] Add `python app/sanity_check.py` step to `.github/workflows/ci.yml`
- [x] Sync `README.md` to `v3.0.0` (verified `M0`–`M4` tables, `.ubj` `11.31 MiB` architecture, causal pipeline order, two-tier alerting, `v2→v3` changelog, spec links)
- [x] Run all Exit Gates (`python -m pytest -v`: `65 passed` across all 9 suites, artifact size `11.31 MiB`, `sanity_check.py`, `notify.py --dry-run --daily-summary`), mark `PROGRESS.md` green, and create local commit `chore(release): ...` (do not `git push`)

### `v3.0.1` Hardening Pass (5-Phase Audit Remediation — Zero Model Retrain)
- [x] **H1 — Pipeline & Daily Workflow (`ecb3380`):** Hardened `daily_fetch.yml` (concurrency, timeout, commit-before-notify, `--check-freshness --require-probabilistic`, deleted redundant `fetch_forecast.py`), upgraded `fetch_daily.py` (`forecast_days=8`, composite-key upsert, atomic writes, retry/redaction, partial-province & FIRMS guards), fixed `predict.py` causal 3-day hotspot proxy & missing quantile/calibration guards
- [x] **H2 — ACI, Alerting & Modeling Guards (`e7f4fb6`):** Fixed `h7_24` daily ACI double-stepping (`_eval_cycle`), added NaN/corrupt-JSON/horizon guards in `conformal.py`, protected `model_metrics.csv` full-day counts in `evaluate_daily.py`, added freshness/dashboard/metrics gates to `sanity_check.py`, aligned Air4Thai levels + retry/redaction + daily dedup in `notify.py`, updated `train_xgboost.py` to `.ubj` with v3 manifest preservation, fixed bool JSON serialization in `benchmark_probabilistic.py`
- [x] **H3 — Streamlit UI, Theme Parity & Performance (`3235b73`):** Added `load_quantiles=False`, fixed Sidebar actual timestamp & >24h staleness banner, upgraded Expert Tab 2 + KPI #2 + Simple watch callouts, added WCAG AA Light/Dark palettes & `theme=None` on all 13 Plotly charts, replaced rectangle border check with Shapely polygon check, fixed `NaN` crashes, fixed Tab 5 live merge precedence, and added `if tab.open:` lazy tabs + mtime-keyed cache
- [x] **H4 — Repo Hygiene, CI Gates & Docs Sync:** Cleaned orphaned bytecode, split `requirements-notebooks.txt`, added `pyproject.toml` (`ruff` + `pytest`), `LICENSE` (MIT), `.gitattributes` (`*.ubj binary`), hardened `ci.yml`, and synchronized `README.md`, `MATH_SPEC.md`, `PLAN.md`, `PROGRESS.md`, `docs/audit_summary.md`
- [x] **H5 — Expanded QA Suite & Final Verification:** Added `tests/test_fetch_daily.py` and expanded `test_sanity_check_probabilistic.py`, `test_conformal_aci.py`, `test_notify.py`, `test_model_and_predict.py`, `test_dashboard_theme.py`; all verification gates green (`ruff check`: 0 errors, `pytest -v`: `88 passed` across all 10 suites, artifact size unchanged at `11,855,122 B / 11.31 MiB`, `sanity_check.py` PASSED, `notify.py --dry-run --daily-summary` Exit `0`)

### `v3.0.2` Hotfix — FIRMS Migration, Observability & Workflow Speedup (Zero Model Retrain)
- [x] Migrated `app/fetch_daily.py` (`VIIRS_NOAA20_NRT` default + `VIIRS_NOAA21_NRT` auto-failover + `FIRMS_SOURCE` override + fast `MAP_KEY` abort) and `src/data_collection/fetch_nasa_firms.py` (`VIIRS_NOAA20_SP`) following NASA/NOAA Suomi NPP retirement on `2026-11-02`
- [x] Added atomic `data/processed/firms_status.json`, GitHub Actions `::warning::` annotations, `app/sanity_check.py` status check (+ `--strict-firms`), and `app/notify.py` operational warning line (shown only on `status=="error"`)
- [x] Cut daily workflow overhead with lean `requirements-pipeline.txt` (11 pinned headless deps, excluding `streamlit`/`plotly`), bounded retry/timeout budgets (`timeout=30s`, `Retry-After <= 30s`), and section timing logs
- [x] Expanded offline tests (`test_fetch_daily.py`, `test_sanity_check_probabilistic.py`, `test_notify.py`) and synced post-PR #6 docs (`app/aqi.py`, `tests/test_aqi.py`) — `122 passed in 60.42s` across all 11 suites

### `v3.0.3` Optional Polish (5 Modular Local Commits — Zero Model Retrain)
- [x] **Phase 1 (`a69ed79`):** Removed unused CQR OOP wrappers from `conformal.py`, replaced OOP test with `test_fit_cqr_bucket_calibration_and_interval_metrics`, archived Phase 1 assets into `archive/phase1/` with `README.md`
- [x] **Phase 2 (`8b445f3`):** Compressed `openmeteo_firms_merged.csv` (`17.64 MiB` → `2.82 MiB` `.csv.gz`, exact parity), added `resolve_merged_dataset_path()` across 4 modeling callers, added mocked `tests/test_offline_scripts.py`
- [x] **Phase 3 (`ee0dfec`):** Split `app/main.py` & `app/components.py` into `app/ui/` (6 modules) with thin backward-compatible facades and updated AST `theme=None` scan across `app/main.py` + `app/ui/*.py`
- [x] **Phase 4 (`7d740e6`):** Added `.env.example`, `.pre-commit-config.yaml`, gradual blocking `mypy==2.5.0` (`0` issues in 26 files), and advisory `pip-audit==2.10.1` (`No known vulnerabilities found`) in `.github/workflows/ci.yml`
- [x] **Phase 5:** Synced `README.md` & `PROGRESS.md` (`D31`–`D34`) and verified all 8 release gates (`ruff`, `mypy`, `pip-audit`, `pytest -v`, artifact size, `sanity_check.py`, `notify.py --dry-run`, zero prod mutation)

### `v3.0.5` Thai Ground-Truth Cross-Check & Validation Layer (Zero Model Retrain)
- [x] **Phase 1 (`4b798d2`):** Built `app/thai_obs.py` (strict TLS + RFC 5280 AIA intermediate resolver, Point-in-Polygon Air4Thai mapping, 24h freshness fallback, GISTDA `pv_idn` + ICT timestamp parsing, independent soft-fail `thai_obs_status.json`, non-clobbering upsert), hooked into `app/fetch_daily.py` (also fixed stale `06:23` header docstring to `17:17 ICT`), added `tests/test_thai_obs.py`, verified live `--dry-run` (`22` stations / `21` fresh / `8/8` GISTDA)
- [x] **Phase 2 (`5526ebc`):** Added apples-to-apples 24h/1h `evaluate_thai_validation()` with non-destructive upsert (`predictions/thai_validation_metrics.csv`) in `app/evaluate_daily.py` (zero touch to `model_metrics.csv` / `aci_state.json`) and soft/strict `--strict-thai-obs` gate in `app/sanity_check.py` + expanded tests
- [x] **Phase 3 (`e8d6193`):** Integrated env-overridable cached Thai loaders + `summarize_thai_validation()` in `app/ui/data_loader.py`, WCAG AA Light/Dark Air4Thai card (with HTML escaping & all-stale fallback) + station expander in Simple Mode, Block 4 Thai Ground-Truth Cross-Check in Expert Tab 5 (`theme=None` Plotly chart), and verified via unit + `AppTest` in `tests/test_dashboard_theme.py`
- [x] **Phase 4:** Synced `README.md` (explicit CAMS ~45 km proxy provenance + Air4Thai & GISTDA data sources) & `PROGRESS.md` (`D40`–`D44`) and verified all release gates

### `v3.0.6` Pipeline Ops Reliability & Alerting Hardening (Zero Model Retrain)
- [x] **Phase 1:** Upgraded `app/fetch_daily.py` to Open-Meteo Batch-First (2 calls for 8 provinces, N=1 dict & N>1 list normalizer) with decoupled per-endpoint fallback (`timeout=60s`, `retries=4`, `backoff=3.0s`, `0.5s` pacing) and `10s` cooldown retry pass 2; downgraded expected missing `type` column log on FIRMS `_NRT` feeds from `WARNING:` to `Info:`; expanded `tests/test_fetch_daily.py` (+4 tests)
- [x] **Phase 2:** Added `--failure-alert` mode (`format_failure_alert_message`, `run_failure_alert`, Telegram-only default bypassing CSV & daily dedup) in `app/notify.py` and expanded `tests/test_notify.py` (+2 tests)
- [x] **Phase 3:** Upgraded `actions/checkout@v7`, `actions/setup-python@v7`, and `actions/cache/{restore,save}@v6` (Node 24) in `daily_fetch.yml` & `ci.yml`, added step IDs + `if: failure()` Telegram admin alert step to `daily_fetch.yml`, and updated `tests/test_sanity_check_probabilistic.py` causal order & Node 24 assertions
- [x] **Phase 4:** Synced `README.md` & `PROGRESS.md` (`D45`–`D48`), verified all release gates (154 tests across 14 suites, `ruff`, `mypy`, artifact size `11.31 MiB`, `sanity_check.py`, `notify.py` dry-runs, live Open-Meteo batch smoke test, zero prod mutation)

---

## 3. Verification Gates Tracker

| Gate | Target | Current Baseline | Status |
|---|---|---|---|
| `artifacts/` Total Size | `<= 15.00 MiB` (`15,728,640 B`) | `11.31 MiB` (`11,855,122 B`, 13 files v3 `.ubj` bundle, LF enforced via `.gitattributes`) | All Gates Passed |
| Point Forecast Parity (`Predicted_PM25`) | `max_abs_diff < 1e-5` vs Phase 2 `.json` | Verified `< 1e-5` across all 5 `.json` → `.ubj` conversions | All Gates Passed |
| TreeSHAP Additivity | `|base + sum(shap) - pred| <= 0.5` | Verified in `test_compute_shap_values_pre_nan_peak_and_additivity` & live `sanity_check.py` (`max_shap_diff=9.15e-06`) | All Gates Passed |
| Quantile Monotonicity & Non-Negativity | `0 <= ci90_lo <= ci50_lo <= p50 <= ci50_hi <= ci90_hi` | Enforced in `app/predict.py`, `app/sanity_check.py`, and Phase 1–6 pytest suites | All Gates Passed |
| Zero Future Leakage (ACI + Split) | `target_datetime <= t_0`; `Cal 2024` 100% OOS | Verified in offline benchmark (`Test 2025`) + causal E2E `evaluate_daily -> predict -> sanity_check` + `daily_fetch.yml` order test | All Gates Passed |
| Phase 3 Offline Ablation (`M4` vs `M0–M3`) | Beat `M0–M3` overall & burning (`p_holm < 0.05`) | `M4 Winkler_90=35.43` (`p_holm <= 0.0279` vs all overall; `<= 1.27e-5` burning); `79,063 B` JSON | All Gates Passed |
| Full `pytest -v` Suite | 100% Pass | `v3.0.6` Final: `154 passed` across **all 14 test suites** (`aqi`, `benchmark_probabilistic`, `conformal_aci`, `dashboard_theme`, `evaluate_daily`, `fetch_daily`, `geo_and_sanity`, `model_and_predict`, `notify`, `offline_scripts`, `sanity_check_probabilistic`, `thai_obs`, `train_quantile`, `validate_cams_air4thai`) + `ruff check app src tests` (`0` errors) + `mypy app src` (`0` issues, 28 files) | All Gates Passed |
| Pipeline Sanity & Notify Dry-Run | Exit `0` | `python app/sanity_check.py --check-freshness --require-probabilistic` PASSED on `2026-12-25` live data (`aci_state: 40 states, total_updates=472`, `firms_status: ok`, `thai_obs_status: ok`); `notify.py --dry-run --daily-summary` & `--failure-alert --dry-run` Exit `0` | All Gates Passed |

---

## 4. Known Blockers & Environment Notes

1. **Resolved in Phase 6 — Local Test Dependencies:** Pinned `geopandas==1.2.1` and `shapely==2.2.0` are now installed in the local Python `3.11.9` environment; `python -m pytest -v` passes across all 9 test files (`65 passed`) matching GitHub Actions CI.
2. **`scipy` Pin:** `scipy==1.17.1` is explicitly pinned in `requirements.txt` (Phase 1).
3. **Resolved in Phase 4 — Actuals Dependency on Workflow Reorder:** `app/evaluate_daily.py` uses Union + Raw Override (`openmeteo_all_provinces.csv` `< cutoff_now` + `dashboard_data.csv`), verified in `daily_fetch.yml` before `predict.py`.
4. **Resolved in Phase 5 — Pre-existing Date-Sensitive `test_notify.py` Case:** Fixed `run_notify(now_th=...)` and updated `tests/test_notify.py::test_daily_summary_mode_and_threshold_override` to pass deterministic `now_th=now_th`.
