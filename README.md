# 🌫️ PM2.5 Early Warning System — ภาคเหนือไทย (`v3.0.6`)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://5t4stradfd2gjqkwszcvyr.streamlit.app/)

> 🌐 **Live Dashboard**: [https://5t4stradfd2gjqkwszcvyr.streamlit.app/](https://5t4stradfd2gjqkwszcvyr.streamlit.app/) (รองรับทั้ง **โหมดเข้าใจง่าย (Simple Mode) / โหมดผู้เชี่ยวชาญ (Expert Mode)** และ **Light / Dark Mode** — สลับได้จาก Sidebar)

ระบบเตือนภัยล่วงหน้าค่าฝุ่น PM2.5 เชิงความน่าจะเป็น (**Distribution-Free Probabilistic Forecasting & Risk-Based Alerting**) สำหรับ **8 จังหวัดภาคเหนือ** พยากรณ์ล่วงหน้ารายชั่วโมง **7 วัน (168 ชั่วโมง)** ด้วยสถาปัตยกรรม **Dual Point + Multi-Quantile Direct Residual XGBoost (`v3.0.0`)** ร่วมกับ **Multi-Horizon Asymmetric Conformalized Quantile Regression (CQR)**, **Delayed-Feedback Adaptive Conformal Inference (ACI)** และ **Hotspot-Weighted Local Volatility Scaling** ผสานข้อมูลจุดความร้อนจาก **NASA FIRMS VIIRS** และสภาพอากาศจาก **Open-Meteo API**

---

## ✨ ฟีเจอร์หลัก (`v3.0.0`)

- **พยากรณ์ 7 วันแบบ Fan Chart (50% / 90% CQR-ACI)** — คงค่าพยากรณ์จุด `Predicted_PM25` จากโมเดล Point (`reg:absoluteerror`) เดิม 100% พร้อมเสริม **5 Multi-Quantile XGBoost** ($\tau \in \{0.05, 0.25, 0.50, 0.75, 0.95\}$) ที่ปรับเทียบความไม่แน่นอนด้วย Asymmetric CQR และรับประกันความสัมพันธ์แบบ Monotonic ไม่ตัดกัน:
  $$0 \le \text{ci90\_lower} \le \text{ci50\_lower} \le \text{pm25\_p50} \le \text{ci50\_upper} \le \text{ci90\_upper}$$
- **Delayed-Feedback ACI & Hotspot Volatility (40 Independent States)** — ติดตามและปรับ $\alpha_{\text{lo}}, \alpha_{\text{hi}}$ แยก 40 สถานะ (`8 จังหวัด × 5 Horizon Buckets`) ใน `predictions/aci_state.json` โดยอัปเดต **เฉพาะค่าจริงที่ครบกำหนดแล้ว (`target_datetime <= t₀`)** ป้องกัน Future Leakage 100% พร้อมปรับสเกลความผันผวนตามความคลาดเคลื่อน EWMA และจุดความร้อนสะสม 72 ชม. (`NASA FIRMS`)
- **ระบบแจ้งเตือนความเสี่ยงสองระดับ (`Watch` vs `Confirmed`)** — แจ้งเตือนล่วงหน้า 24 ชม. ผ่าน **Telegram Bot API** และ **LINE Messaging API** ที่เกณฑ์ `37.5` (Orange) และ `75.0` (Red) µg/m³ โดยใช้ `pm25_p50` (`Confirmed`) กับ `ci90_upper` (`Watch`) และแนบค่า $P(\text{PM2.5} > T)$ แบบ display-only เป็นข้อมูลประกอบ
- **SHAP Explainability (24h Peak & Multi-Horizon Gain)** — อธิบายปัจจัยหลัก ณ ชั่วโมงที่พยากรณ์สูงสุดใน 24 ชม. ข้างหน้าด้วย TreeSHAP (`diurnal_baseline + expected_value + sum(shap)`) จาก Point Model โดยตรง รักษาค่า `TreeSHAP` additivity (`<= 0.5`) ไม่เปลี่ยนแปลง
- **แผนที่จุดเสี่ยง (Hotspot Priority Map)** — คำนวณคะแนนความสำคัญจากค่า FRP, ระยะทาง และทิศทางลม พร้อมไฟล์ขอบเขตจังหวัด `data/geo/northern_8_provinces.geojson` ขนาดเบา (`~180 KB`)
- **Live Calibration & Dual Backtest Dashboard** — ติดตามทั้ง MAE/RMSE, `PICP 90%`, `PICP 50%`, `MPIW 90%`, `Winkler Score 90%`, ผล `M0`–`M4` Probabilistic Backtest และสถานะ 40-State ACI แบบ Live ในแท็บ **📈 Model Performance**
- **Light & Dark Mode Dashboard & Causal CI Pipeline** — รัน Pipeline อัตโนมัติทุกวัน **17:17 ICT** ตามลำดับ Causal (`evaluate_daily.py` ก่อน `predict.py`) พร้อม Gate ตรวจสอบ (`sanity_check.py` + `pytest`)

---

## 🗺️ จังหวัดที่รองรับ

เชียงใหม่ (Chiang Mai) · เชียงราย (Chiang Rai) · ลำปาง (Lampang) · ลำพูน (Lamphun) · แม่ฮ่องสอน (Mae Hong Son) · น่าน (Nan) · พะเยา (Phayao) · แพร่ (Phrae)

---

## ☁️ Live Dashboard & การ Deploy บน Streamlit Cloud

เปิดใช้งานได้ที่ **[https://5t4stradfd2gjqkwszcvyr.streamlit.app/](https://5t4stradfd2gjqkwszcvyr.streamlit.app/)** — Streamlit Dashboard (`app/main.py`) อ่านข้อมูลที่ Pipeline อัปเดตและ commit ไว้ใน `data/processed/`, `predictions/` และ `artifacts/` โดยตรง **จึงไม่จำเป็นต้องพึ่งไฟล์ข้อมูลดิบใน `data/raw/`** หากต้องการ Deploy ใหม่บน [Streamlit Community Cloud](https://share.streamlit.io/):

1. ตรวจสอบว่าไฟล์ที่ใช้งานในหน้าเว็บถูก push ขึ้น branch `main` แล้ว (`artifacts/model_manifest.json`, `artifacts/conformal_calibration.json`, `artifacts/feature_list.json`, `artifacts/models/*.ubj`, `data/processed/dashboard_data.csv`, `data/processed/shap_latest.csv`, `data/processed/backtest_metrics.json`, `data/processed/probabilistic_backtest_metrics.json`, `predictions/predictions_history.csv`, `predictions/aci_state.json`)
2. ไปที่ [share.streamlit.io](https://share.streamlit.io/) → คลิก **Create app** (หรือ **Deploy an app**)
3. เลือก Repository `puttibenz/pm2.5` และตั้งค่า:
   - **Branch**: `main`
   - **Main file path**: `app/main.py`
4. เปิดเมนู **Advanced settings** แล้วเลือก **Python version**: `3.11` (รองรับ Python `3.11+` ตาม `requirements.txt`)
5. *(ไม่บังคับ)* ส่วน **Secrets** ไม่จำเป็นต้องใส่สำหรับการแสดงผล Dashboard
6. กด **Deploy!** เมื่อได้ URL แล้ว ให้นำไปใส่ใน GitHub Secret `DASHBOARD_URL` เพื่อให้ข้อความแจ้งเตือน Telegram/LINE แนบลิงก์มายัง Dashboard โดยตรง

Dashboard รองรับ 2 โหมดการแสดงผล (สลับได้จาก Sidebar):
- **🟢 โหมดเข้าใจง่าย (Simple Mode — ค่าเริ่มต้นสำหรับประชาชนทั่วไป):** `🌤️ วันนี้ & 7 วันข้างหน้า` · `📊 เทียบ 8 จังหวัด` · `🔥 จุดเผาไหม้ & ลม`
- **🔬 โหมดผู้เชี่ยวชาญ (Expert Mode — 6 แท็บเชิงลึก):** `📊 ภาพรวม 8 จังหวัด` · `🔮 พยากรณ์ 7 วัน` · `🚨 ระบบแจ้งเตือน` · `🗺️ แผนที่จุดเสี่ยง` · `🧠 อธิบายโมเดล (SHAP)` · `📈 Model Performance`

---

## 📁 โครงสร้างโปรเจกต์

```text
pm2.5/
├── .github/
│   └── workflows/
│       ├── daily_fetch.yml                  # GitHub Actions — Pipeline รายวัน 17:17 ICT (evaluate_daily -> predict -> commit -> notify)
│   │   └── ci.yml                           # GitHub Actions CI — ruff + mypy + pip-audit (advisory) + size gate + pytest -v + sanity_check + notify dry-run
│   │
├── app/
│   ├── main.py                              # Streamlit Cloud Entrypoint (~287 บรรทัด, re-export facades & dispatch)
│   ├── components.py                        # Thin backward-compatible re-export facade ไปยัง app/ui/ (คง singleton st)
│   ├── ui/                                  # Modular Streamlit UI package (6 โมดูล)
│   │   ├── theme.py                         # Light/Dark palettes, CSS injection, Thai PCD/AQI helpers & Thailand polygon
│   │   ├── data_loader.py                   # Mtime-keyed cached loaders, ACI/backtest builders & SHAP context resolver
│   │   ├── charts.py                        # Plotly Fan Charts, Hotspot Priority Map, SHAP Waterfall & Gain charts
│   │   ├── cards.py                         # Risk/health action cards, HTML summaries & province overview
│   │   ├── tabs_simple.py                   # Simple Mode (3 แท็บสำหรับประชาชนทั่วไป)
│   │   └── tabs_expert.py                   # Expert Mode (6 แท็บเชิงลึกสำหรับนักวิจัย)
│   ├── aqi.py                               # ตัวแปลงเกณฑ์ PM2.5 กรมควบคุมมลพิษ (Thai PCD 2023 5-tier & Thai AQI sub-index)
│   ├── config.py                            # ค่าคงที่กลาง (จังหวัด, horizons, timezone, thresholds)
│   ├── thai_obs.py                          # ดึงข้อมูลอ้างอิงฝั่งไทย (Air4Thai Strict TLS+AIA & GISTDA pv_idn) แบบ soft-fail
│   ├── fetch_daily.py                       # ดึง Open-Meteo + NASA FIRMS (VIIRS NOAA-20/21) + Thai Cross-Check (Air4Thai/GISTDA)
│   ├── evaluate_daily.py                    # ประเมินผลรายวัน (CAMS + Causal ACI 40 states) และเทียบตรงหน่วยกับ Air4Thai/GISTDA
│   ├── predict.py                           # ทำนาย Point + CQR-ACI Probabilistic Bands, SHAP 24h Peak, history upsert
│   ├── sanity_check.py                      # 3-Point Gate + Freshness + FIRMS (`--strict-firms`) & Thai Obs (`--strict-thai-obs`)
│   └── notify.py                            # แจ้งเตือน Watch/Confirmed 24h + Thai PCD AQI + FIRMS error note (Telegram/LINE)
│
├── src/
│   ├── data_collection/
│   │   ├── fetch_open_meteo.py              # ดึงข้อมูล PM2.5 ย้อนหลัง
│   │   ├── fetch_nasa_firms.py              # ดึงข้อมูล Hotspot ย้อนหลังจาก NASA FIRMS
│   │   └── merge_raw_data.py                # รวมข้อมูลจากหลายแหล่ง
│   ├── preprocessing/
│   │   └── build_features.py                # Shared 59 DIRECT_FEATURES, Diurnal baseline, load_model_bundle() (Point + Quantile)
│   └── modeling/
│       ├── conformal.py                     # แกนคณิตศาสตร์ CQR, Rearrangement, Hotspot Volatility & DelayedFeedbackACI
│       ├── train_xgboost.py                 # เทรน/benchmark Point models (--mode benchmark --promote)
│       ├── train_quantile.py                # เทรน Multi-Quantile .ubj, OOF Cal 2024 & size-gate promotion (<= 15 MiB)
│       ├── evaluate.py                      # ประเมินผล Point h=1 & Rolling-Origin 2025 Backtest (2,864 trajectories)
│       └── benchmark_probabilistic.py       # Offline Ablation Benchmark (M0–M4) บน Test 2025 + Wilcoxon & Alert Cost
│
├── artifacts/                               # v3.0.0 Bundle (13 ไฟล์, 11,855,122 bytes / 11.31 MiB <= 15 MiB Gate)
│   ├── model_manifest.json                  # Manifest schema_version=3 (คง model_type="direct_residual")
│   ├── feature_list.json                    # รายชื่อ 59 DIRECT_FEATURES ตามลำดับที่ใช้เทรน
│   ├── conformal_calibration.json           # ตาราง Nonconformity Score Grid (1,001 knots/side) + พารามิเตอร์ Volatility/ACI
│   └── models/
│       ├── xgb_{h1_6..h73_168}.ubj          # 5 Point Forecast Models (reg:absoluteerror, แปลง lossless จาก .json)
│       └── xgb_q_{h1_6..h73_168}.ubj        # 5 Multi-Quantile Models (reg:quantileerror, tau={0.05,0.25,0.50,0.75,0.95})
│
├── data/
│   ├── geo/
│   │   └── northern_8_provinces.geojson     # ขอบเขต 8 จังหวัดภาคเหนือ (~180 KB)
│   ├── raw/                                 # ข้อมูลดิบจาก API (gitignored)
│   └── processed/
│       ├── backtest_metrics.json            # ผล Point Backtest ปี 2025 (Phase 2)
│       ├── probabilistic_backtest_metrics.json # ผล Ablation M0–M4, Regimes, Wilcoxon & Cost-Sensitive Alerting (Phase 3)
│       ├── dashboard_data.csv               # ข้อมูลจริงย้อนหลัง + พยากรณ์ 7 วันล่าสุดสำหรับ Dashboard
│       ├── firms_status.json                # สถานะการดึงจุดความร้อน NASA FIRMS รอบล่าสุด (ok/fallback_ok/error)
│       ├── thai_observations.csv            # ข้อมูลอ้างอิงฝั่งไทยรายวัน 8 จังหวัด (Air4Thai Primary/Median/Max + GISTDA 1h/24h)
│       ├── air4thai_stations_latest.csv     # สถานะ 22 สถานี Air4Thai ล่าสุดใน 8 จังหวัดภาคเหนือ (สด/ค้าง >24 ชม.)
│       ├── thai_obs_status.json             # สถานะการดึง Air4Thai & GISTDA รอบล่าสุด (ok/partial/error)
│       ├── shap_latest.csv                  # SHAP values 24h peak ล่าสุด (8 จังหวัด × 59 features)
│       └── openmeteo_firms_merged.csv.gz    # ชุดข้อมูลรวมรายชั่วโมง 2023–2025 บีบอัด lossless (210,432 แถว, 2.82 MiB)
│
├── predictions/
│   ├── predictions_7d.csv                   # ผลพยากรณ์ 7 วัน (Point + p50/ci50/ci90 + prob_gt_37_5/75_0)
│   ├── predictions_history.csv              # ประวัติพยากรณ์แบบ long-format + quantile bands, alpha & sigma ที่ใช้
│   ├── model_metrics.csv                    # ผลประเมินรายวันเทียบ Open-Meteo CAMS (MAE/RMSE/Bias + PICP 90/50, MPIW 90, Winkler 90)
│   ├── thai_validation_metrics.csv          # ผลเทียบความคลาดเคลื่อนตรงหน่วยกับสถานี Air4Thai (24h) และดาวเทียม GISTDA (24h/1h)
│   └── aci_state.json                       # สถานะ Delayed-Feedback ACI 40 states (8 จังหวัด × 5 horizon buckets)
│
├── tests/
│   ├── test_aqi.py                          # ทดสอบเกณฑ์ Thai PCD 2023 และ Thai AQI sub-index (PR #6)
│   ├── test_thai_obs.py                     # ทดสอบ Strict AIA TLS, Point-in-Polygon Air4Thai, stale fallback, GISTDA & soft-fail
│   ├── test_fetch_daily.py                  # ทดสอบ retry/redaction, 8d forecast, FIRMS NOAA-20/21 failover & upsert
│   ├── test_conformal_aci.py                # ทดสอบ Quantile Rearrangement, CQR Bands, Zero Leakage & 40-State ACI
│   ├── test_train_quantile.py               # ทดสอบ Blocked Temporal CV (7d purge), .json->.ubj parity & size gate
│   ├── test_benchmark_probabilistic.py      # ทดสอบ Leak-Free 2023 Encoder, M0/M1, Wilcoxon Holm & Alerting Cost
│   ├── test_evaluate_daily.py               # ทดสอบ Raw actuals union, PICP/Winkler metrics & causal ACI update
│   ├── test_model_and_predict.py            # ทดสอบ v3 Bundle, Size Gate, TreeSHAP Additivity & E2E Pipeline
│   ├── test_sanity_check_probabilistic.py   # ทดสอบ Sanity Gates (Freshness/Probabilistic/Dashboard/ACI) & Workflow Order
│   ├── test_notify.py                       # ทดสอบ 5 Risk Tiers, Air4Thai labels, Retry/Redaction, Dedup, Telegram & LINE API
│   ├── test_offline_scripts.py              # ทดสอบ resolver .csv.gz, Phase 1 collection scripts (mocked) & evaluate helpers
│   ├── test_dashboard_theme.py              # ทดสอบ Fan Chart Light/Dark, Simple/Expert Modes, Border Map, AST theme=None & AppTest
│   └── test_geo_and_sanity.py               # ทดสอบ GeoJSON 8 จังหวัด, FIRMS Spatial Join & Sanity CLI
│
├── archive/phase1/                          # ไฟล์สำรวจระยะแรกที่เก็บถาวร (notebooks/, picture/, legacy exports)
├── .env.example                             # แม่แบบ Environment Variables สำหรับรันภายในเครื่อง
├── .pre-commit-config.yaml                  # Pre-commit hooks (trailing-whitespace, yaml/json, large files, ruff)
├── docs/
│   └── audit_summary.md                     # สรุป Audit เชิงเทคนิคก่อนอัปเกรด v3.0.0 (Historical Snapshot)
├── LICENSE                                  # MIT License
├── pyproject.toml                           # การตั้งค่า ruff lint, mypy gradual typing และ pytest
├── MATH_SPEC.md                             # ข้อกำหนดทางคณิตศาสตร์ฉบับเต็ม (Asymmetric CQR + Delayed ACI + Volatility)
├── PLAN.md                                  # พิมพ์เขียวการพัฒนาแยก Phase 0–6
├── PROGRESS.md                              # บันทึกการตัดสินใจ (D1–D34) และสถานะ Verification Gates
├── requirements.txt                         # Dependencies สำหรับ Dashboard และแอปทั้งหมด
├── requirements-pipeline.txt                # Dependencies น้ำหนักเบาสำหรับ headless daily cron (ตัด streamlit/plotly)
├── requirements-dev.txt                     # Dependencies สำหรับพัฒนาและ CI (pytest, ruff, mypy, pip-audit)
├── requirements-notebooks.txt               # Dependencies เสริมสำหรับ Jupyter Notebooks / กราฟออฟไลน์
└── README.md
```

---

## ⚙️ วิธีติดตั้ง

### 1. Clone repository

```bash
git clone https://github.com/puttibenz/pm2.5.git
cd pm2.5
```

### 2. สร้าง Virtual Environment (แนะนำ Python `3.11+`)

```bash
python -m venv venv
source venv/bin/activate   # Linux / macOS
venv\Scripts\activate      # Windows
```

### 3. ติดตั้ง Dependencies

```bash
pip install -r requirements.txt

# (ทางเลือก) สำหรับรัน pytest และ ruff lint
pip install -r requirements-dev.txt

# (ทางเลือก) สำหรับรัน Jupyter Notebooks / exploratory plotting
pip install -r requirements-notebooks.txt
```

### 4. ตั้งค่า Environment Variables (`.env`)

สร้างไฟล์ `.env` ในโฟลเดอร์หลักของโปรเจกต์:

```env
# จำเป็นสำหรับการดึงข้อมูลจุดความร้อนจาก NASA FIRMS
MAP_KEY=your_nasa_firms_api_key_here

# (ทางเลือก) สำหรับแจ้งเตือนผ่าน Telegram Bot (ต้องระบุคู่กัน)
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=

# (ทางเลือก) สำหรับแจ้งเตือนผ่าน LINE Messaging API
LINE_CHANNEL_ACCESS_TOKEN=
LINE_TO_ID=

# (ทางเลือก) URL ของ Streamlit Dashboard สำหรับแนบในข้อความแจ้งเตือน
DASHBOARD_URL=
```

> - รับ API Key ของ NASA FIRMS ได้ฟรีที่ [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/api/map_key/)
> - หากไม่ตั้งค่า Telegram หรือ LINE ระบบ `app/notify.py` จะข้ามขั้นตอนการส่งข้อความอย่างปลอดภัยโดยไม่ทำให้ Pipeline ล้มเหลว (exit `0`)

---

## 🚀 วิธีรัน (CLI Commands)

### รันชุดทดสอบทั้งหมด (Tests & Artifact Gate)

```bash
# รันชุดทดสอบทั้งหมดแบบ Offline 100%
python -m pytest -v

# ตรวจสอบขนาด Bundle ภายใต้ artifacts/ (ต้อง <= 15 MiB)
python -c "from pathlib import Path; b=sum(p.stat().st_size for p in Path('artifacts').rglob('*') if p.is_file()); print(f'{b:,} bytes ({b/1048576:.2f} MiB)'); assert b <= 15*1024*1024"
```

### เทรน ประเมินผล และทำ Benchmark (`v2.0.0` Point & `v3.0.0` Probabilistic)

```bash
# เทรนและ Benchmark Point Models (Phase 2)
python src/modeling/train_xgboost.py --mode benchmark --promote

# ประเมินผล Point Rolling-Origin 2025 Backtest → data/processed/backtest_metrics.json
python src/modeling/evaluate.py

# เทรน 5 Multi-Quantile .ubj + Out-of-Fold Cal 2024 + แปลง Point .ubj + ตั้งค่า 40 ACI states
python src/modeling/train_quantile.py --promote --init-aci-state

# รัน Offline Probabilistic Ablation Benchmark (M0–M4) บน Test 2025 → data/processed/probabilistic_backtest_metrics.json
python src/modeling/benchmark_probabilistic.py
```

### รัน Daily Pipeline (ลำดับ Causal เดียวกับ GitHub Actions)

```bash
# 1. ดึงข้อมูลวันนี้ (Open-Meteo weather 8-day + PM2.5 7-day + NASA FIRMS + GeoJSON spatial join)
python app/fetch_daily.py

# 2. ประเมินผลพยากรณ์ที่ครบกำหนด & อัปเดต 40-state ACI (target_datetime <= now_th) ก่อนออกพยากรณ์ใหม่
python app/evaluate_daily.py

# 3. สร้างพยากรณ์ Point + CQR-ACI Bands + TreeSHAP 24h Peak + บันทึก predictions_history.csv
python app/predict.py

# 4. ตรวจสอบความสมบูรณ์: 7d bands, dashboard_data, history, model_metrics, TreeSHAP additivity & aci_state.json
python app/sanity_check.py --check-freshness --require-probabilistic

# 5. ส่งแจ้งเตือน / สรุปความเสี่ยง 24 ชม. ข้างหน้า (เพิ่ม --dry-run, --force หรือ --data-path <csv> ได้)
python app/notify.py --daily-summary
```

### เปิด Dashboard

```bash
streamlit run app/main.py
```

เปิดเบราว์เซอร์ที่ `http://localhost:8501`

---

## 🤖 โมเดลและสถาปัตยกรรม (`v3.0.0` — Dual Point + Multi-Quantile CQR-ACI)

| รายละเอียด | ค่า |
|---|---|
| Release Tag | `v3.0.0` (Probabilistic Forecasting & Risk-Based Alerting) |
| Model Type / Architecture | `direct_residual` — `direct_multi_horizon_residual_xgboost_cqr_aci` |
| Point Models (5 Buckets) | `xgb_{bucket}.ubj` (`reg:absoluteerror`, แปลง lossless จาก `.json`, ค่าความต่าง `< 1e-5`) — คง `Predicted_PM25` & `TreeSHAP` เดิม 100% |
| Multi-Quantile Models (5 Buckets) | `xgb_q_{bucket}.ubj` (`reg:quantileerror`, $\tau \in \{0.05, 0.25, 0.50, 0.75, 0.95\}$, `max_depth=4`) เทรนเฉพาะ `Train 2023` ด้วย 4-Fold Blocked Temporal CV (7-day purge gap) |
| Conformal & Online Adaptation | Asymmetric CQR บน `Cal 2024` (4-Fold OOF Blocked CV หา $(\lambda_b, \gamma_b)$) + Causal Hotspot Volatility $\hat{\sigma}_{p,t_0,b}$ + 40-State Delayed-Feedback ACI (`predictions/aci_state.json`) |
| Format & Size Gate | Universal Binary JSON (`.ubj`) + JSON Calibration (`artifacts/` รวม 13 ไฟล์ = **`11,855,122` bytes / `11.31 MiB`**, ผ่านเกณฑ์ `<= 15.00 MiB`) |
| จำนวน Features | `59` leak-free `DIRECT_FEATURES` (`artifacts/feature_list.json` / `src/preprocessing/build_features.py`) |
| Horizon Buckets & Timezone | `h1_6` (`1–6h`), `h7_24` (`7–24h`), `h25_48` (`25–48h`), `h49_72` (`49–72h`), `h73_168` (`73–168h`) · `Asia/Bangkok` (`ICT`) |

> 📐 รายละเอียดสมการทางคณิตศาสตร์และข้อพิสูจน์ Zero-Leakage อ่านเพิ่มเติมได้ที่ [MATH_SPEC.md](MATH_SPEC.md) และ [docs/audit_summary.md](docs/audit_summary.md)

<details>
<summary><b>กลุ่ม Features ทั้ง 59 ตัว (59 Leak-Free Direct Features)</b></summary>

- **Observed Origin State & Baselines (`18`)** — `diurnal_baseline_pm25`, `origin_pm25`, `origin_pm25_minus_diurnal`, rolling stats ของค่าฝุ่น observed (`6h, 24h, 72h, 168h`), origin deltas (`1h, 6h, 24h`), และความแตกต่างเทียบ `roll24h` / `roll168h` / `province_target_enc` (ใช้เฉพาะข้อมูล observed `<= t₀`)
- **Horizon (`2`)** — `horizon_h`, `horizon_days`
- **Target-Time Meteorology & 24h Weather Rolling (`12`)** — อุตุนิยมวิทยา ณ `t₀ + h` (`temperature_2m`, `relative_humidity_2m`, `precipitation_log`, `surface_pressure`, `wind_speed_10m`, `wind_dir_sin`, `wind_dir_cos`, `temp_x_humidity`) และค่า rolling 24h
- **Meteorology Deltas (`8`)** — การเปลี่ยนแปลงสภาพอากาศเทียบเวลาเริ่มต้น `t₀` (`*_delta_from_origin`) และเทียบเวลาฐาน Diurnal (`*_delta_from_diurnal`)
- **Calendar & Spatial Encoding (`11`)** — `hour`/`month`/`day`/`dayofyear` (`sin`+`cos`), `is_haze_season` (`MODEL_HAZE_MONTHS = [3, 4]`), `province_label`, `province_target_enc`
- **Fire / Hotspot (`8`)** — `hotspot_log`, `frp_sum_log`, `frp_mean_log`, interactions (`hotspot_x_haze`, `frp_x_haze`, `wind_x_hotspot`), และยอดสะสม 72h ณ เวลาเริ่มต้น (`origin_hotspot_roll_sum_72h`, `origin_frp_roll_sum_72h`)

</details>

---

## 📊 ผลประเมิน Probabilistic Benchmark (`v3.0.0` Ablation: `M0`–`M4` บน Online Test 2025)

ประเมินแบบ Strict Chronological Zero-Leakage (`Train: 2023` → `Cal: 2024` → `Online Test: 2025`, `358` daily origins × `8` provinces × `168h` = **`481,152` forecast points**) โดยใช้ `province_mean_map_2023` แยกต่างหากและ Cold-Start ACI ณ `2025-01-01` จากสคริปต์ `python src/modeling/benchmark_probabilistic.py` (บันทึกใน `data/processed/probabilistic_backtest_metrics.json`):

### 1. เปรียบเทียบภาพรวม 5 วิธี (`Overall`, `n = 481,152`) + Paired Wilcoxon Signed-Rank Test

| Model | Method | PICP 90% | PICP 50% | MPIW 90% (µg/m³) | Winkler 90% (↓ ดีกว่า) | Avg Pinball | Wilcoxon `p_holm` (`M4` vs Baseline) |
|---|---|---:|---:|---:|---:|---:|---:|
| `M0` | Parametric Gaussian (Point + Cal std) | 85.09% | 56.08% | 20.88 | 44.96 | 2.109 | `4.09e-43` |
| `M1` | Homoscedastic Split Conformal | 84.93% | 44.66% | 20.82 | 45.00 | 2.109 | `3.00e-43` |
| `M2` | Static Asymmetric CQR | 84.54% | 45.21% | 21.02 | 36.61 | **1.960** | `0.0279` |
| `M3` | Asymmetric CQR + Delayed ACI | **88.93%** | 61.72% | 24.06 | 36.11 | 1.994 | `3.69e-16` |
| **`M4`** | **Proposed: CQR + Delayed ACI + Hotspot Vol** | **88.83%** | **60.90%** | **24.29** | **35.43** | **1.979** | **Proposed (`p_holm < 0.05` vs all)** |

### 2. ประสิทธิภาพแยกตามเกณฑ์ฝุ่นไทย & ฤดูกาล (Thailand Regimes & Seasonal Shift)

| Slice (กลุ่มข้อมูลจริงปี 2025) | Samples | `M0` PICP 90% / Winkler | `M2` PICP 90% / Winkler | **`M4` PICP 90% / Winkler** | `M4` Upper Miss (เทียบ `M0`) |
|---|---:|---:|---:|---:|---:|
| **Normal (`< 37.5 µg/m³`)** | 439,367 | 89.57% / 31.73 | 86.44% / 27.84 | **90.51% / 27.79** | **3.45%** (`4.20%`) |
| **Moderate (`37.5–75.0 µg/m³`)** | 38,642 | 40.45% / 145.48 | 67.54% / 103.24 | **74.21% / 93.36** | **25.15%** (`53.25%`) |
| **Unhealthy (`> 75.0 µg/m³`)** | 3,143 | 6.87% / 659.60 | 27.27% / 443.35 | **32.90% / 391.08** | **67.10%** (`92.14%`) |
| **Burning Season (`Jan–Apr 2025`)** | 157,192 | 66.08% / 85.55 | 78.00% / 64.81 | **82.49% / 61.72** | `p_holm <= 1.27e-05` vs `M0`–`M3` |
| **Non-Burning (`May–Dec 2025`)** | 323,960 | 94.31% / 25.27 | 87.71% / 22.92 | **91.90% / 22.67** | ช่วงอากาศสะอาดแคบลง (`18.20` vs `20.11`) |

### 3. Cost-Sensitive 24h Peak Alerting (`2,864` Origin-Province Events)

| Threshold (`T`) | Positives | Trigger | Recall | Precision | F1 | Expected Cost (`κ=5`) | Expected Cost (`κ=10`) |
|---|---:|---|---:|---:|---:|---:|---:|
| `>= 37.5 µg/m³` | 609 / 2,864 | Point (`Predicted_PM25`) | 65.7% | **92.2%** | 0.767 | 0.377 | 0.742 |
| `>= 37.5 µg/m³` | 609 / 2,864 | Median (`p50`) | 66.2% | **92.4%** | 0.771 | 0.371 | 0.731 |
| **`>= 37.5 µg/m³`** | 609 / 2,864 | **`M4_ci90_upper` (Watch/Confirmed)** | **95.6%** | 58.4% | 0.725 | **0.192** | **0.239** |
| `>= 75.0 µg/m³` | 74 / 2,864 | Point (`Predicted_PM25`) | 39.2% | **69.0%** | 0.500 | 0.083 | 0.162 |
| `>= 75.0 µg/m³` | 74 / 2,864 | Median (`p50`) | 37.8% | 66.7% | 0.483 | 0.085 | 0.166 |
| **`>= 75.0 µg/m³`** | 74 / 2,864 | **`M4_ci90_upper` (Watch/Confirmed)** | **83.8%** | 37.3% | 0.517 | **0.057** | **0.078** |

> **ข้อค้นพบสำคัญ:** การใช้ Conformal `ci90_upper` (`M4`) เพิ่มโอกาสตรวจจับเหตุการณ์ฝุ่นพุ่งเกินเกณฑ์ 24 ชม. จาก **`65.7% → 95.6%`** (ที่ `37.5 µg/m³`) และ **`39.2% → 83.8%`** (ที่ `75.0 µg/m³`) พร้อมลด Expected Public-Health Cost ที่ `κ=10` ลง **`67.8%`** และ **`51.9%`** ตามลำดับ

---

## 📈 ผลประเมิน Point Model (Phase 2 Benchmark & 2025 Backtest)

ผลประเมินด้านล่างสร้างจาก `python src/modeling/evaluate.py` (บันทึกใน `data/processed/backtest_metrics.json`) สำหรับ **Point Forecast Backbone (`direct_residual`)** ซึ่งยังคงผลลัพธ์เดิม 100% หลังแปลงโมเดลจาก `.json` → `.ubj`:

### 1. Phase 2 Architecture Benchmark — Rolling-Origin 2025 Backtest (`2,864` Trajectories)

| โมเดล (Model) | Day 1 (`1–24h`) MAE / RMSE / R² | Day 3 (`49–72h`) MAE / RMSE / R² | Day 7 (`145–168h`) MAE / RMSE / R² | Mean MAE | Size | Promotion Gate |
|---|---:|---:|---:|---:|---:|:---:|
| `Persistence Baseline` | 6.622 / 9.561 / 0.5434 | 9.044 / 12.686 / 0.1953 | 10.050 / 14.128 / 0.0006 | 8.572 | - | - |
| `Diurnal Persistence` | 5.896 / 8.708 / 0.6212 | 7.501 / 10.984 / 0.3968 | 8.507 / 12.560 / 0.2102 | 7.301 | - | - |
| Candidate A (`recursive`) | 4.573 / 7.031 / 0.7531 | 6.941 / 10.577 / 0.4406 | 7.867 / 11.977 / 0.2818 | 6.460 | 3.71 MiB | PASS |
| Candidate B (`residual_recursive`) | 4.754 / 7.478 / 0.7207 | 6.683 / 10.183 / 0.4815 | 7.249 / 11.271 / 0.3640 | 6.229 | 5.75 MiB | PASS |
| **Candidate C (`direct_residual`, Winner)** | **4.300 / 6.586 / 0.7833** | **6.214 / 9.410 / 0.5572** | **6.680 / 10.359 / 0.4628** | **5.731** | **11.31 MiB (v3 total)** | **PASS** |

<details>
<summary><b>รายละเอียด Point Model ราย Window, Horizon Bucket และ 1-Step Evaluation (Test 2025)</b></summary>

| Horizon | ช่วงประเมิน (Slice) | Samples | โมเดล (Model) | MAE (µg/m³) | RMSE (µg/m³) | R² |
|---|---|---:|---|---:|---:|---:|
| **Day 1** | Daily window (`1–24h`) | 68,736 | **`XGBoost (Direct Multi-Horizon)`** | **4.300** | **6.586** | **0.7833** |
| **Day 1** | Exact horizon (`24h`) | 2,864 | **`XGBoost (Direct Multi-Horizon)`** | **5.710** | **8.434** | **0.6561** |
| **Day 3** | Daily window (`49–72h`) | 68,736 | **`XGBoost (Direct Multi-Horizon)`** | **6.214** | **9.410** | **0.5572** |
| **Day 3** | Exact horizon (`72h`) | 2,864 | **`XGBoost (Direct Multi-Horizon)`** | **6.739** | **10.122** | **0.5044** |
| **Day 7** | Daily window (`145–168h`) | 68,736 | **`XGBoost (Direct Multi-Horizon)`** | **6.680** | **10.359** | **0.4628** |
| **Day 7** | Exact horizon (`168h`) | 2,864 | **`XGBoost (Direct Multi-Horizon)`** | **7.306** | **11.189** | **0.3931** |

- **Horizon `h=1` (`xgb_h1_6.ubj`) — All 8 Provinces Test 2025 (`70,080` rows):** MAE **`1.608`**, RMSE **`2.937`**, R² **`0.9564`**, MAPE **`14.71%`** (`Chiang Mai Only`: MAE `2.265`, RMSE `3.661`, R² `0.9424`).
- **Live Operational Benchmark:** `app/evaluate_daily.py` เปรียบเทียบค่าจริงรายวันกับ `XGBoost`, `Persistence` และ `Open-Meteo AQ Forecast` (`openmeteo_aq_pred` ที่บันทึก ณ เวลาออกพยากรณ์) พร้อมคำนวณ `picp_90`, `picp_50`, `mpiw_90` และ `winkler_90` ลงใน `predictions/model_metrics.csv`

</details>

---

## 🆕 Changelog (`v3.0.5` → `v3.0.6` Pipeline Ops Reliability & Alerting Hardening)

- **Open-Meteo Batch-First + Per-Province Fallback (`app/fetch_daily.py`):** ลดจำนวน HTTP calls ต่อรอบจาก 16 ครั้ง (แยกทีละจังหวัดที่เคย timeout บน `Nan` วันที่ `22–23 ธ.ค. 2026`) เหลือ **2 batch calls** (`forecast` 8d + `air-quality` 7d สำหรับทั้ง 8 จังหวัด) พร้อม fallback อิสระแยก endpoint (`timeout=60s`, `retries=4`, `backoff=3s`, `0.5s` pacing) และรอบเก็บตก cooldown `10s`
- **Admin Telegram Failure Alert (`app/notify.py`, `.github/workflows/daily_fetch.yml`):** เพิ่มโหมด `--failure-alert` (ส่งเฉพาะ Telegram แอดมินเป็นค่าเริ่มต้น ไม่โหลด CSV และไม่โดน SHA-256 dedup บล็อก) ผูกกับ `if: failure()` พร้อมระบุชื่อ step ที่พังและลิงก์ตรงไปยัง GitHub Actions run log
- **GitHub Actions Node 24 & FIRMS NRT Log Hygiene:** อัปเกรด `actions/checkout@v7`, `actions/setup-python@v7` และ `actions/cache/{restore,save}@v6` ในทั้ง `daily_fetch.yml` และ `ci.yml` (เลิกพึ่ง Node 20 ที่ถูก deprecated) และปรับ log คอลัมน์ `type` ที่หายปกติในฟีด `_NRT` ของ NASA FIRMS จาก `WARNING:` เป็น `Info:`

<details>
<summary><b>ประวัติ v3.0.4 → v3.0.5 Thai Ground-Truth Cross-Check</b></summary>

- **Thai Official Ground-Truth Ingestion (`app/thai_obs.py`):** เพิ่มการดึงข้อมูลอ้างอิงจาก **Air4Thai (กรมควบคุมมลพิษ — 22 สถานีภาคพื้นดินใน 8 จังหวัด)** และ **GISTDA PM2.5 (ดาวเทียมรายจังหวัด)** แบบ soft-fail แยกอิสระ (ไม่ทำให้ pipeline หลักล่ม) พร้อมตัวแก้ใบรับรอง **Strict TLS + RFC 5280 AIA** (ยึด Root CA จาก `certifi`, ไม่ปิด `verify`), จับคู่สถานีด้วย Point-in-Polygon (`northern_8_provinces.geojson`), กรองสถานีค้างเกิน `24 ชม.` และ fallback อัตโนมัติ, และแปลงรหัสจังหวัด `pv_idn` + เวลา ICT ของ GISTDA อย่างถูกต้อง
- **Apples-to-Apples Validation & Sanity Gate (`app/evaluate_daily.py`, `app/sanity_check.py`):** เพิ่ม `evaluate_thai_validation()` เทียบค่าเฉลี่ย 24 ชม. ของพยากรณ์รอบก่อนหน้า (`predictions_7d.csv`) และ CAMS กับ Air4Thai (Primary/Median) และ GISTDA 24h (รวมทั้งเทียบ 1h กับ GISTDA 1h) บันทึกแยกใน `predictions/thai_validation_metrics.csv` โดยไม่แตะ `model_metrics.csv` และ `aci_state.json` พร้อมเพิ่มประตูตรวจ `thai_obs_status.json` (`--strict-thai-obs`) ใน `sanity_check.py`
- **Dashboard Cross-Check & Data Provenance (`app/ui/`):** เพิ่มการ์ดเทียบสถานีจริง Air4Thai + รายสถานีแบบกดกางดูใน **Simple Mode**, เพิ่มส่วน **Thai Ground-Truth Cross-Check (Air4Thai & GISTDA)** พร้อมตารางเทียบ 8 จังหวัด, KPI/กราฟ MAE & Bias สะสม และรายชื่อ 22 สถานีใน **Expert Mode Tab 5**, พร้อมระบุชัดเจนว่าฐานข้อมูลหลักที่เทรนและพยากรณ์มาจากแบบจำลอง Open-Meteo (CAMS ~45 กม.)

</details>

<details>
<summary><b>ประวัติ v3.0.2 → v3.0.3 Optional Polish</b></summary>

- **Legacy Cleanup & Archiving (`a69ed79`):** ถอด OOP wrappers ที่ไม่ได้ใช้งาน (`HotspotVolatilityScaler`, `AsymmetricCQRCalibrator`) ออกจาก `src/modeling/conformal.py` (คงฟังก์ชันบริสุทธิ์และ metric tests ครบถ้วน) และย้ายไฟล์สำรวจ Phase 1 (`notebooks/`, `picture/`, `pm25_features.json`, `xgb_predictions_test.csv`) ไปยัง `archive/phase1/` พร้อม README
- **Dataset Compression & Offline Tests (`8b445f3`):** บีบอัด `data/processed/openmeteo_firms_merged.csv` (`17.64 MiB`) เป็น `.csv.gz` (`2.82 MiB`, exact DataFrame parity) พร้อม `resolve_merged_dataset_path()` ที่เชื่อมต่อทั้ง 4 สคริปต์โมเดล และเพิ่ม `tests/test_offline_scripts.py`
- **Modular Streamlit UI (`ee0dfec`):** แยก `app/main.py` (`2,768` บรรทัด) และ `app/components.py` (`2,433` บรรทัด) ออกเป็นแพ็กเกจ `app/ui/` (6 โมดูล) พร้อมคง thin backward-compatible facades และอัปเดต AST `theme=None` check ให้สแกนทั้ง `app/main.py` และ `app/ui/*.py`
- **Dev Tooling & CI Security (`7d740e6`):** เพิ่ม `.env.example`, `.pre-commit-config.yaml`, ปักหมุด `mypy==2.5.0` (blocking gate ใน `ci.yml`) และ `pip-audit==2.10.1` (advisory `continue-on-error: true`)

</details>

<details>
<summary><b>ประวัติ v3.0.1 → v3.0.2 Hotfix</b></summary>

- **NASA FIRMS Migration (`VIIRS_NOAA20_NRT` + `VIIRS_NOAA21_NRT` Failover):** ย้ายจาก `VIIRS_SNPP_NRT`/`SP` ที่ NASA/NOAA ยุติถาวรเมื่อ `2 พ.ย. 2026` มาใช้ **`VIIRS_NOAA20_NRT`** (ดาวเทียมเดี่ยว VIIRS 375 ม. เพื่อคงสเกลฟีเจอร์ตรงกับชุดเทรนเดิม) พร้อม auto-fallback ไป `VIIRS_NOAA21_NRT` และรองรับการ override ผ่าน env/var `FIRMS_SOURCE`
- **Day-1 FIRMS Observability (Soft-Fail):** เขียน `data/processed/firms_status.json` แบบ atomic ทุกรอบ, พ่น GitHub Actions `::warning::` เมื่อ failover หรือล่ม, เพิ่มการตรวจ `firms_status.json` (+ `--strict-firms`) ใน `app/sanity_check.py`, และแทรกหมายเหตุเตือนใน `app/notify.py` เฉพาะเมื่อ `status == "error"`
- **Daily Workflow Speedup:** แยก `requirements-pipeline.txt` (ตัด `streamlit` และ `plotly` ออกจาก `daily_fetch.yml`), ปรับ retry/timeout ใน `app/fetch_daily.py` (`timeout=30s`, `Retry-After <= 30s`, log เวลาแต่ละ section) และซิงค์เอกสารหลัง merge PR #6 (`app/aqi.py`, `tests/test_aqi.py`)

</details>

<details>
<summary><b>ประวัติ v3.0.0 → v3.0.1 Hardening</b></summary>

- **Pipeline & Workflow Hardening:** ยกเลิก `fetch_forecast.py` ที่ซ้ำซ้อน, ปรับ `fetch_open_meteo()` เป็น `forecast_days=8` เพื่อครอบคลุมครบ 168h, ใช้ composite-key upsert + atomic writes ใน `app/fetch_daily.py`/`predict.py`/`evaluate_daily.py`, จัดลำดับ commit & push **ก่อน** `notify.py` พร้อม `concurrency` และ `sanity_check.py --check-freshness --require-probabilistic` ใน `.github/workflows/daily_fetch.yml`
- **ACI, Alerting & Artifact Safety:** ปรับกลุ่ม ACI เป็นรอบ 24h (`_eval_cycle`) แก้ปัญหา `h7_24` เดิน 2 ขั้นต่อวัน, เพิ่ม retry/redaction + daily deduplication + เกณฑ์ Air4Thai ใน `app/notify.py`, และปรับ `train_xgboost.py` ให้เซฟ `.ubj` โดยไม่ลบ manifest/quantile v3
- **Dashboard UX, Border Accuracy & Performance:** แก้ Sidebar "อัปเดตล่าสุด", ป้องกัน `NaN` ใน `pm25_level_info`/`frp`, ใช้ Shapely polygon แยกจุดความร้อนไทย–ประเทศเพื่อนบ้านแม่นยำ, อัปเกรด Expert Tab 2 + KPI #2 เป็น CQR-ACI, ล็อก `theme=None` บน Plotly ทุกตัว, เพิ่ม lazy tabs (`if tab.open:`), mtime-keyed cache และข้ามการโหลด quantile `.ubj` ใน Dashboard (`load_quantiles=False`)
- **Repo Hygiene & CI:** แยก `requirements-notebooks.txt`, เพิ่ม `pyproject.toml` (`ruff` + `pytest`), เพิ่ม `LICENSE` (MIT), และอัปเกรด `.github/workflows/ci.yml` ให้รัน `ruff check`, artifact size gate, `pytest -v`, `sanity_check.py` และ `notify.py --dry-run --daily-summary`

</details>

<details>
<summary><b>ประวัติ v2.0.0 → v3.0.0 Changelog</b></summary>

- **Probabilistic Engine & Dual `.ubj` Bundle:** เพิ่ม `src/modeling/conformal.py` และ `src/modeling/train_quantile.py`, แปลง 5 Point models เป็น `.ubj` (lossless `< 1e-5`) ร่วมกับ 5 Multi-Quantile models (`reg:quantileerror`) และ `conformal_calibration.json` ภายใต้ขนาดรวม **`11.31 MiB`** (`<= 15 MiB` gate)
- **Strict Chronological Ablation (`M0`–`M4`):** เพิ่ม `src/modeling/benchmark_probabilistic.py` พิสูจน์ความเหนือกว่าของ `M4` บน Test 2025 (`481,152` points, Wilcoxon `p_holm < 0.05` ทั้งภาพรวมและฤดูเผา)
- **Causal Production Pipeline Reordering:** ย้าย `evaluate_daily.py` มารัน **ก่อน** `predict.py` ใน `.github/workflows/daily_fetch.yml`, รองรับ Union actuals จาก `data/raw/openmeteo_all_provinces.csv` (`Datetime < cutoff_now`), อัปเดต `predictions/aci_state.json` เฉพาะ Error ที่ครบกำหนดแล้ว และเพิ่ม 3-point validation ใน `app/sanity_check.py`
- **Dashboard Fan Charts & Risk Alerting:** เปลี่ยนกราฟพยากรณ์ 7 วันจาก `±15%` เป็น **50%/90% Fan Chart** รอบ `pm25_p50` (Light & Dark mode), เพิ่ม Risk Badges บน Tab 0/Tab 1 และ Calibration/ACI views ใน Tab 5, และอัปเกรด `app/notify.py` เป็น **Two-Tier Conformal Risk Alerting** (`Watch` / `Confirmed` พร้อม display-only $P(\text{PM2.5} > T)$)
- **CI Hardening & Test Expansion:** เพิ่มชุดทดสอบครอบคลุม CQR/ACI, Size Gate, E2E Pipeline, Workflow Order, 5 Risk Tiers, v3 Fan Chart และ Streamlit `AppTest` พร้อมเพิ่ม `python app/sanity_check.py` ใน `.github/workflows/ci.yml`

</details>

<details>
<summary><b>ประวัติ Phase 1 → Phase 2 Changelog (v2.0.0)</b></summary>

- อัปเกรดจาก Phase 1 recursive 1-step (`xgb_pm25.json`) เป็น 8-Province Direct Multi-Horizon Residual XGBoost (`direct_residual`, `59` leak-free features) ลด Test 2025 Window MAE จาก `7.043 / 9.265 / 9.095` ลงเหลือ `4.300 / 6.214 / 6.680 µg/m³`
- แก้ indentation bug ใน `notebooks/modeling.ipynb` และแทนที่ GADM Shapefile (`~102 MB`) ด้วย `data/geo/northern_8_provinces.geojson` (`~180 KB`)

</details>

---

## 🔄 GitHub Actions & CI/CD Workflows

### 1. Daily Data Fetch & Forecast (`.github/workflows/daily_fetch.yml`)

Pipeline รันอัตโนมัติทุกวัน **17:17 น. เวลาไทย (`10:17 UTC`)** หลังดาวเทียม VIIRS รอบบ่ายผ่านภาคเหนือและเข้า NRT ครบแล้ว เพื่อพยากรณ์พีคฝุ่นเช้าวันถัดไป (`h=13..17`) และเลี่ยงคิวหนาแน่นช่วง `00:00 UTC` (หรือกดรันด้วยตนเองที่ **Actions → Daily PM2.5 Data Fetch → Run workflow**):

```text
fetch_daily.py → evaluate_daily.py (Causal ACI Update) → predict.py → sanity_check.py (--check-freshness --require-probabilistic) → commit & push data/processed/ & predictions/ → notify.py --daily-summary
```

### 2. Continuous Integration (`.github/workflows/ci.yml`)

รันอัตโนมัติเมื่อมีการ `push` หรือ `pull_request` ไปยัง branch `main` บน Python `3.11` เพื่อติดตั้ง `requirements.txt` + `requirements-dev.txt`, รัน `ruff check app src tests`, ตรวจสอบ Artifact Size Gate (`<= 15 MiB`), รัน `pytest -v`, รัน `python app/sanity_check.py` และตรวจสอบ `python app/notify.py --dry-run --daily-summary`

### ตั้งค่า GitHub Actions Secrets

ไปที่ `Settings → Secrets and variables → Actions` แล้วเพิ่มค่าต่อไปนี้:

| Secret | สถานะ | คำอธิบาย |
|---|---|---|
| `MAP_KEY` | จำเป็น (สำหรับ FIRMS) | NASA FIRMS API Key สำหรับดึงจุดความร้อนรายวัน |
| `TELEGRAM_BOT_TOKEN` | ทางเลือก | Token ของ Telegram Bot จาก `@BotFather` (ใช้คู่กับ `TELEGRAM_CHAT_ID`) |
| `TELEGRAM_CHAT_ID` | ทางเลือก | Chat ID หรือ Group ID ปลายทางบน Telegram |
| `LINE_CHANNEL_ACCESS_TOKEN` | ทางเลือก | Channel Access Token ของ LINE Messaging API |
| `LINE_TO_ID` | ทางเลือก | LINE User ID / Group ID สำหรับส่งแบบ Push (หากว่างไว้ จะส่งแบบ Broadcast) |
| `DASHBOARD_URL` | ทางเลือก | URL ของ Streamlit Dashboard ที่ Deploy แล้ว สำหรับแนบลิงก์ในข้อความแจ้งเตือน |

---

## 🧹 Git History Cleanup (ทางเลือกเสริม)

แม้ว่าจะลบไฟล์ GADM Shapefile (`notebooks/gadm_thailand/` ขนาด ~102 MB) ออกจาก working tree และย้ายมาใช้ `data/geo/northern_8_provinces.geojson` (`~180 KB`) แล้ว แต่ก้อนข้อมูล (blobs) เดิมยังค้างอยู่ใน `.git` pack history หากต้องการลดขนาดประวัติ `.git` ของ repository สามารถใช้ `git-filter-repo` ได้:

```bash
pip install git-filter-repo
git filter-repo --invert-paths --path notebooks/gadm_thailand
```

> **คำเตือน**: คำสั่งนี้เป็นการเขียนประวัติ Git ใหม่ทั้งหมด (ต้อง `git push --force` และให้สมาชิกทีม clone repository ใหม่) — เป็นขั้นตอนเสริมที่ไม่จำเป็นต่อการรันแอปหรือ CI

---

## 📡 แหล่งข้อมูล

| แหล่ง | ข้อมูล | บทบาทในระบบ | ความถี่ |
|---|---|---|---|
| [NASA FIRMS VIIRS](https://firms.modaps.eosdis.nasa.gov/) | จุดความร้อน (Hotspot), Fire Radiative Power (FRP) — `VIIRS_NOAA20_NRT` + failover `VIIRS_NOAA21_NRT` | ฟีเจอร์ไฟป่า & แผนที่จุดเสี่ยง | รายวัน |
| [Open-Meteo](https://open-meteo.com/) | อุณหภูมิ, ความชื้น, ฝน, ลม, ความกดอากาศ | ฟีเจอร์อุตุนิยมวิทยาย้อนหลัง + ล่วงหน้า 8 วัน | รายชั่วโมง |
| [Open-Meteo Air Quality](https://open-meteo.com/en/docs/air-quality-api) | PM2.5 จากแบบจำลอง **CAMS Global Atmospheric Composition (~45 กม.)** (Model-estimated analysis & forecast proxy — ไม่ใช่ค่าจากสถานีภาคพื้นดิน) | ฐานข้อมูลหลักสำหรับเทรน, พยากรณ์ 7 วัน, ACI และ Benchmark | รายชั่วโมง |
| [Air4Thai (กรมควบคุมมลพิษ)](https://air4thai.pcd.go.th/webV3/) | ค่าตรวจวัดจริง PM2.5 เฉลี่ย 24 ชม. และ Thai AQI จากสถานีภาคพื้นดินใน 8 จังหวัดภาคเหนือ (`22` สถานี) | Ground-Truth Cross-Check บน Dashboard & Validation Log (`24h vs 24h`) | รายวัน (Snapshot รอบ 17:17 น.) |
| [GISTDA PM2.5](https://pm25.gistda.or.th/) | ค่าฝุ่น PM2.5 รายจังหวัดจากดาวเทียม (รายชั่วโมง + เฉลี่ย 24 ชม.) | Satellite Cross-Check & Validation Log (`24h/1h`) | รายวัน (Snapshot รอบ 17:17 น.) |

---

## 📊 ระดับ PM2.5 และการแจ้งเตือนความเสี่ยงสองระดับ (`app/notify.py`)

| ระดับ (Air4Thai / กรมควบคุมมลพิษ) | ค่า (µg/m³) | ความหมาย |
|---|---|---|
| 🔵 ดีมาก | 0 – 15.0 | อากาศดีมาก เหมาะสำหรับกิจกรรมกลางแจ้งและการท่องเที่ยว |
| 🟢 ดี | 15.1 – 25.0 | อากาศดี ทำกิจกรรมกลางแจ้งได้ตามปกติ |
| 🟡 ปานกลาง | 25.1 – 37.5 | ปานกลาง กลุ่มเปราะบางควรสังเกตอาการและลดกิจกรรมหนัก |
| 🟠 เริ่มมีผลต่อสุขภาพ | 37.6 – 75.0 | เริ่มมีผลกระทบ ควรสวมหน้ากากป้องกันฝุ่นและลดกิจกรรมกลางแจ้ง |
| 🔴 มีผลต่อสุขภาพ | > 75.0 | มีผลต่อสุขภาพ งดกิจกรรมกลางแจ้ง สวมหน้ากาก N95 และอยู่ในอาคารปิด |

### เกณฑ์ Two-Tier Conformal Risk Alerting (24h Window Peak)

| Priority | Tier | เงื่อนไข (`24h Peak`) | รูปแบบการแจ้งเตือน |
|---:|---|---|---|
| 1 | `CONFIRMED_RED` | `max(p50) >= 75.0` | 🔴 `[Confirmed]` อันตราย (พร้อมแสดง `โอกาส >75` แบบ display-only) |
| 2 | `WATCH_RED` | `max(p50) < 75.0` และ `max(ci90_upper) >= 75.0` | ⚠️🔴 `[Watch]` เฝ้าระวังความเสี่ยงแตะระดับอันตราย (`>= 75.0`) |
| 3 | `CONFIRMED_ORANGE` | `max(p50) >= 37.5` | 🟠 `[Confirmed]` เริ่มมีผลกระทบ (พร้อมแสดง `โอกาส >37.5` แบบ display-only) |
| 4 | `WATCH_ORANGE` | `max(p50) < 37.5` และ `max(ci90_upper) >= 37.5` | ⚠️🟠 `[Watch]` เฝ้าระวังความเสี่ยงเกินเกณฑ์มาตรฐาน (`>= 37.5`) |
| 5 | `NORMAL` | `max(ci90_upper) < 37.5` | 🟢/🟡 ปกติ (ส่งเฉพาะเมื่อเปิด `--daily-summary`) |

> สามารถปรับเกณฑ์ Orange ผ่าน `NOTIFY_THRESHOLD` ได้ และยังคงรองรับ legacy fallback (`> 50 µg/m³`) หากอ่านไฟล์ CSV รุ่นเก่าที่ไม่มีคอลัมน์ความน่าจะเป็น

---

## 🛠️ Tech Stack

- **ML, Conformal & Explainability** — XGBoost (`.ubj` Point + Multi-Quantile `reg:quantileerror`), scikit-learn, SciPy, SHAP
- **Dashboard** — Streamlit, Plotly (50%/90% Fan Charts)
- **Data & Geospatial** — pandas, numpy, geopandas, shapely
- **Testing & Automation** — pytest, GitHub Actions, Telegram Bot API, LINE Messaging API
- **APIs** — NASA FIRMS, Open-Meteo, Air4Thai (PCD), GISTDA PM2.5

---

## 📝 License

MIT License
