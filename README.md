# 🌫️ PM2.5 Early Warning System — ภาคเหนือไทย (`v2.0.0`)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://5t4stradfd2gjqkwszcvyr.streamlit.app/)

> 🌐 **Live Dashboard**: [https://5t4stradfd2gjqkwszcvyr.streamlit.app/](https://5t4stradfd2gjqkwszcvyr.streamlit.app/) (รองรับทั้ง **Light / Dark Mode** — สลับได้จาก Sidebar หรือธีมของระบบ)

ระบบเตือนภัยล่วงหน้าค่าฝุ่น PM2.5 สำหรับ **8 จังหวัดภาคเหนือ** พยากรณ์ล่วงหน้ารายชั่วโมง **7 วัน (168 ชั่วโมง)** ด้วยโมเดล **XGBoost Multi-Horizon Direct Residual (`v2.0.0`)** (Native JSON 5 horizon buckets, 59 leak-free features) ผสานข้อมูลจุดความร้อนจาก **NASA FIRMS VIIRS** และสภาพอากาศจาก **Open-Meteo API** พร้อมการตรวจสอบคุณภาพผลพยากรณ์อัตโนมัติ (Sanity Check), คำอธิบายผลด้วย **SHAP**, การประเมินผลเทียบ Baseline แบบ **Live**, และแจ้งเตือนผ่าน **Telegram / LINE Messaging API** ทุกวันผ่าน GitHub Actions

---

## ✨ ฟีเจอร์หลัก

- **พยากรณ์ PM2.5 ล่วงหน้า 7 วัน (168 ชั่วโมง)** — ทำนายแบบ **Direct Multi-Horizon Residual** ผ่านโมเดล 5 horizon buckets (`h1_6`, `h7_24`, `h25_48`, `h49_72`, `h73_168`) เหนือฐาน Diurnal Persistence ด้วย `artifacts/model_manifest.json` + `artifacts/models/xgb_*.json` (ขนาดรวม `7.49 MiB`, ไม่ใช้ scaler แยก และไม่มี recursive drift)
- **แผนที่จุดเสี่ยง (Hotspot Priority Map)** — คำนวณคะแนนความสำคัญจากค่า FRP, ระยะทาง และทิศทางลม พร้อมไฟล์ขอบเขตจังหวัด `data/geo/northern_8_provinces.geojson` ขนาดเบา (`180 KB`)
- **ระบบแจ้งเตือนอัตโนมัติ & ปฏิทินความเสี่ยง 7 วัน** — แบ่งระดับตามมาตรฐาน PM2.5 ของไทย และส่งสรุปจังหวัดเสี่ยง 24 ชม. ข้างหน้าผ่าน **Telegram Bot API** และ **LINE Messaging API** (Push / Broadcast)
- **SHAP Explainability (24h Peak & Multi-Horizon Gain)** — อธิบายปัจจัยหลักที่ผลักดันค่าฝุ่น ณ ชั่วโมงที่พยากรณ์สูงสุดใน 24 ชั่วโมงข้างหน้าของแต่ละจังหวัดด้วย TreeSHAP (`diurnal_baseline + expected_value + sum(shap)`) พร้อมกราฟ Top-20 Global Feature Importance เฉลี่ยข้ามทุก horizon buckets
- **Live Operational & Phase 2 Backtest Benchmark** — ติดตามค่า MAE, RMSE และ Bias รายวันข้าม Horizon (`1, 6, 12, 24, 48, 72, 120, 168h`) เทียบกับ **Persistence Baseline** และ **Open-Meteo Air Quality Forecast** พร้อมผล 2025 Backtest ของโมเดล Direct Multi-Horizon บน Dashboard
- **Light & Dark Mode Dashboard** — ปรับสีการ์ด กราฟ Plotly และแผนที่ (`carto-positron` / `carto-darkmatter`) อัตโนมัติตามธีมระบบหรือปุ่มสลับ `🌙 Dark Mode` บน Sidebar
- **Pipeline อัตโนมัติ & CI Testing** — ดึงข้อมูล + พยากรณ์ + Sanity Check (`app/sanity_check.py`) + แจ้งเตือน + ประเมินผลรายวันทุกวัน **07:00 ICT** พร้อมชุดทดสอบอัตโนมัติ `pytest`

---

## 🗺️ จังหวัดที่รองรับ

เชียงใหม่ (Chiang Mai) · เชียงราย (Chiang Rai) · ลำปาง (Lampang) · ลำพูน (Lamphun) · แม่ฮ่องสอน (Mae Hong Son) · น่าน (Nan) · พะเยา (Phayao) · แพร่ (Phrae)

---

## ☁️ Live Dashboard & การ Deploy บน Streamlit Cloud

เปิดใช้งานได้ที่ **[https://5t4stradfd2gjqkwszcvyr.streamlit.app/](https://5t4stradfd2gjqkwszcvyr.streamlit.app/)** — Streamlit Dashboard (`app/main.py`) อ่านข้อมูลที่ Pipeline อัปเดตและ commit ไว้ใน `data/processed/`, `predictions/` และ `artifacts/` โดยตรง **จึงไม่จำเป็นต้องพึ่งไฟล์ข้อมูลดิบใน `data/raw/`** หากต้องการ Deploy ใหม่บน [Streamlit Community Cloud](https://share.streamlit.io/):

1. ตรวจสอบว่าไฟล์ที่ใช้งานในหน้าเว็บถูก push ขึ้น branch `main` แล้ว (`artifacts/model_manifest.json`, `artifacts/models/xgb_*.json`, `artifacts/feature_list.json`, `data/processed/dashboard_data.csv`, `data/processed/shap_latest.csv`, `data/processed/backtest_metrics.json`, `predictions/predictions_history.csv`)
2. ไปที่ [share.streamlit.io](https://share.streamlit.io/) → คลิก **Create app** (หรือ **Deploy an app**)
3. เลือก Repository `puttibenz/pm2.5` และตั้งค่า:
   - **Branch**: `main`
   - **Main file path**: `app/main.py`
4. เปิดเมนู **Advanced settings** แล้วเลือก **Python version**: `3.11` (รองรับ Python `3.11+` ตาม `requirements.txt`)
5. *(ไม่บังคับ)* ส่วน **Secrets** ไม่จำเป็นต้องใส่สำหรับการแสดงผล Dashboard
6. กด **Deploy!** เมื่อได้ URL แล้ว ให้นำไปใส่ใน GitHub Secret `DASHBOARD_URL` เพื่อให้ข้อความแจ้งเตือน Telegram แนบลิงก์มายัง Dashboard โดยตรง

Dashboard ประกอบด้วย 6 แท็บหลัก:
`📊 ภาพรวม 8 จังหวัด` · `🔮 พยากรณ์ 7 วัน` · `🚨 ระบบแจ้งเตือน` · `🗺️ แผนที่จุดเสี่ยง` · `🧠 อธิบายโมเดล (SHAP)` · `📈 Model Performance`

---

## 📁 โครงสร้างโปรเจกต์

```text
pm2.5/
├── .github/
│   └── workflows/
│       ├── daily_fetch.yml             # GitHub Actions — รัน Pipeline รายวัน 06:23 ICT (23:23 UTC)
│       └── ci.yml                      # GitHub Actions CI — รัน pytest บน Python 3.11
│
├── app/
│   ├── main.py                         # Streamlit Dashboard (หน้าหลัก 6 แท็บ)
│   ├── components.py                   # UI components, Plotly charts, SHAP waterfall & multi-bucket Gain
│   ├── config.py                       # ค่าคงที่กลาง (จังหวัด, horizons, timezone, thresholds)
│   ├── fetch_daily.py                  # ดึง Open-Meteo + NASA FIRMS และ spatial join ด้วย GeoJSON
│   ├── predict.py                      # Direct Multi-Horizon 7-day prediction, SHAP 24h peak, history upsert
│   ├── sanity_check.py                 # ตรวจสอบความถูกต้องของผลพยากรณ์, TreeSHAP additivity และ history (exit 0/1)
│   ├── evaluate_daily.py               # ประเมินผลรายวันเทียบ Persistence & Open-Meteo AQ
│   └── notify.py                       # ส่งแจ้งเตือน 24h ล่วงหน้าผ่าน Telegram / LINE Messaging API
│
├── src/
│   ├── data_collection/
│   │   ├── fetch_open_meteo.py         # ดึงข้อมูล PM2.5 ย้อนหลัง
│   │   ├── fetch_forecast.py           # ดึงข้อมูลพยากรณ์อากาศ 7 วัน
│   │   ├── fetch_nasa_firms.py         # ดึงข้อมูล Hotspot ย้อนหลังจาก NASA FIRMS
│   │   └── merge_raw_data.py           # รวมข้อมูลจากหลายแหล่ง
│   ├── preprocessing/
│   │   └── build_features.py           # Shared feature engineering (59 DIRECT_FEATURES, legacy 69 features, load_model_bundle)
│   └── modeling/
│       ├── train_xgboost.py            # เทรน/benchmark Candidate A/B/C (--mode benchmark --promote)
│       └── evaluate.py                 # ประเมินผล h=1 / 1-step & rolling-origin 2025 backtest (2,864 trajectories)
│
├── artifacts/
│   ├── model_manifest.json             # Manifest ของ bundle v2.0.0 (direct_residual, 7.49 MiB)
│   ├── feature_list.json               # รายชื่อ 59 DIRECT_FEATURES ตามลำดับที่ใช้เทรน
│   └── models/
│       ├── xgb_h1_6.json               # Horizon bucket 1–6h
│       ├── xgb_h7_24.json              # Horizon bucket 7–24h
│       ├── xgb_h25_48.json             # Horizon bucket 25–48h
│       ├── xgb_h49_72.json             # Horizon bucket 49–72h
│       └── xgb_h73_168.json            # Horizon bucket 73–168h
│
├── data/
│   ├── geo/
│   │   └── northern_8_provinces.geojson # ขอบเขต 8 จังหวัดภาคเหนือ (~180 KB แทน GADM shapefiles 102 MB)
│   ├── raw/                            # ข้อมูลดิบจาก API (gitignored)
│   └── processed/                      # ข้อมูลประมวลผล (dashboard_data, shap_latest, backtest_metrics.json ฯลฯ)
│
├── predictions/
│   ├── predictions_7d.csv              # ผลพยากรณ์ล่วงหน้าสูงสุด 7 วันล่าสุด (รายชั่วโมง, 8 จังหวัด)
│   ├── predictions_history.csv         # ประวัติพยากรณ์แบบ long-format แยก horizon พร้อม baseline
│   └── model_metrics.csv               # ผลประเมิน MAE/RMSE รายวัน (สร้างเมื่อมีค่าจริงมาเทียบ)
│
├── tests/
│   ├── test_dashboard_theme.py         # ทดสอบ Light/Dark theme, Plotly charts, multi-bucket Gain และ AppTest
│   ├── test_model_and_predict.py       # ทดสอบ model bundle, direct/residual predict, TreeSHAP additivity
│   ├── test_evaluate_daily.py          # ทดสอบ multi-horizon metrics และการ upsert model_metrics.csv
│   ├── test_notify.py                  # ทดสอบช่วงเวลา Asia/Bangkok 24h, Telegram & LINE API (mocked)
│   └── test_geo_and_sanity.py          # ทดสอบ GeoJSON 8 จังหวัด, FIRMS spatial join และ sanity_check
│
├── notebooks/
│   ├── cleaning.ipynb                  # Data cleaning
│   ├── eda.ipynb                       # Exploratory Data Analysis
│   ├── merge.ipynb                     # การรวมข้อมูล
│   └── modeling.ipynb                  # การทดลองสร้างและ evaluate โมเดล (แก้ไข indentation bug ใน Cell 1 แล้ว)
│
├── picture/                            # รูปภาพ EDA และ SHAP plots
├── requirements.txt                    # Dependencies สำหรับรันแอปและ pipeline
├── requirements-dev.txt                # Dependencies เพิ่มเติมสำหรับทดสอบ/พัฒนา (pytest, jupyter ฯลฯ)
├── .gitignore
└── README.md
```

> **หมายเหตุการทำความสะอาดโค้ดเบส**:
> - อัปเกรดโมเดลจาก Native JSON เดี่ยว (`xgb_pm25.json` ใน Phase 1) เป็น **Phase 2 Direct Multi-Horizon Residual Bundle (`v2.0.0`)** ผ่าน `artifacts/model_manifest.json` + 5 bucket models ใน `artifacts/models/` (ขนาดรวม `7.49 MiB`, ไม่ใช้ scaler แยก)
> - แทนที่โฟลเดอร์ GADM Shapefile (`notebooks/gadm_thailand/` ขนาด ~102 MB) ด้วย `data/geo/northern_8_provinces.geojson` (~180 KB)
> - ลบไฟล์ซ้ำซ้อน/พิมพ์ผิดเดิม ได้แก่ `predictions/predictions_latest.csv` และ `src/data_collection/fetch_open_mateo_weater.py`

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

# (ทางเลือก) หากต้องการรัน pytest หรือเปิด notebooks
pip install -r requirements-dev.txt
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

### รันชุดทดสอบ (Tests)

```bash
pytest -v
```

> ทดสอบแบบ Offline 100% ด้วย `tmp_path` fixtures และ artifacts ใน repo โดยไม่ต้องพึ่ง `data/raw/`

### รันครั้งแรก (ดึงข้อมูลย้อนหลังสำหรับสร้างชุดข้อมูลฝึกสอน)

```bash
# 1. ดึงข้อมูล PM2.5 ย้อนหลัง
python src/data_collection/fetch_open_meteo.py

# 2. ดึงข้อมูล Hotspot ย้อนหลัง
python src/data_collection/fetch_nasa_firms.py

# 3. รวมข้อมูล
python src/data_collection/merge_raw_data.py
```

### เทรนและประเมินผลโมเดล (Train, Benchmark & Offline Backtest)

```bash
# รัน Benchmark เปรียบเทียบ Candidate A/B/C และ promote ผู้ชนะอัตโนมัติ (เมื่อผ่าน Promotion Gate)
python src/modeling/train_xgboost.py --mode benchmark --promote

# หรือเทรนเฉพาะโหมด direct_residual โดยตรง
python src/modeling/train_xgboost.py --mode direct_residual

# รันประเมินผล bundle ปัจจุบัน (Horizon h=1 และ Rolling-Origin 2025 Backtest) → data/processed/backtest_metrics.json
python src/modeling/evaluate.py
```

### รัน Daily Pipeline (ตามลำดับเดียวกับ GitHub Actions)

```bash
# 1. ดึงข้อมูลวันนี้ (Open-Meteo + NASA FIRMS + GeoJSON spatial join)
python app/fetch_daily.py

# 2. ดึงพยากรณ์อากาศล่วงหน้า 7 วัน
python src/data_collection/fetch_forecast.py

# 3. สร้างพยากรณ์ PM2.5 แบบ Direct Multi-Horizon + คำนวณ TreeSHAP 24h Peak + บันทึก predictions_history.csv
python app/predict.py

# 4. ตรวจสอบความสมบูรณ์ของผลพยากรณ์, TreeSHAP additivity และ history (exit 1 ทันทีหากพบค่าผิดปกติ)
python app/sanity_check.py

# 5. ส่งแจ้งเตือน / สรุปค่าฝุ่น 24 ชม. ข้างหน้า (เพิ่ม --daily-summary หรือ --dry-run ได้)
python app/notify.py --daily-summary

# 6. ประเมินผลพยากรณ์ย้อนหลังเทียบกับค่าตรวจวัดจริงล่าสุด → predictions/model_metrics.csv
python app/evaluate_daily.py
```

### เปิด Dashboard

```bash
streamlit run app/main.py
```

เปิดเบราว์เซอร์ที่ `http://localhost:8501`

---

## 🤖 โมเดลและ Features (`v2.0.0` — Phase 2 Direct Multi-Horizon Residual)

| รายละเอียด | ค่า |
|---|---|
| Release Tag | `v2.0.0` (Phase 2 Model Upgrade) |
| Model Type / Architecture | `direct_residual` — `direct_multi_horizon_residual_xgboost` |
| Algorithm | `XGBRegressor` (XGBoost, `reg:absoluteerror`, `max_depth=5`, 5 Horizon-Bucket Models) |
| Target Formulation | ทำนาย residual `PM2.5(t₀ + h) − Diurnal_Baseline(t₀, h)` แล้วรวมกลับ (clip `≥ 0`) |
| Format & Size | Native JSON bundle (`artifacts/model_manifest.json` + 5 files ใน `artifacts/models/` — รวม `7,857,551` bytes / **`7.49 MiB`**, ไม่ใช้ `StandardScaler`) |
| จำนวน Features | `59` leak-free `DIRECT_FEATURES` (`artifacts/feature_list.json` / `src/preprocessing/build_features.py`) |
| Horizon Buckets | `h1_6` (`1–6h`), `h7_24` (`7–24h`), `h25_48` (`25–48h`), `h49_72` (`49–72h`), `h73_168` (`73–168h`) |
| Horizon & Timezone | 7 วัน (`168` ชั่วโมง) · `Asia/Bangkok` (`ICT`) |

### Feature Groups (59 Leak-Free Direct Features)

- **Observed Origin State & Baselines (`18`)** — `diurnal_baseline_pm25`, `origin_pm25`, `origin_pm25_minus_diurnal`, rolling stats ของค่าฝุ่น observed (`6h, 24h, 72h, 168h`), origin deltas (`1h, 6h, 24h`), และความแตกต่างเทียบ `roll24h` / `roll168h` / `province_target_enc` (ใช้เฉพาะข้อมูล observed `<= t₀` ป้องกัน target leakage 100%)
- **Horizon (`2`)** — `horizon_h`, `horizon_days`
- **Target-Time Meteorology & 24h Weather Rolling (`12`)** — อุตุนิยมวิทยา ณ `t₀ + h` (`temperature_2m`, `relative_humidity_2m`, `precipitation_log`, `surface_pressure`, `wind_speed_10m`, `wind_dir_sin`, `wind_dir_cos`, `temp_x_humidity`) และค่า rolling 24h (`precip_roll_sum_24h_log`, `wind_roll_mean_24h`, `temp_roll_mean_24h`, `humidity_roll_mean_24h`)
- **Meteorology Deltas (`8`)** — การเปลี่ยนแปลงสภาพอากาศเทียบเวลาเริ่มต้น `t₀` (`*_delta_from_origin`) และเทียบเวลาฐาน Diurnal (`*_delta_from_diurnal`)
- **Calendar & Spatial Encoding (`11`)** — `hour`/`month`/`day`/`dayofyear` (`sin`+`cos`), `is_haze_season` (`MODEL_HAZE_MONTHS = [3, 4]`), `province_label`, `province_target_enc`
- **Fire / Hotspot (`8`)** — `hotspot_log`, `frp_sum_log`, `frp_mean_log`, interactions (`hotspot_x_haze`, `frp_x_haze`, `wind_x_hotspot`), และยอดสะสม 72h ณ เวลาเริ่มต้น (`origin_hotspot_roll_sum_72h`, `origin_frp_roll_sum_72h`)

---

## 📊 การประเมินผลโมเดล (Phase 2 Benchmark & 2025 Backtest)

ผลประเมินทั้งหมดด้านล่างสร้างขึ้นจากสคริปต์ `python src/modeling/evaluate.py` (และ `train_xgboost.py --mode benchmark --promote`) บนชุดข้อมูล `data/processed/openmeteo_firms_merged.csv` (Train ≤ `2024-06-30`, Validation `2024-07-01`–`2024-12-31`, Test `2025`) และบันทึกไว้ใน `data/processed/backtest_metrics.json`

### 1. Phase 2 Architecture Benchmark — Rolling-Origin 2025 Backtest (`2,864` Trajectories)

ทดสอบ Rolling-Origin ณ เวลา `00:00` ของทุกวันในปี 2025 (`2025-01-01` ถึง `2025-12-24` = `358` จุดเริ่มต้น × `8` จังหวัด = **`2,864` trajectories**, พยากรณ์ `168` ชั่วโมง) โดยฝึกสอนทุก Candidate เฉพาะบน Train/Val (zero test leakage) ใช้ค่าเฉลี่ย hotspot ย้อนหลัง 3 วัน (`[t0_date - 3d, t0_date]`) เป็น proxy สำหรับวันในอนาคตตรงตาม `app/predict.py` และใช้อุตุนิยมวิทยาจริงตลอดช่วงพยากรณ์

| โมเดล (Model) | Day 1 (`1–24h`) MAE / RMSE / R² | Day 3 (`49–72h`) MAE / RMSE / R² | Day 7 (`145–168h`) MAE / RMSE / R² | Mean MAE | Artifact Size | Promotion Gate |
|---|---:|---:|---:|---:|---:|:---:|
| `Persistence Baseline` | 6.622 / 9.561 / 0.5434 | 9.044 / 12.686 / 0.1953 | 10.050 / 14.128 / 0.0006 | 8.572 | - | - |
| `Diurnal Persistence` | 5.896 / 8.708 / 0.6212 | 7.501 / 10.984 / 0.3968 | 8.507 / 12.560 / 0.2102 | 7.301 | - | - |
| Candidate A (`recursive`) | 4.573 / 7.031 / 0.7531 | 6.941 / 10.577 / 0.4406 | 7.867 / 11.977 / 0.2818 | 6.460 | 3.71 MiB | PASS |
| Candidate B (`residual_recursive`) | 4.754 / 7.478 / 0.7207 | 6.683 / 10.183 / 0.4815 | 7.249 / 11.271 / 0.3640 | 6.229 | 5.75 MiB | PASS |
| **Candidate C (`direct_residual`, Winner)** | **4.300 / 6.586 / 0.7833** | **6.214 / 9.410 / 0.5572** | **6.680 / 10.359 / 0.4628** | **5.731** | **7.49 MiB** | **PASS** |

> **ผลลัพธ์ Promotion Gate (`direct_residual` Winner)**:
> - ชนะ `Diurnal Persistence` MAE **ครบทุกช่วงเวลา**: Day 1 ดีขึ้น `-1.596 µg/m³` (`-27.1%`), Day 3 ดีขึ้น `-1.287 µg/m³` (`-17.2%`), Day 7 ดีขึ้น `-1.827 µg/m³` (`-21.5%`) และชนะ `Persistence` ถึง `31%–35%`
> - ขนาด Artifacts รวม **`7.49 MiB`** (`7,857,551` bytes) ผ่านเกณฑ์ `<= 15 MiB` อย่างสบาย
> - ตรวจสอบ Vectorized vs Single-Trajectory Parity (`Chiang Mai @ 2025-03-15 00:00`, 168 steps): `max_feature_abs_diff = 1.819e-12`, `max_prediction_abs_diff = 0.0`

---

### 2. รายละเอียดผล Backtest ของ Production Model (`direct_residual` vs Baselines — Test 2025)

| Horizon | ช่วงประเมิน (Slice) | Samples | โมเดล (Model) | MAE (µg/m³) | RMSE (µg/m³) | R² |
|---|---|---:|---|---:|---:|---:|
| **Day 1** | Daily window (`1–24h`) | 68,736 | **`XGBoost (Direct Multi-Horizon)`** | **4.300** | **6.586** | **0.7833** |
| **Day 1** | Daily window (`1–24h`) | 68,736 | `Persistence Baseline` | 6.622 | 9.561 | 0.5434 |
| **Day 1** | Daily window (`1–24h`) | 68,736 | `24h Diurnal Persistence` | 5.896 | 8.708 | 0.6212 |
| **Day 1** | Exact horizon (`24h`) | 2,864 | **`XGBoost (Direct Multi-Horizon)`** | **5.710** | **8.434** | **0.6561** |
| **Day 1** | Exact horizon (`24h`) | 2,864 | `Persistence / Diurnal Persistence` | 6.455 | 9.271 | 0.5845 |
| **Day 3** | Daily window (`49–72h`) | 68,736 | **`XGBoost (Direct Multi-Horizon)`** | **6.214** | **9.410** | **0.5572** |
| **Day 3** | Daily window (`49–72h`) | 68,736 | `Persistence Baseline` | 9.044 | 12.686 | 0.1953 |
| **Day 3** | Daily window (`49–72h`) | 68,736 | `24h Diurnal Persistence` | 7.501 | 10.984 | 0.3968 |
| **Day 3** | Exact horizon (`72h`) | 2,864 | **`XGBoost (Direct Multi-Horizon)`** | **6.739** | **10.122** | **0.5044** |
| **Day 3** | Exact horizon (`72h`) | 2,864 | `Persistence / Diurnal Persistence` | 8.255 | 11.908 | 0.3140 |
| **Day 7** | Daily window (`145–168h`) | 68,736 | **`XGBoost (Direct Multi-Horizon)`** | **6.680** | **10.359** | **0.4628** |
| **Day 7** | Daily window (`145–168h`) | 68,736 | `Persistence Baseline` | 10.050 | 14.128 | 0.0006 |
| **Day 7** | Daily window (`145–168h`) | 68,736 | `24h Diurnal Persistence` | 8.507 | 12.560 | 0.2102 |
| **Day 7** | Exact horizon (`168h`) | 2,864 | **`XGBoost (Direct Multi-Horizon)`** | **7.306** | **11.189** | **0.3931** |
| **Day 7** | Exact horizon (`168h`) | 2,864 | `Persistence / Diurnal Persistence` | 9.231 | 13.237 | 0.1506 |

*(หมายเหตุ: ที่ชั่วโมงพหุคูณของ 24h คือ `24h`, `72h`, `168h` ค่า Persistence และ 24h Diurnal Persistence เท่ากันพอดีเพราะอ้างอิงค่า PM2.5 ณ เวลา `t₀` เดียวกัน)*

<details>
<summary><b>สรุปผลการฝึกสอนราย Horizon Bucket (Validation Split 2024-07-01 – 2024-12-31)</b></summary>

| Bucket | Horizons | Train Rows | Val Rows | Best Iteration | Val MAE (µg/m³) | Val Diurnal MAE | Val RMSE (µg/m³) |
|---|---|---:|---:|---:|---:|---:|---:|
| `h1_6` | `1–6h` | 102,336 | 8,496 | 498 | 1.512 | 3.797 | 2.419 |
| `h7_24` | `7–24h` | 170,560 | 25,488 | 318 | 3.016 | 3.550 | 4.093 |
| `h25_48` | `25–48h` | 204,672 | 33,984 | 334 | 3.452 | 4.318 | 4.717 |
| `h49_72` | `49–72h` | 204,672 | 33,984 | 431 | 3.696 | 4.726 | 5.067 |
| `h73_168` | `73–168h` | 409,344 | 135,936 | 499 | 3.824 | 5.163 | 5.232 |

</details>

---

### 3. การประเมินผล Horizon `h=1` (1-Step Evaluation)

ใช้โมเดล bucket `h1_6` (`horizon_h = 1`) จาก `artifacts/models/xgb_h1_6.json` ประเมินค่าพยากรณ์ 1 ชั่วโมงถัดไป:

| ขอบเขต (Scope) | ชุดข้อมูล (Split) | จำนวนตัวอย่าง (Samples) | MAE (µg/m³) | RMSE (µg/m³) | R² | MAPE (%) |
|---|---|---:|---:|---:|---:|---:|
| **All 8 Provinces** | Train | 103,672 | 1.211 | 2.363 | 0.9684 | 9.00% |
| **All 8 Provinces** | Validation | 35,328 | 1.011 | 1.577 | 0.9558 | 11.58% |
| **All 8 Provinces** | **Test 2025** | **70,080** | **1.608** | **2.937** | **0.9564** | **14.71%** |
| **Chiang Mai Only** | Train | 12,959 | 1.502 | 2.482 | 0.9605 | 8.82% |
| **Chiang Mai Only** | Validation | 4,416 | 1.592 | 2.342 | 0.9548 | 10.53% |
| **Chiang Mai Only** | **Test 2025** | **8,760** | **2.265** | **3.661** | **0.9424** | **12.98%** |

---

### 4. Live Operational Benchmark (การเปรียบเทียบกับ Open-Meteo AQ Forecast)

นอกจากการทำ Backtest บนข้อมูลปี 2025 ระบบยังติดตามความแม่นยำในการปฏิบัติงานจริงรายวันผ่าน 3 ส่วนประกอบ:

1. **`predictions/predictions_history.csv`** (สร้างโดย `app/predict.py`): บันทึกค่าพยากรณ์แบบ long-format ณ Horizons `[1, 6, 12, 24, 48, 72, 120, 168]` ชั่วโมง พร้อมเก็บค่า **Persistence (`persistence_pred`)** และ **Open-Meteo Air Quality Forecast (`openmeteo_aq_pred`)** ณ เวลาที่ออกพยากรณ์ไว้เปรียบเทียบ
2. **`app/evaluate_daily.py`**: เมื่อเวลาผ่านไปและมีค่า PM2.5 จริงเข้ามาใน `data/processed/dashboard_data.csv` (`is_predicted == False`) สคริปต์จะจับคู่ตาม `['Province', 'target_datetime']` แล้วคำนวณ `mae_xgb`, `rmse_xgb`, `bias_xgb`, `mae_persistence`, `rmse_persistence`, `mae_openmeteo`, `rmse_openmeteo` แยกตามวันที่และ `horizon_h`
3. **`predictions/model_metrics.csv`**: บันทึกผลประเมินแบบ idempotent เพื่อนำไปแสดงกราฟเปรียบเทียบราย Horizon, แนวโน้ม MAE รายวัน และตารางความคลาดเคลื่อนรายจังหวัดในแท็บ **📈 Model Performance** บน Streamlit Dashboard

> **เหตุผลที่เปรียบเทียบ Open-Meteo AQ Forecast แบบ Live**:
> Open-Meteo Previous Runs API เก็บข้อมูลย้อนหลังเฉพาะ **พยากรณ์อุตุนิยมวิทยา (Weather Forecast)** เท่านั้น ไม่ได้จัดเก็บ archive ของพยากรณ์คุณภาพอากาศ (**Air Quality / PM2.5 Forecast**) หลายวันล่วงหน้าสำหรับปี 2025 จึงไม่สามารถจำลองผล Open-Meteo AQ ย้อนหลังปี 2025 ได้โดยตรง ระบบจึงบันทึก `openmeteo_aq_pred` ณ เวลารันจริงทุกวันเพื่อประเมินเทียบกันแบบ Live อย่างโปร่งใส

---

## 🆕 Phase 1 → Phase 2 Changelog (`v2.0.0`)

- **Model Architecture Upgrade**: เปลี่ยนจากโมเดล Phase 1 (`xgb_pm25.json` แบบ recursive 1-step ที่เคยเทรนเฉพาะจังหวัดเชียงใหม่เพราะ indentation bug ใน `modeling.ipynb`) เป็น **8-Province Direct Multi-Horizon Residual XGBoost (`direct_residual`)** 5 horizon buckets (`59` leak-free `DIRECT_FEATURES`, `artifacts/model_manifest.json`, ขนาดรวม `7.49 MiB`)
- **Eliminated Recursive Drift**: ลด Test 2025 Window MAE จาก Phase 1 (`7.043 / 9.265 / 9.095 µg/m³` สำหรับ Day 1 / Day 3 / Day 7) ลงเหลือ **`4.300 / 6.214 / 6.680 µg/m³`** (`-38.9% / -32.9% / -26.6%`) และเอาชนะ `Diurnal Persistence` ได้ครบทุกช่วงเวลา
- **Fixed `notebooks/modeling.ipynb`**: แก้ไข indentation bug ใน Cell 1 ที่เคย `return` ตั้งแต่จังหวัดแรก ให้ประมวลผลครบทั้ง 8 จังหวัดสอดคล้องกับ `src/preprocessing/build_features.py`
- **Pipeline & Dashboard `v2.0.0`**: อัปเกรด `app/predict.py`, `app/sanity_check.py`, `app/components.py` และ `app/main.py` ให้รองรับ bundle manifest, TreeSHAP residual additivity (`diurnal_baseline + expected_value + sum(shap)`), กราฟ Feature Importance เฉลี่ยข้ามทุก horizon buckets และแสดงผลเฉพาะโมเดล Phase 2 บน Dashboard

---

## 🔄 GitHub Actions & CI/CD Workflows

### 1. Daily Data Fetch & Forecast (`.github/workflows/daily_fetch.yml`)

Pipeline รันอัตโนมัติทุกวัน **06:23 น. เวลาไทย (`23:23 UTC`)** เพื่อเลี่ยงคิวหนาแน่นช่วง `00:00 UTC` (หรือกดรันด้วยตนเองที่ **Actions → Daily PM2.5 Data Fetch → Run workflow**):

```text
fetch_daily.py + fetch_forecast.py → predict.py → sanity_check.py → notify.py --daily-summary → evaluate_daily.py → commit data/ & predictions/
```

### 2. Continuous Integration (`.github/workflows/ci.yml`)

รันอัตโนมัติเมื่อมีการ `push` หรือ `pull_request` ไปยัง branch `main` บน Python `3.11` เพื่อติดตั้ง `requirements.txt` + `requirements-dev.txt` และรัน `pytest -v`

### ตั้งค่า GitHub Actions Secrets

ไปที่ `Settings → Secrets and variables → Actions` แล้วเพิ่มค่าต่อไปนี้:

| Secret | สถานะ | คำอธิบาย |
|---|---|---|
| `MAP_KEY` | จำเป็น (สำหรับ FIRMS) | NASA FIRMS API Key สำหรับดึงจุดความร้อนรายวัน |
| `TELEGRAM_BOT_TOKEN` | ทางเลือก | Token ของ Telegram Bot จาก `@BotFather` (ใช้คู่กับ `TELEGRAM_CHAT_ID`) |
| `TELEGRAM_CHAT_ID` | ทางเลือก | Chat ID หรือ Group ID ปลายทางบน Telegram |
| `LINE_CHANNEL_ACCESS_TOKEN` | ทางเลือก | Channel Access Token ของ LINE Messaging API (ใช้แทน LINE Notify ที่ปิดบริการ) |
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

| แหล่ง | ข้อมูล | ความถี่ |
|---|---|---|
| [NASA FIRMS VIIRS](https://firms.modaps.eosdis.nasa.gov/) | จุดความร้อน (Hotspot), Fire Radiative Power (FRP) | รายวัน |
| [Open-Meteo](https://open-meteo.com/) | อุณหภูมิ, ความชื้น, ฝน, ลม, ความกดอากาศ | รายชั่วโมง |
| [Open-Meteo Air Quality](https://open-meteo.com/) | PM2.5 (ค่าจริง + พยากรณ์สำหรับเทียบ Benchmark แบบ Live) | รายชั่วโมง |

---

## 📊 ระดับ PM2.5 (มาตรฐานไทย)

| ระดับ | ค่า (µg/m³) | ความหมาย |
|---|---|---|
| 🟢 ดีมาก | 0 – 25 | ทำกิจกรรมกลางแจ้งได้ตามปกติ |
| 🟡 ดี | 26 – 37 | อากาศดี ไม่มีผลต่อสุขภาพ |
| 🟠 ปานกลาง | 38 – 50 | กลุ่มเสี่ยงควรลดกิจกรรมกลางแจ้ง |
| 🔴 เริ่มมีผลต่อสุขภาพ | 51 – 90 | ทุกคนควรลดกิจกรรมกลางแจ้ง |
| 🟣 มีผลต่อสุขภาพ | > 90 | หยุดทุกกิจกรรมกลางแจ้ง สวมหน้ากาก N95 |

> ระบบแจ้งเตือนอัตโนมัติ (`app/notify.py`) ในโหมด `🚨 แจ้งเตือน` จะเน้นเตือนจังหวัดที่ค่าพยากรณ์ 24 ชม. ข้างหน้าเกิน **50 µg/m³** (`🟠 เริ่มมีผลต่อสุขภาพ`) และยกระดับเป็น **`🔴 มีผลต่อสุขภาพ`** เมื่อเกิน **75 µg/m³** โดยใน GitHub Actions เปิดใช้งาน `--daily-summary` (`🌤️ สรุปพยากรณ์รายวัน`) เพื่อส่งสรุปอันดับทั้ง 8 จังหวัดให้ทุกเช้าแม้วันที่ค่าฝุ่นปกติ (ปรับเกณฑ์ได้ผ่าน `NOTIFY_THRESHOLD`)

---

## 🛠️ Tech Stack

- **ML & Explainability** — XGBoost (Native JSON), scikit-learn, SHAP
- **Dashboard** — Streamlit, Plotly
- **Data & Geospatial** — pandas, numpy, geopandas, shapely
- **Testing & Automation** — pytest, GitHub Actions, Telegram Bot API, LINE Messaging API
- **APIs** — NASA FIRMS, Open-Meteo

---

## 📝 License

MIT License