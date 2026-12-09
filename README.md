# 🌫️ PM2.5 Early Warning System — ภาคเหนือไทย

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://5t4stradfd2gjqkwszcvyr.streamlit.app/)

> 🌐 **Live Dashboard**: [https://5t4stradfd2gjqkwszcvyr.streamlit.app/](https://5t4stradfd2gjqkwszcvyr.streamlit.app/) (รองรับทั้ง **Light / Dark Mode** — สลับได้จาก Sidebar หรือธีมของระบบ)

ระบบเตือนภัยล่วงหน้าค่าฝุ่น PM2.5 สำหรับ **8 จังหวัดภาคเหนือ** พยากรณ์ล่วงหน้ารายชั่วโมง **7 วัน (168 ชั่วโมง)** ด้วยโมเดล XGBoost (Native JSON, 69 features) ผสานข้อมูลจุดความร้อนจาก **NASA FIRMS VIIRS** และสภาพอากาศจาก **Open-Meteo API** พร้อมการตรวจสอบคุณภาพผลพยากรณ์อัตโนมัติ (Sanity Check), คำอธิบายผลด้วย **SHAP**, การประเมินผลเทียบ Baseline แบบ **Live**, และแจ้งเตือนผ่าน **Telegram / LINE Messaging API** ทุกวันผ่าน GitHub Actions

---

## ✨ ฟีเจอร์หลัก

- **พยากรณ์ PM2.5 ล่วงหน้า 7 วัน (168 ชั่วโมง)** — ทำนายทีละชั่วโมงแบบ Recursive Forecasting ด้วยโมเดล `artifacts/xgb_pm25.json` (ไม่ใช้ scaler แยก)
- **แผนที่จุดเสี่ยง (Hotspot Priority Map)** — คำนวณคะแนนความสำคัญจากค่า FRP, ระยะทาง และทิศทางลม พร้อมไฟล์ขอบเขตจังหวัด `data/geo/northern_8_provinces.geojson` ขนาดเบา (`180 KB`)
- **ระบบแจ้งเตือนอัตโนมัติ & ปฏิทินความเสี่ยง 7 วัน** — แบ่งระดับตามมาตรฐาน PM2.5 ของไทย และส่งสรุปจังหวัดเสี่ยง 24 ชม. ข้างหน้าผ่าน **Telegram Bot API** และ **LINE Messaging API** (Push / Broadcast)
- **SHAP Explainability (24h Peak)** — อธิบายปัจจัยหลักที่ผลักดันค่าฝุ่น ณ ชั่วโมงที่พยากรณ์สูงสุดใน 24 ชั่วโมงข้างหน้าของแต่ละจังหวัด
- **Live Operational & Backtest Benchmark** — ติดตามค่า MAE, RMSE และ Bias รายวันข้าม Horizon (`1, 6, 12, 24, 48, 72, 120, 168h`) เทียบกับ **Persistence Baseline** และ **Open-Meteo Air Quality Forecast** บน Dashboard
- **Light & Dark Mode Dashboard** — ปรับสีการ์ด กราฟ Plotly และแผนที่ (`carto-positron` / `carto-darkmatter`) อัตโนมัติตามธีมระบบหรือปุ่มสลับ `🌙 Dark Mode` บน Sidebar
- **Pipeline อัตโนมัติ & CI Testing** — ดึงข้อมูล + พยากรณ์ + Sanity Check (`app/sanity_check.py`) + แจ้งเตือน + ประเมินผลรายวันทุกวัน **07:00 ICT** พร้อมชุดทดสอบอัตโนมัติ `pytest`

---

## 🗺️ จังหวัดที่รองรับ

เชียงใหม่ (Chiang Mai) · เชียงราย (Chiang Rai) · ลำปาง (Lampang) · ลำพูน (Lamphun) · แม่ฮ่องสอน (Mae Hong Son) · น่าน (Nan) · พะเยา (Phayao) · แพร่ (Phrae)

---

## ☁️ Live Dashboard & การ Deploy บน Streamlit Cloud

เปิดใช้งานได้ที่ **[https://5t4stradfd2gjqkwszcvyr.streamlit.app/](https://5t4stradfd2gjqkwszcvyr.streamlit.app/)** — Streamlit Dashboard (`app/main.py`) อ่านข้อมูลที่ Pipeline อัปเดตและ commit ไว้ใน `data/processed/`, `predictions/` และ `artifacts/` โดยตรง **จึงไม่จำเป็นต้องพึ่งไฟล์ข้อมูลดิบใน `data/raw/`** หากต้องการ Deploy ใหม่บน [Streamlit Community Cloud](https://share.streamlit.io/):

1. ตรวจสอบว่าไฟล์ที่ใช้งานในหน้าเว็บถูก push ขึ้น branch `main` แล้ว (`artifacts/xgb_pm25.json`, `artifacts/feature_list.json`, `data/processed/dashboard_data.csv`, `data/processed/shap_latest.csv`, `data/processed/backtest_metrics.json`, `predictions/predictions_history.csv`)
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
│   ├── components.py                   # UI components, Plotly charts, SHAP waterfall
│   ├── config.py                       # ค่าคงที่กลาง (จังหวัด, horizons, timezone, thresholds)
│   ├── fetch_daily.py                  # ดึง Open-Meteo + NASA FIRMS และ spatial join ด้วย GeoJSON
│   ├── predict.py                      # Recursive 7-day prediction, SHAP 24h peak, history upsert
│   ├── sanity_check.py                 # ตรวจสอบความถูกต้องของผลพยากรณ์, SHAP และ history (exit 0/1)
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
│   │   └── build_features.py           # Shared feature engineering (batch + single-row, 69 features)
│   └── modeling/
│       ├── train_xgboost.py            # เทรนโมเดล XGBoost ทั้ง 8 จังหวัด (บันทึกเป็น native JSON)
│       └── evaluate.py                 # ประเมินผล 1-step & rolling-origin 2025 recursive backtest
│
├── artifacts/
│   ├── xgb_pm25.json                   # โมเดล XGBoost (Native JSON format, 69 features)
│   └── feature_list.json               # รายชื่อ features 69 ตัวตามลำดับที่ใช้เทรน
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
│   ├── test_model_and_predict.py       # ทดสอบ native model, feature parity, recursive predict, SHAP
│   ├── test_evaluate_daily.py          # ทดสอบ multi-horizon metrics และการ upsert model_metrics.csv
│   ├── test_notify.py                  # ทดสอบช่วงเวลา Asia/Bangkok 24h, Telegram & LINE API (mocked)
│   └── test_geo_and_sanity.py          # ทดสอบ GeoJSON 8 จังหวัด, FIRMS spatial join และ sanity_check
│
├── notebooks/
│   ├── cleaning.ipynb                  # Data cleaning
│   ├── eda.ipynb                       # Exploratory Data Analysis
│   ├── merge.ipynb                     # การรวมข้อมูล
│   └── modeling.ipynb                  # การทดลองสร้างและ evaluate โมเดล
│
├── picture/                            # รูปภาพ EDA และ SHAP plots
├── requirements.txt                    # Dependencies สำหรับรันแอปและ pipeline
├── requirements-dev.txt                # Dependencies เพิ่มเติมสำหรับทดสอบ/พัฒนา (pytest, jupyter ฯลฯ)
├── .gitignore
└── README.md
```

> **หมายเหตุการทำความสะอาดโค้ดเบส**:
> - เปลี่ยนโมเดลเป็น `artifacts/xgb_pm25.json` แบบ Native JSON โดยตรง (ยกเลิกการใช้ไฟล์โมเดล `.pkl` และ feature scaler แยก)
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

### เทรนและประเมินผลโมเดล (Train & Offline Backtest)

```bash
# เทรนโมเดล XGBoost ครอบคลุมทั้ง 8 จังหวัดและบันทึก artifacts/xgb_pm25.json + feature_list.json
python src/modeling/train_xgboost.py

# รันประเมินผล 1-Step และ Rolling-Origin Recursive 2025 Backtest → data/processed/backtest_metrics.json
python src/modeling/evaluate.py
```

### รัน Daily Pipeline (ตามลำดับเดียวกับ GitHub Actions)

```bash
# 1. ดึงข้อมูลวันนี้ (Open-Meteo + NASA FIRMS + GeoJSON spatial join)
python app/fetch_daily.py

# 2. ดึงพยากรณ์อากาศล่วงหน้า 7 วัน
python src/data_collection/fetch_forecast.py

# 3. สร้างพยากรณ์ PM2.5 + คำนวณ SHAP 24h Peak + บันทึก predictions_history.csv
python app/predict.py

# 4. ตรวจสอบความสมบูรณ์ของผลพยากรณ์, SHAP และ history (exit 1 ทันทีหากพบค่าผิดปกติ)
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

## 🤖 โมเดลและ Features

| รายละเอียด | ค่า |
|---|---|
| Algorithm | `XGBRegressor` (XGBoost) |
| Format | Native JSON (`artifacts/xgb_pm25.json` — ไม่ใช้ `StandardScaler`) |
| จำนวน Features | `69` (`artifacts/feature_list.json` / `src/preprocessing/build_features.py`) |
| Forecasting Method | Recursive (hour-by-hour ต่อเนื่องรายจังหวัด) |
| Horizon | 7 วัน (`168` ชั่วโมง) |
| Timezone | `Asia/Bangkok` (`ICT`) |

### Feature Groups (69 Features)

- **PM2.5 Lag** — ค่าฝุ่นย้อนหลัง `1h, 2h, 3h, 6h, 12h, 24h, 48h, 72h`
- **PM2.5 Rolling Statistics** — `mean`, `std` (`ddof=1`), `max` ใน windows `3h, 6h, 12h, 24h, 48h, 168h` (shift 1h เพื่อป้องกัน leakage)
- **Fire / Hotspot** — `hotspot_count`, `frp_sum`, `frp_mean` (`log1p`) พร้อม lags (`24h, 48h, 72h`) และ rolling sums (`24h, 48h, 168h`) จาก NASA FIRMS
- **Meteorology** — อุณหภูมิ (`temperature_2m`), ความชื้น (`relative_humidity_2m`), ฝน (`precipitation_log`), ความกดอากาศ (`surface_pressure`), ความเร็วลม (`wind_speed_10m`), ทิศทางลม
- **Cyclical & Spatial Encoding** — `hour`/`month`/`day` (`sin`+`cos`), `wind_dir` (`sin`+`cos`), `year`, `province_label`, `province_target_enc`
- **Interaction, Seasonal & Delta** — `is_haze_season` (มี.ค.–เม.ย. สำหรับโมเดล `MODEL_HAZE_MONTHS = [3, 4]`), `temp_x_humidity`, `hotspot_x_haze`, `frp_x_haze`, `wind_x_hotspot`, และ delta features (`pm25_delta_1h`, `pm25_delta_24h`, `humidity_delta_1h`, `humidity_delta_24h`)

---

## 📊 การประเมินผลโมเดล (Model Evaluation & Recursive Horizon Benchmark)

ผลประเมินทั้งหมดด้านล่างสร้างขึ้นจากสคริปต์ `python src/modeling/evaluate.py` บนชุดข้อมูล `data/processed/openmeteo_firms_merged.csv` (Train ≤ `2024-06-30`, Validation `2024-07-01`–`2024-12-31`, Test `2025`) และบันทึกไว้ใน `data/processed/backtest_metrics.json`

### 1. การประเมินผลแบบ 1-Step (Teacher-Forced Evaluation)

ใช้ค่า PM2.5 จริงในชั่วโมงก่อนหน้าเป็น lag สำหรับทำนาย 1 ชั่วโมงถัดไป ของโมเดล production ปัจจุบัน `artifacts/xgb_pm25.json` (`best_iteration = 233`, `284` boosted rounds):

| ขอบเขต (Scope) | ชุดข้อมูล (Split) | จำนวนตัวอย่าง (Samples) | MAE (µg/m³) | RMSE (µg/m³) | R² | MAPE (%) |
|---|---|---:|---:|---:|---:|---:|
| **All 8 Provinces** | Train | 104,448 | 1.337 | 3.102 | 0.9453 | 13.96% |
| **All 8 Provinces** | Validation | 35,328 | 1.127 | 1.690 | 0.9493 | 20.09% |
| **All 8 Provinces** | **Test 2025** | **70,080** | **1.701** | **3.213** | **0.9478** | **21.43%** |
| **Chiang Mai Only** | Train | 13,056 | 0.966 | 1.497 | 0.9856 | 6.02% |
| **Chiang Mai Only** | Validation | 4,416 | 1.380 | 2.218 | 0.9595 | 9.00% |
| **Chiang Mai Only** | **Test 2025** | **8,760** | **2.092** | **3.905** | **0.9345** | **11.55%** |

> **หมายเหตุเรื่อง `modeling.ipynb` vs `train_xgboost.py`**:
> - ใน `notebooks/modeling.ipynb` Cell 1 มีคำสั่ง `return` เยื้องอยู่ภายในลูป `for prov` ทำให้ไฟล์ `artifacts/xgb_pm25.json` เดิมถูกเทรนและประเมินผลเฉพาะข้อมูลจังหวัด **Chiang Mai** (`base_score = 21.587774`) จึงเป็นเหตุผลว่าทำไมใน Notebook จึงเน้นรายงานผลของ Chiang Mai
> - เมื่อปรับมาใช้ `src/modeling/train_xgboost.py` ที่เรียก `build_features_batch()` ครอบคลุม **ทั้ง 8 จังหวัด** (`best_iteration = 644`, `best val MAE = 0.7588`) ผล Benchmark แบบ 1-Step บน **Test 2025 (All 8 Provinces)** ดีขึ้นเป็น **MAE `1.244` · RMSE `2.466` · R² `0.9692`** (`MAPE 11.21%`) และ Test 2025 Chiang Mai เป็น **MAE `1.894` · RMSE `3.175` · R² `0.9567`** (`MAPE 10.82%`)

---

### 2. การประเมินผลแบบพยากรณ์ต่อเนื่อง 7 วัน (Recursive Horizon Evaluation — Test 2025)

ทดสอบ Rolling-Origin ณ เวลา `00:00` ของทุกวันในปี 2025 (`2025-01-01` ถึง `2025-12-24` = `358` จุดเริ่มต้น × `8` จังหวัด = **`2,864` trajectories**, พยากรณ์ต่อเนื่อง `168` ชั่วโมง) โดยใช้ค่าเฉลี่ย hotspot ย้อนหลัง 3 วัน (`[t0_date - 3d, t0_date]`) เป็น proxy สำหรับวันในอนาคตตรงตาม `app/predict.py` และใช้อุตุนิยมวิทยาจริงตลอดช่วงพยากรณ์

| Horizon | ช่วงประเมิน (Slice) | Samples | โมเดล (Model) | MAE (µg/m³) | RMSE (µg/m³) | R² |
|---|---|---:|---|---:|---:|---:|
| **Day 1** | Daily window (`1–24h`) | 68,736 | `XGBoost Recursive` | 7.043 | 9.592 | 0.5404 |
| **Day 1** | Daily window (`1–24h`) | 68,736 | `Persistence Baseline` | 6.622 | 9.561 | 0.5434 |
| **Day 1** | Daily window (`1–24h`) | 68,736 | `24h Diurnal Persistence` | 5.896 | 8.708 | 0.6212 |
| **Day 1** | Exact horizon (`24h`) | 2,864 | `XGBoost Recursive` | 8.706 | 11.507 | 0.3598 |
| **Day 1** | Exact horizon (`24h`) | 2,864 | `Persistence Baseline` | 6.455 | 9.271 | 0.5845 |
| **Day 1** | Exact horizon (`24h`) | 2,864 | `24h Diurnal Persistence` | 6.455 | 9.271 | 0.5845 |
| **Day 3** | Daily window (`49–72h`) | 68,736 | `XGBoost Recursive` | 9.265 | 12.389 | 0.2326 |
| **Day 3** | Daily window (`49–72h`) | 68,736 | `Persistence Baseline` | 9.044 | 12.686 | 0.1953 |
| **Day 3** | Daily window (`49–72h`) | 68,736 | `24h Diurnal Persistence` | 7.501 | 10.984 | 0.3968 |
| **Day 3** | Exact horizon (`72h`) | 2,864 | `XGBoost Recursive` | 9.055 | 12.266 | 0.2721 |
| **Day 3** | Exact horizon (`72h`) | 2,864 | `Persistence Baseline` | 8.255 | 11.908 | 0.3140 |
| **Day 3** | Exact horizon (`72h`) | 2,864 | `24h Diurnal Persistence` | 8.255 | 11.908 | 0.3140 |
| **Day 7** | Daily window (`145–168h`) | 68,736 | **`XGBoost Recursive`** | **9.095** | **12.521** | **0.2151** |
| **Day 7** | Daily window (`145–168h`) | 68,736 | `Persistence Baseline` | 10.050 | 14.128 | 0.0006 |
| **Day 7** | Daily window (`145–168h`) | 68,736 | `24h Diurnal Persistence` | 8.507 | 12.560 | 0.2102 |
| **Day 7** | Exact horizon (`168h`) | 2,864 | `XGBoost Recursive` | 9.414 | 12.693 | 0.2190 |
| **Day 7** | Exact horizon (`168h`) | 2,864 | `Persistence Baseline` | 9.231 | 13.237 | 0.1506 |
| **Day 7** | Exact horizon (`168h`) | 2,864 | `24h Diurnal Persistence` | 9.231 | 13.237 | 0.1506 |

> **ข้อสังเกตเชิงเทคนิค (Recursive Drift vs Long-Horizon Skill)**:
> - **ช่วงสั้น (`1–24h`, `49–72h`)**: การพยากรณ์แบบ Recursive ต้องนำค่าทำนายชั่วโมงก่อนหน้ามาป้อนกลับเข้า `pm25_lag_*` และ `pm25_roll_*` จึงเกิดความคลาดเคลื่อนสะสม (**recursive drift**) ในระยะสั้นเมื่อเทียบกับ Persistence และ 24h Diurnal Persistence (หมายเหตุ: ที่ชั่วโมงพหุคูณของ 24h คือ `24h`, `72h`, `168h` ค่า Persistence และ 24h Diurnal Persistence จะเท่ากันพอดีเพราะอ้างอิงค่า PM2.5 ณ เวลา `t0` เดียวกัน)
> - **ช่วงวันที่ 7 (`145–168h`)**: เมื่อพ้นระยะ 5–7 วัน ค่า Persistence เริ่มเสื่อมความแม่นยำลงอย่างมาก (`R² = 0.0006`) ในขณะที่ **XGBoost Recursive** ใช้สัญญาณอุตุนิยมวิทยาและบริบทฤดูกาลช่วยพยากรณ์จน **เอาชนะ Persistence Baseline ได้ชัดเจน** (`MAE 9.095 vs 10.050 µg/m³`, `RMSE 12.521 vs 14.128 µg/m³`, `R² 0.2151 vs 0.0006`) รวมถึงมี RMSE และ R² เหนือกว่า `24h Diurnal Persistence` เล็กน้อย (`RMSE 12.521 vs 12.560`)

---

### 3. Live Operational Benchmark (การเปรียบเทียบกับ Open-Meteo AQ Forecast)

นอกจากการทำ Backtest บนข้อมูลปี 2025 ระบบยังติดตามความแม่นยำในการปฏิบัติงานจริงรายวันผ่าน 3 ส่วนประกอบ:

1. **`predictions/predictions_history.csv`** (สร้างโดย `app/predict.py`): บันทึกค่าพยากรณ์แบบ long-format ณ Horizons `[1, 6, 12, 24, 48, 72, 120, 168]` ชั่วโมง พร้อมเก็บค่า **Persistence (`persistence_pred`)** และ **Open-Meteo Air Quality Forecast (`openmeteo_aq_pred`)** ณ เวลาที่ออกพยากรณ์ไว้เปรียบเทียบ
2. **`app/evaluate_daily.py`**: เมื่อเวลาผ่านไปและมีค่า PM2.5 จริงเข้ามาใน `data/processed/dashboard_data.csv` (`is_predicted == False`) สคริปต์จะจับคู่ตาม `['Province', 'target_datetime']` แล้วคำนวณ `mae_xgb`, `rmse_xgb`, `bias_xgb`, `mae_persistence`, `rmse_persistence`, `mae_openmeteo`, `rmse_openmeteo` แยกตามวันที่และ `horizon_h`
3. **`predictions/model_metrics.csv`**: บันทึกผลประเมินแบบ idempotent เพื่อนำไปแสดงกราฟเปรียบเทียบราย Horizon, แนวโน้ม MAE รายวัน และตารางความคลาดเคลื่อนรายจังหวัดในแท็บ **📈 Model Performance** บน Streamlit Dashboard

> **เหตุผลที่เปรียบเทียบ Open-Meteo AQ Forecast แบบ Live**:
> Open-Meteo Previous Runs API เก็บข้อมูลย้อนหลังเฉพาะ **พยากรณ์อุตุนิยมวิทยา (Weather Forecast)** เท่านั้น ไม่ได้จัดเก็บ archive ของพยากรณ์คุณภาพอากาศ (**Air Quality / PM2.5 Forecast**) หลายวันล่วงหน้าสำหรับปี 2025 จึงไม่สามารถจำลองผล Open-Meteo AQ ย้อนหลังปี 2025 ได้โดยตรง ระบบจึงบันทึก `openmeteo_aq_pred` ณ เวลารันจริงทุกวันเพื่อประเมินเทียบกันแบบ Live อย่างโปร่งใส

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