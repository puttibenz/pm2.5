# Shared configurations for PM2.5 Early Warning System

# Broader northern haze season (Jan–Apr) used for UI/contextual references
IS_HAZE_MONTHS = [1, 2, 3, 4]
# Peak haze months (Mar–Apr) used for feature engineering and XGBoost training
MODEL_HAZE_MONTHS = [3, 4]

PM25_THRESHOLDS = [25, 37.5, 50, 75]
FIRMS_BBOX_THAILAND = "97.3,17.5,102.5,20.5"
FIRMS_BBOX_GMS = "92.0,13.0,106.0,26.0"
FORECAST_DAYS = 7
NOTIFY_THRESHOLD_MODERATE = 37.5
NOTIFY_THRESHOLD_HIGH = 50
NOTIFY_THRESHOLD_DANGER = 75

# Feature engineering & evaluation constants
LAG_HOURS = [1, 2, 3, 6, 12, 24, 48, 72]
FIRE_LAGS = [24, 48, 72]
WINDOWS = [3, 6, 12, 24, 48, 168]
FIRE_ROLL_WINDOWS = [24, 48, 168]
HISTORY_HORIZONS = [1, 6, 12, 24, 48, 72, 120, 168]

# Timezone & artifact paths (relative to repo root; active Phase 2 bundle reads artifacts/model_manifest.json)
TIMEZONE = "Asia/Bangkok"
MODEL_PATH_REL = "artifacts/xgb_pm25.json"
GEOJSON_PATH_REL = "data/geo/northern_8_provinces.geojson"

PROVINCE_COORDS = {
    "Chiang Mai":   {"lat": 18.7883, "lon": 98.9853},
    "Chiang Rai":   {"lat": 19.9105, "lon": 99.8253},
    "Mae Hong Son": {"lat": 19.3003, "lon": 97.9654},
    "Lamphun":      {"lat": 18.5745, "lon": 99.0087},
    "Lampang":      {"lat": 18.2888, "lon": 99.4930},
    "Phayao":       {"lat": 19.1666, "lon": 99.9022},
    "Phrae":        {"lat": 18.1446, "lon": 100.1403},
    "Nan":          {"lat": 18.7756, "lon": 100.7730},
}

PROVINCES = sorted(list(PROVINCE_COORDS.keys()))

PROVINCE_NAMES_TH = {
    "Chiang Mai":   "เชียงใหม่",
    "Chiang Rai":   "เชียงราย",
    "Lampang":      "ลำปาง",
    "Lamphun":      "ลำพูน",
    "Mae Hong Son": "แม่ฮ่องสอน",
    "Nan":          "น่าน",
    "Phayao":       "พะเยา",
    "Phrae":        "แพร่",
}


def get_province_display_name(province: str, include_en: bool = False) -> str:
    """Return the Thai display name for a canonical English province key."""
    th = PROVINCE_NAMES_TH.get(province, province)
    if include_en and th != province:
        return f"{th} ({province})"
    return th

PROVINCE_LABELS = {p: i for i, p in enumerate(PROVINCES)}

PROVINCE_MEAN_MAP = {
    'Chiang Mai':   21.587774223034735,
    'Chiang Rai':   19.978260207190736,
    'Lampang':      18.251279707495428,
    'Lamphun':      17.79868982327849,
    'Mae Hong Son': 12.911837294332724,
    'Nan':          18.212416209628277,
    'Phayao':       17.143692870201097,
    'Phrae':        17.761144119439365,
}
