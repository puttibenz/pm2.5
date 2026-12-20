# MATH_SPEC.md — Mathematical Specification for Probabilistic PM2.5 Forecasting

> Formal specification for **Multi-Horizon Asymmetric CQR + Delayed-Feedback ACI + Hotspot-Weighted Local Volatility** on the 8-province Northern Thailand PM2.5 forecasting backbone.

---

## 1. Problem Setup & Notation

- **Provinces:** $p \in \mathcal{P}$, $|\mathcal{P}| = 8$ (`Chiang Mai`, `Chiang Rai`, `Lampang`, `Lamphun`, `Mae Hong Son`, `Nan`, `Phayao`, `Phrae`).
- **Hourly Target:** $Y_{p,t} \ge 0$ denotes observed $\text{PM}_{2.5}$ (µg/m³) at province $p$ and Bangkok wall-clock hour $t$.
- **Forecast Horizon & Buckets:** For origin time $t_0$ and horizon $h \in \{1, \dots, 168\}$, assign $h$ to one of 5 disjoint horizon buckets $b(h) \in \mathcal{B}$:
  $$\mathcal{B} = \{\text{h1\_6}: [1,6],\; \text{h7\_24}: [7,24],\; \text{h25\_48}: [25,48],\; \text{h49\_72}: [49,72],\; \text{h73\_168}: [73,168]\}$$
- **Diurnal Persistence Baseline:** Strictly causal ($\le t_0$) lookup of the corresponding hour in the 24h cycle ending at $t_0$:
  $$\hat{B}_{p,t_0,h} = Y_{p,\; t_0 - (24 - ((h - 1)\bmod 24) - 1)}$$
- **Direct Residual Target:**
  $$R_{p,t_0,h} = Y_{p,t_0+h} - \hat{B}_{p,t_0,h}$$
- **Feature Vector:** $x_{p,t_0,h} \in \mathbb{R}^{59}$ (`DIRECT_FEATURES`), comprising strictly causal origin PM2.5 state ($\le t_0$), horizon indicators, target-time meteorology ($t_0+h$), meteorology deltas, calendar cyclical features, province encodings, and causal NASA FIRMS hotspot/FRP features (3-day trailing mean proxy for future days $> t_0$).
- **Quantile Grid:** $\mathcal{T} = \{0.05,\; 0.25,\; 0.50,\; 0.75,\; 0.95\}$ supporting:
  - Primary **90% Prediction Interval**: nominal miscoverage $\alpha = 0.10$ ($\alpha_{\text{lo}} = \alpha_{\text{hi}} = 0.05$).
  - Inner **50% Fan Band**: nominal miscoverage $\alpha_{50} = 0.50$ ($\tau \in \{0.25, 0.75\}$).
  - Median centerline: $\tau = 0.50$.

---

## 2. Strict Chronological Split & Zero-Leakage Boundaries

Dataset: `data/processed/openmeteo_firms_merged.csv` (`2023-01-01 00:00` to `2025-12-31 23:00`, 210,432 hourly rows, 0 missing values).

| Partition | Target Timestamp Range ($t_0 + h$) | Valid Origin Range ($t_0$) | Purpose |
|---|---|---|---|
| **Train (2023)** | `2023-01-08 01:00` – `2023-12-31 23:00` | `2023-01-08 00:00` – `2023-12-24 23:00` (`freq="6h"`) | Fit quantile models $\hat{f}_b^{(\mathcal{T})}$ (and ablation point models for `M0`/`M1`) plus province encodings. Internal early-stopping sub-split stays strictly inside 2023 (e.g., `2023-01..2023-10` fit / `2023-11..2023-12` early-stop, or 2023-only blocked CV). |
| **Calibration (2024)** | `2024-01-01 01:00` – `2024-12-31 23:00` | `2024-01-01 00:00` – `2024-12-24 00:00` (`freq="D"`, 359 origins × 8 = 2,872 traj) | 100% out-of-sample full-year calibration covering both burning (`2024-H1`) and clean (`2024-H2`) seasons: fit CQR score distributions, volatility parameters $(\lambda_b, \bar{v}_{p,b}^{\text{cal}})$, and select ACI step size $\gamma_b$. |
| **Online Test (2025)** | `2025-01-01 01:00` – `2025-12-31 23:00` | `2025-01-01 00:00` – `2025-12-24 00:00` (`freq="D"`, 358 origins × 8 = 2,864 traj) | Held-out online evaluation of `M0`–`M4` (matching Phase 2 `evaluate.py` grid exactly). No hyperparameter tuning or model refitting touches 2025. |

> **Leakage Safeguard for Production vs. Offline Ablation:**
> - In **Production (`artifacts/models/`)**, the 5 Phase 2 point models (`xgb_{bucket}.ubj`, converted losslessly from `.json`) preserve exact `Predicted_PM25` and `TreeSHAP` outputs, while the 5 Multi-Quantile models (`xgb_q_{bucket}.ubj`) are trained strictly on `Train 2023` and calibrated on `Cal 2024` (zero in-sample calibration leakage). Following Decision D6 (`PROGRESS.md`), production `train_quantile.py` defaults to `PROVINCE_MEAN_MAP` (`app/config.py`) so `app/predict.py` builds a single shared feature matrix `X` across point and quantile boosters; strict 2023-only target encoding (`province_mean_map_2023`) is enforced during offline ablation.
> - In **Offline Ablation (`M0`–`M4`)**, the point models used by `M0` (Gaussian) and `M1` (Split Conformal) and the quantile models used by `M2`–`M4` are all trained strictly on `Train 2023` using `province_mean_map_2023` so `Cal 2024` is 100% out-of-sample for every benchmarked method.
> - **Observed-Meteorology ("Perfect-Prog") Boundary:** Historical `data/processed/openmeteo_firms_merged.csv` contains realized hourly Open-Meteo meteorology rather than archived NWP forecasts; therefore offline 2025 ablation (`M0`–`M4`) evaluates forecasting under observed target-time meteorology ("perfect-prog"), whereas live operational inference (`app/predict.py`) consumes live Open-Meteo NWP forecasts and is audited separately via `predictions/model_metrics.csv`. Future-day FIRMS features strictly use the causal 3-day trailing mean proxy in both offline and live modes.

---

## 3. Multi-Horizon Asymmetric CQR

### 3.1 Multi-Quantile Residual XGBoost
For each horizon bucket $b \in \mathcal{B}$, train one vector-output `XGBRegressor` using native multi-quantile pinball loss (`objective="reg:quantileerror"`, `quantile_alpha=[0.05, 0.25, 0.50, 0.75, 0.95]`, `tree_method="hist"`):
$$\mathcal{L}(\theta_b) = \sum_{i \in \mathcal{D}_{\text{train}}^{(b)}} \sum_{\tau \in \mathcal{T}} \rho_\tau\!\left(R_i - \hat{r}_{b,\tau}(x_i; \theta_b)\right), \qquad \rho_\tau(u) = u\left(\tau - \mathbf{1}\{u < 0\}\right)$$

### 3.2 Reconstruction, Non-Negativity & Quantile Rearrangement
Given raw residual predictions $\hat{r}_{b,\tau}(x_{p,t_0,h})$, reconstruct raw PM2.5 quantiles:
$$\tilde{q}_\tau(x) = \max\!\left(0,\; \hat{B}_{p,t_0,h} + \hat{r}_{b,\tau}(x)\right), \qquad \tau \in \mathcal{T}$$
Apply pointwise **Quantile Rearrangement** (Chernozhukov et al., 2010) by sorting the 5 predicted quantiles in ascending order:
$$\left(\hat{q}_{0.05},\; \hat{q}_{0.25},\; \hat{q}_{0.50},\; \hat{q}_{0.75},\; \hat{q}_{0.95}\right) = \operatorname{sort}\!\left(\tilde{q}_{0.05},\; \tilde{q}_{0.25},\; \tilde{q}_{0.50},\; \tilde{q}_{0.75},\; \tilde{q}_{0.95}\right)$$
This guarantees $0 \le \hat{q}_{0.05} \le \hat{q}_{0.25} \le \hat{q}_{0.50} \le \hat{q}_{0.75} \le \hat{q}_{0.95}$ before conformal calibration.

### 3.3 Locally-Normalized Asymmetric Nonconformity Scores
PM2.5 error distributions are strongly right-skewed during burning-season haze spikes. We therefore use **separate lower and upper nonconformity scores** (Romano et al., 2019; Sesia & Candès, 2020) normalized by a strictly causal local volatility scale $\hat{\sigma}_{p,t_0,b} > 0$ (defined in Section 4):

For the **90% primary interval** ($\alpha = 0.10$, $\alpha_{\text{lo}} = \alpha_{\text{hi}} = 0.05$):
$$s_{i,\text{lo}}^{(b,90)} = \frac{\hat{q}_{0.05}(x_i) - y_i}{\hat{\sigma}_i}, \qquad s_{i,\text{hi}}^{(b,90)} = \frac{y_i - \hat{q}_{0.95}(x_i)}{\hat{\sigma}_i}$$
For the **50% inner band** ($\alpha_{50} = 0.50$, $\alpha_{50,\text{lo}} = \alpha_{50,\text{hi}} = 0.25$):
$$s_{i,\text{lo}}^{(b,50)} = \frac{\hat{q}_{0.25}(x_i) - y_i}{\hat{\sigma}_i}, \qquad s_{i,\text{hi}}^{(b,50)} = \frac{y_i - \hat{q}_{0.75}(x_i)}{\hat{\sigma}_i}$$

On calibration set $\mathcal{D}_{\text{cal}}^{(b)}$ of size $n_b$, define the finite-sample empirical quantile operator for miscoverage level $\beta \in (0, 1)$:
$$\hat{Q}\!\left(\{s_i\}_{i=1}^{n_b};\; 1 - \beta\right) = s_{\left(\min\left(n_b,\;\max\left(1,\;\lceil (n_b + 1)(1 - \beta) \rceil\right)\right)\right)}$$
where $s_{(1)} \le \dots \le s_{(n_b)}$ are the sorted calibration scores.

> **Tail Safety (No Infinite Intervals):** When adaptive $\beta_t \le \frac{1}{n_b + 1}$ (or $\beta_t \le \alpha_{\min}$), $\hat{Q}$ applies a bounded linear tail cushion rather than diverging to $\pm\infty$: when $s_{(n_b)} > 0$, it scales smoothly up to $1.10\,s_{(n_b)}$ (i.e., `tail_cushion_cap = 1.10` in `src/modeling/conformal.py`, strictly within the $\le 1.25\,s_{(n_b)}$ design ceiling); when $s_{(n_b)} \le 0$ (all calibration residuals lie inside the raw quantile), it adds an additive safety margin up to $0.10 \cdot \max(|s_{(n_b)}|,\; 1.0)$ so the tail cushion still expands conservatively under extreme miscoverage.

### 3.4 Conformal Interval Construction & Monotonic Nesting
Given current side miscoverage targets $(\alpha_{p,b,\text{lo}}^{(t_0)},\; \alpha_{p,b,\text{hi}}^{(t_0)})$ and scale $\hat{\sigma}_{p,t_0,b}$:

1. **Median Centerline:**
   $$\text{p50} = \hat{q}_{0.50}$$
2. **90% Primary Interval:**
   $$L_{90}^{\text{raw}} = \hat{q}_{0.05} - \hat{\sigma}_{p,t_0,b}\,\hat{Q}\!\left(\mathcal{S}_{\text{lo}}^{(b,90)};\; 1 - \alpha_{p,b,\text{lo}}^{(t_0)}\right)$$
   $$U_{90}^{\text{raw}} = \hat{q}_{0.95} + \hat{\sigma}_{p,t_0,b}\,\hat{Q}\!\left(\mathcal{S}_{\text{hi}}^{(b,90)};\; 1 - \alpha_{p,b,\text{hi}}^{(t_0)}\right)$$
   $$\text{ci90\_lower} = \min\!\left(\text{p50},\; \max(0,\; L_{90}^{\text{raw}})\right), \qquad \text{ci90\_upper} = \max\!\left(\text{p50},\; U_{90}^{\text{raw}}\right)$$
3. **50% Inner Band (Nested within 90% Band):**
   Let $\beta_{50,\text{lo}}^{(t_0)} = \operatorname{clip}\!\left(0.25 \cdot \frac{\alpha_{p,b,\text{lo}}^{(t_0)}}{0.05},\; 0.05,\; 0.45\right)$ and $\beta_{50,\text{hi}}^{(t_0)} = \operatorname{clip}\!\left(0.25 \cdot \frac{\alpha_{p,b,\text{hi}}^{(t_0)}}{0.05},\; 0.05,\; 0.45\right)$ (for Static CQR `M2`, $\beta_{50,\text{lo}} = \beta_{50,\text{hi}} = 0.25$). Compute:
   $$L_{50}^{\text{raw}} = \hat{q}_{0.25} - \hat{\sigma}_{p,t_0,b}\,\hat{Q}\!\left(\mathcal{S}_{\text{lo}}^{(b,50)};\; 1 - \beta_{50,\text{lo}}^{(t_0)}\right)$$
   $$U_{50}^{\text{raw}} = \hat{q}_{0.75} + \hat{\sigma}_{p,t_0,b}\,\hat{Q}\!\left(\mathcal{S}_{\text{hi}}^{(b,50)};\; 1 - \beta_{50,\text{hi}}^{(t_0)}\right)$$
   Enforce strict nested monotonicity:
   $$\text{ci50\_lower} = \operatorname{clip}\!\left(L_{50}^{\text{raw}},\; \text{ci90\_lower},\; \text{p50}\right), \qquad \text{ci50\_upper} = \operatorname{clip}\!\left(U_{50}^{\text{raw}},\; \text{p50},\; \text{ci90\_upper}\right)$$

**Invariant Guaranteed for Every Row:**
$$0 \le \text{ci90\_lower} \le \text{ci50\_lower} \le \text{p50} \le \text{ci50\_upper} \le \text{ci90\_upper}$$

---

## 4. Hotspot-Weighted Local Volatility Scaling ($\hat{\sigma}_{p,t_0,b}$)

To capture heteroscedasticity across calm monsoon months vs. intense burning-season smoke plumes without leaking future data, define $\hat{\sigma}_{p,t_0,b}$ using strictly causal ($\le t_0$) quantities:

1. **Causal Local Residual Volatility $\hat{v}_{p,t_0,b}$:**
   Maintain an exponentially weighted moving average (EWMA) of **matured** absolute median forecast errors for province $p$ and bucket $b$:
   $$\hat{v}_{p,b}^{(t)} = (1 - \eta)\,\hat{v}_{p,b}^{(t-1)} + \eta\,\overline{|Y_{p,\tau} - \hat{q}_{0.50}|}_{\text{matured at } t}, \qquad \eta \in (0, 1)\; (\text{default } \eta = 0.15)$$
   Initialized at Calibration 2024 baseline residual MAE $\bar{v}_{p,b}^{\text{cal}} = \operatorname{mean}_{\mathcal{D}_{\text{cal}}^{(p,b)}} |Y - \hat{q}_{0.50}|$.
   Relative volatility ratio:
   $$r_{p,t_0,b}^{\text{vol}} = \frac{\max(\hat{v}_{p,t_0,b},\; \epsilon_v)}{\max(\bar{v}_{p,b}^{\text{cal}},\; \epsilon_v)}, \qquad \epsilon_v = 1.0\;\mu\text{g/m}^3$$

2. **Causal NASA FIRMS Hotspot Intensity $H_{p,t_0}$:**
   Using strictly observed 72h trailing fire activity ending at $t_0$ (`origin_hotspot_roll_sum_72h`, `origin_frp_roll_sum_72h`):
   $$H_{p,t_0} = \frac{1}{2}\left(\frac{\log(1 + \text{HS}_{72\text{h},p,t_0})}{s_{\text{HS}}^{\text{cal}}} + \frac{\log(1 + \text{FRP}_{72\text{h},p,t_0})}{s_{\text{FRP}}^{\text{cal}}}\right)$$
   where $s_{\text{HS}}^{\text{cal}}, s_{\text{FRP}}^{\text{cal}}$ are the positive 90th-percentile log-fire scales computed strictly on `Cal 2024` (clipped to $[0, 2.0]$). When no hotspots occur ($H_{p,t_0} = 0$), the fire multiplier is identically $1$.

3. **Combined Volatility Multiplier:**
   $$\hat{\sigma}_{p,t_0,b} = \operatorname{clip}\!\left(\left(w_v\, r_{p,t_0,b}^{\text{vol}} + (1 - w_v)\right)\cdot \left(1 + \lambda_b\, H_{p,t_0}\right),\; \sigma_{\min},\; \sigma_{\max}\right)$$
   with $w_v \in [0, 1]$ (default $0.5$) and $(\lambda_b, \gamma_b)$ jointly grid-searched strictly on `Cal 2024` via 4-fold Quarterly Out-of-Fold Blocked Temporal CV (7-day purge gap, Decision D7) minimizing the penalized calibration objective:
   $$J(\lambda_b, \gamma_b) = \text{Winkler}_{90}^{\text{OOF}} + 50.0 \cdot \left|\text{PICP}_{90}^{\text{OOF}} - 0.90\right|$$
   with scale bounds $[\sigma_{\min}, \sigma_{\max}] = [0.5, 3.0]$.
   - For `M2` and `M3`, set $\hat{\sigma}_{p,t_0,b} \equiv 1.0$.

---

## 5. Delayed-Feedback Adaptive Conformal Inference (ACI)

### 5.1 State Granularity
We maintain **40 independent ACI states** — one per `(province, horizon_bucket)` pair $(p, b) \in \mathcal{P} \times \mathcal{B}$:
$$\mathcal{S}_{p,b}^{(t)} = \left(\alpha_{p,b,\text{lo}}^{(t)},\; \alpha_{p,b,\text{hi}}^{(t)},\; \hat{v}_{p,b}^{(t)},\; t_{\text{last\_matured}}^{(p,b)}\right)$$
Initialized at $t = 0$: $\alpha_{p,b,\text{lo}}^{(0)} = \alpha_{p,b,\text{hi}}^{(0)} = \frac{\alpha}{2} = 0.05$, $\hat{v}_{p,b}^{(0)} = \bar{v}_{p,b}^{\text{cal}}$.

### 5.2 Strict Maturity Condition (Zero Future Leakage)
At current timestamp $t_0$, let $\mathcal{M}_{p,b}(t_0)$ be the set of previously unconsumed forecast records $(t_{\text{orig}}, h)$ for province $p$ and bucket $b$ whose target time has **matured** and has an observed actual $Y_{p, t_{\text{orig}}+h}$:
$$\mathcal{M}_{p,b}(t_0) = \left\{(t_{\text{orig}}, h) : b(h) = b,\; t_{\text{last\_matured}}^{(p,b)} < t_{\text{orig}} + h \le t_0,\; Y_{p, t_{\text{orig}}+h} \text{ observed}\right\}$$
- **Delay Structure:** A `h1_6` forecast matures within 1–6 hours; a `h73_168` forecast matures 3–7 days later. Thus at origin $t_0$, ACI updates strictly rely on matured errors $\text{err}_{t-h}^{(h)}$ and NEVER use any observation with timestamp $> t_0$.

### 5.3 Asymmetric Delayed-Feedback Update Rule
Because hourly forecasts within the same origin and horizon bucket are temporally correlated — and because a daily `06:23 ICT` operational run can simultaneously mature horizons spanning two calendar dates (e.g., `h=12` at Day $D$ `17:00` and `h=24` at Day $D+1$ `05:00` inside `h7_24`) — we group newly matured records into **24-hour evaluation cycles anchored backwards from `now_ts`** (`_eval_cycle = floor((now_ts - target_datetime) / 24h)`, processed oldest cycle first) before taking one ACI gradient step per cycle. This guarantees at most one ACI step per `(province, bucket)` on a regular daily run while still applying sequential daily catch-up steps cleanly after multi-day outages:
$$\overline{\text{err}}_{p,b,\text{lo}} = \frac{1}{|\mathcal{M}_{p,b}(t_0)|} \sum_{(t_{\text{orig}}, h) \in \mathcal{M}_{p,b}(t_0)} \mathbf{1}\!\left\{Y_{p, t_{\text{orig}}+h} < \text{ci90\_lower}_{p, t_{\text{orig}}, h}\right\}$$
$$\overline{\text{err}}_{p,b,\text{hi}} = \frac{1}{|\mathcal{M}_{p,b}(t_0)|} \sum_{(t_{\text{orig}}, h) \in \mathcal{M}_{p,b}(t_0)} \mathbf{1}\!\left\{Y_{p, t_{\text{orig}}+h} > \text{ci90\_upper}_{p, t_{\text{orig}}, h}\right\}$$
Update both tails independently (asymmetric ACI):
$$\alpha_{p,b,\text{lo}}^{(t+1)} = \operatorname{clip}\!\left(\alpha_{p,b,\text{lo}}^{(t)} + \gamma_b \left(\frac{\alpha}{2} - \overline{\text{err}}_{p,b,\text{lo}}\right),\; \alpha_{\min},\; \alpha_{\max}\right)$$
$$\alpha_{p,b,\text{hi}}^{(t+1)} = \operatorname{clip}\!\left(\alpha_{p,b,\text{hi}}^{(t)} + \gamma_b \left(\frac{\alpha}{2} - \overline{\text{err}}_{p,b,\text{hi}}\right),\; \alpha_{\min},\; \alpha_{\max}\right)$$
- **Step Size $\gamma_b$:** Grid-searched strictly on `Cal 2024` (e.g., $\gamma \in \{0.005, 0.01, 0.02, 0.03, 0.05\}$; note longer buckets `h49_72`/`h73_168` have higher feedback delay $h$ and typically prefer smaller $\gamma_b$ to avoid delayed oscillation).
- **Safe Bounds:** $\alpha_{\min} = 0.0025$, $\alpha_{\max} = 0.25$ per side (ensuring non-degenerate upper/lower bands).
- **Idempotency:** Recording `last_matured_target_datetime` (or tracking consumed `(origin_datetime, target_datetime)` keys) ensures re-running `app/evaluate_daily.py` on the same day NEVER double-updates $\alpha_{p,b}^{(t)}$.

---

## 6. Ablation Models (`M0`–`M4`)

All 5 models are evaluated on the exact same **Online Test 2025** grid (358 daily origins × 8 provinces × 168h = 481,152 forecast points) using strictly out-of-sample **Cal 2024** calibration:

| ID | Method | Base Estimator (Train 2023) | Interval Construction | Volatility $\hat{\sigma}$ | Online ACI |
|---|---|---|---|---|---|
| **`M0`** | Parametric Gaussian | Point XGBoost (`reg:absoluteerror`) | $[\max(0, \hat{y} - z_{0.95}\hat{s}_b),\; \hat{y} + z_{0.95}\hat{s}_b]$, $\hat{s}_b = \operatorname{std}_{\text{Cal}}(y - \hat{y})$ | Constant $\hat{s}_b$ | No |
| **`M1`** | Homoscedastic Split Conformal | Point XGBoost (`reg:absoluteerror`) | $\hat{y} \pm \hat{Q}_{1-\alpha}(|y - \hat{y}|_{\text{Cal}, b})$, clipped $\ge 0$ | $1$ | No |
| **`M2`** | Static Asymmetric CQR | Multi-Quantile XGBoost (`reg:quantileerror`) | Asymmetric CQR with rearranged quantiles, fixed $\alpha_{\text{lo}}=\alpha_{\text{hi}}=0.05$ | $1$ | No |
| **`M3`** | Asymmetric CQR + Delayed ACI | Multi-Quantile XGBoost (`reg:quantileerror`) | Asymmetric CQR + online $\alpha_{p,b,\text{lo/hi}}^{(t)}$ (matured errors only) | $1$ | **Yes** |
| **`M4`** | **Proposed (CQR + Delayed ACI + Hotspot Volatility)** | Multi-Quantile XGBoost (`reg:quantileerror`) | Asymmetric CQR + online $\alpha_{p,b,\text{lo/hi}}^{(t)}$ + causal $\hat{\sigma}_{p,t_0,b}$ | **Causal Vol + FIRMS** | **Yes** |

---

## 7. Evaluation Metrics, Regime Stratification & Hypothesis Tests

### 7.1 Probabilistic Metrics
For prediction interval $[L_i, U_i]$ at nominal level $1-\alpha$ (evaluated for both 90% and 50% bands):
- **Coverage (PICP):**
  $$\text{PICP}_{1-\alpha} = \frac{1}{N}\sum_{i=1}^N \mathbf{1}\{L_i \le y_i \le U_i\}, \qquad \text{CovErr} = |\text{PICP}_{1-\alpha} - (1 - \alpha)|$$
- **Tail Miscoverage Balance:** Lower miss rate $\frac{1}{N}\sum \mathbf{1}\{y_i < L_i\}$ vs. Upper miss rate $\frac{1}{N}\sum \mathbf{1}\{y_i > U_i\}$ (ideal: $\alpha/2 = 5\%$ each for 90% PI; upper misses are safety-critical in PM2.5).
- **Mean Interval Width (MPIW):**
  $$\text{MPIW}_{1-\alpha} = \frac{1}{N}\sum_{i=1}^N (U_i - L_i)$$
- **Winkler Interval Score** (lower is better; jointly rewards sharpness and penalizes miscoverage):
  $$S_\alpha(L_i, U_i; y_i) = (U_i - L_i) + \frac{2}{\alpha}(L_i - y_i)_+ + \frac{2}{\alpha}(y_i - U_i)_+$$
- **Average Pinball Loss** across $\mathcal{T} = \{0.05, 0.25, 0.50, 0.75, 0.95\}$:
  $$\overline{\text{Pinball}} = \frac{1}{N|\mathcal{T}|}\sum_{i=1}^N\sum_{\tau \in \mathcal{T}} \rho_\tau(y_i - \hat{q}_{\tau,i}^{\text{cal}})$$

### 7.2 Regime & Seasonal Stratification
Every metric is reported:
1. **Overall** & **per Horizon Bucket** (`h1_6`, `h7_24`, `h25_48`, `h49_72`, `h73_168`) + Day 1 / Day 3 / Day 7 summary.
2. **By Thailand PM2.5 Health Regimes (True $y_i$):**
   - **Normal:** $y_i < 37.5$ µg/m³
   - **Moderate / Orange (เริ่มมีผลกระทบ):** $37.5 \le y_i \le 75.0$ µg/m³
   - **Unhealthy / Red (มีผลต่อสุขภาพ):** $y_i > 75.0$ µg/m³
3. **By Season:** Burning Season (`Jan–Apr 2025`) vs. Non-Burning Season (`May–Dec 2025`).

### 7.3 Statistical Significance Testing
- **Paired Wilcoxon Signed-Rank Test** (`scipy.stats.wilcoxon`):
  - Unit of observation: daily origin mean Winkler Score $\bar{S}_{d}^{(m)}$ ($d = 1, \dots, 358$ daily origins in 2025) to reduce hourly autocorrelation inflation.
  - Pairwise tests comparing **`M4` vs. `M0`, `M1`, `M2`, `M3`** overall and per horizon bucket, with **Holm–Bonferroni** multiple-testing adjustment ($\alpha_{\text{sig}} = 0.05$) and reporting median paired difference + rank-biserial effect size.

### 7.4 Cost-Sensitive Alerting Evaluation
Evaluate binary exceedance warnings at $T \in \{37.5,\; 75.0\}$ µg/m³ over 24h-ahead province peaks using expected decision cost:
$$\text{Cost}(C_{\text{FN}}, C_{\text{FP}}) = \frac{1}{N_{\text{events}}}\left(C_{\text{FN}} \cdot \text{FN} + C_{\text{FP}} \cdot \text{FP}\right)$$
across asymmetric public-health cost ratios $\kappa = C_{\text{FN}} / C_{\text{FP}} \in \{1, 2, 5, 10\}$ (reflecting that missing a hazardous haze spike is much costlier than a precautionary warning), comparing Point-only (`Predicted_PM25 >= T`) vs. Median (`p50 >= T`) vs. Conformal Upper (`ci90_upper >= T`).

---

## 8. Risk-Based Alerting & Display-Only Exceedance Probability (`app/notify.py`)

For each province $p$, take the next-24h forecast window $(t_{\text{now}},\; t_{\text{now}} + 24\text{h}]$ and evaluate the worst-case (maximum) `p50` and `ci90_upper` (or hour-by-hour peak severity):

### 8.1 Two-Tier Trigger Logic (Primary Triggers)
Evaluate thresholds $T_{\text{orange}} = 37.5$ µg/m³ and $T_{\text{red}} = 75.0$ µg/m³ in strict descending priority:

| Priority | Alert Tier | Condition (24h Window Peak) | Badge / Action |
|---:|---|---|---|
| 1 | **Confirmed Red (`CONFIRMED_RED`)** | $\max(\text{p50}) \ge 75.0$ | 🔴 แจ้งเตือนยืนยันระดับอันตราย ($\ge 75.0$) |
| 2 | **Watch Red (`WATCH_RED`)** | $\max(\text{p50}) < 75.0 \;\land\; \max(\text{ci90\_upper}) \ge 75.0$ | ⚠️🔴 เฝ้าระวังความเสี่ยงแตะระดับอันตราย ($\ge 75.0$) |
| 3 | **Confirmed Orange (`CONFIRMED_ORANGE`)** | $\max(\text{p50}) \ge 37.5$ | 🟠 แจ้งเตือนยืนยันเริ่มมีผลกระทบ ($\ge 37.5$) |
| 4 | **Watch Orange (`WATCH_ORANGE`)** | $\max(\text{p50}) < 37.5 \;\land\; \max(\text{ci90\_upper}) \ge 37.5$ | ⚠️🟠 เฝ้าระวังความเสี่ยงเกินเกณฑ์มาตรฐาน ($\ge 37.5$) |
| 5 | **Normal (`NORMAL`)** | $\max(\text{ci90\_upper}) < 37.5$ | 🟢/🟡 เกณฑ์ปกติ (ส่งเฉพาะโหมด `--daily-summary`) |

> **Rule:** `ci90_upper` is strictly the **conformalized, ACI-adapted 90% upper bound** (NEVER raw uncalibrated `q95`).

### 8.2 Display-Only Exceedance Probability $P(\text{PM}_{2.5} > T)$
For display context alongside the alert message (NOT used as a trigger), construct a piecewise-linear CDF $\hat{F}(z)$ through the 5 monotonic calibrated knots:
$$(\tau_k, q_k)_{k=1}^5 = \left\{(0.05, \text{ci90\_lower}),\; (0.25, \text{ci50\_lower}),\; (0.50, \text{p50}),\; (0.75, \text{ci50\_upper}),\; (0.95, \text{ci90\_upper})\right\}$$
For threshold $T \in \{37.5, 75.0\}$:
- If $T < q_1$: report $\hat{P}(Y > T) = 0.95$ (displayed as `>95%`).
- If $T > q_5$: report $\hat{P}(Y > T) = 0.05$ (displayed as `<5%`).
- If $q_k \le T \le q_{k+1}$:
  - If $q_{k+1} > q_k$: linear interpolation $\hat{F}(T) = \tau_k + (\tau_{k+1} - \tau_k)\frac{T - q_k}{q_{k+1} - q_k}$, so $\hat{P}(Y > T) = 1 - \hat{F}(T)$.
  - If $q_{k+1} = q_k$ (tied knots): take the highest $\tau_j$ with $q_j = T$ so $\hat{P}(Y > T) = 1 - \tau_j$.
- Across the 24h window for a province, report the peak hourly $\max_{h \in [1,24]} \hat{P}(Y_{p, t_0+h} > T)$ as informational context.
