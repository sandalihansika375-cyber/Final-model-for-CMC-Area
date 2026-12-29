import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.autograd import grad
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
torch.manual_seed(42)

# ============================================================================
# FIXED CONSTANTS
# ============================================================================
FORECAST_HORIZON = 28                            # 4 weeks ahead
COVID_START = pd.to_datetime('2020-03-20')
COVID_END   = pd.to_datetime('2020-11-23')       # FIXED (was '2020-03-20')


# ============================================================================
# PART 1: DYNAMIC TIME-LAG OPTIMIZER (unchanged)
# ============================================================================
class DynamicLagOptimizer:
    def __init__(self, lag_range=(28, 84), window_size=60, min_lookback=30):
        self.lag_range = lag_range
        self.window_size = window_size
        self.min_lookback = min_lookback

    def calculate_weighted_correlation(self, weather_series, cases_series, lag,
                                       decay_factor=0.95, season_weights=None):
        weather_lagged = weather_series.shift(lag)
        valid_mask = ~(weather_lagged.isna() | cases_series.isna())
        weather_clean = weather_lagged[valid_mask]
        cases_clean = cases_series[valid_mask]
        if len(weather_clean) < 30:
            return 0, 0
        weights = np.exp(decay_factor * np.arange(len(weather_clean)) / len(weather_clean))
        weights = weights / weights.sum()
        if season_weights is not None:
            swa = season_weights[valid_mask]
            if len(swa) == len(weights):
                weights = weights * swa
                weights = weights / weights.sum()
        wmx = np.average(weather_clean, weights=weights)
        wmy = np.average(cases_clean, weights=weights)
        wsx = np.sqrt(np.average((weather_clean - wmx) ** 2, weights=weights))
        wsy = np.sqrt(np.average((cases_clean - wmy) ** 2, weights=weights))
        if wsx == 0 or wsy == 0:
            return 0, 0
        wcov = np.average((weather_clean - wmx) * (cases_clean - wmy), weights=weights)
        corr = wcov / (wsx * wsy)
        conf = min(1.0, len(weather_clean) / 100) * min(1.0, abs(corr) / 0.5)
        return corr, conf

    def detect_seasonal_patterns(self, df, weather_features, date_col='Date'):
        seasonal_patterns = {}
        for feature in weather_features:
            d = df.copy()
            d['Month'] = pd.to_datetime(d[date_col]).dt.month
            monthly = {}
            for month in range(1, 13):
                mm = d['Month'] == month
                if mm.sum() > 10:
                    bl, bc = self.lag_range[0], 0
                    for lag in range(self.lag_range[0], self.lag_range[1] + 1, 7):
                        if lag < len(d):
                            wl = d[feature].shift(lag)
                            v = ~(wl.isna() | d['Daily_Cases'].isna())
                            v = v & mm
                            if v.sum() > 10:
                                c = np.corrcoef(wl[v], d['Daily_Cases'][v])[0, 1]
                                if not np.isnan(c) and abs(c) > abs(bc):
                                    bc, bl = c, lag
                    monthly[month] = {'lag': bl, 'correlation': bc}
            seasonal_patterns[feature] = monthly
        return seasonal_patterns

    def find_optimal_lag_for_day(self, df, feature, current_idx, cases_series,
                                 seasonal_patterns=None, lookback_days=60):
        start_idx = max(0, current_idx - lookback_days)
        if current_idx < self.min_lookback:
            return (self.lag_range[0] + self.lag_range[1]) // 2, 0
        rc = cases_series.iloc[start_idx:current_idx + 1]
        rw = df[feature].iloc[start_idx:current_idx + 1]
        hint = None
        if seasonal_patterns is not None and 'Date' in df.columns:
            m = pd.to_datetime(df['Date'].iloc[current_idx]).month
            hint = seasonal_patterns.get(feature, {}).get(m, {}).get('lag', None)
        candidates = []
        max_lag = min(self.lag_range[1], len(rw) - 1)
        for lag in range(self.lag_range[0], max_lag + 1):
            if lag < len(rw):
                c, conf = self.calculate_weighted_correlation(rw, rc, lag, decay_factor=0.92)
                if not np.isnan(c) and conf > 0.2:
                    candidates.append({'lag': lag, 'correlation': c,
                                       'confidence': conf, 'score': abs(c) * conf})
        if not candidates:
            if hint is not None:
                return hint, 0.5
            return (self.lag_range[0] + self.lag_range[1]) // 2, 0
        best = max(candidates, key=lambda x: x['score'])
        if hint is not None and abs(best['lag'] - hint) <= 14:
            best['score'] *= 1.1
        return best['lag'], best['confidence']

    def optimize_lags_daily(self, df, weather_features):
        print("\n" + "=" * 80)
        print("DAILY OPTIMAL LAG OPTIMIZATION")
        print("=" * 80)
        if 'week_start' in df.columns:
            df['Date'] = pd.to_datetime(df['week_start'])
        elif 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').reset_index(drop=True)

        print("\n1. Detecting seasonal patterns...")
        sp = self.detect_seasonal_patterns(df, weather_features)

        daily_lags = {f: [] for f in weather_features}
        total = len(df)
        step = max(1, total // 20)

        print("\n2. Computing optimal lag for EACH day...")
        for idx in range(total):
            if idx % step == 0 or idx == total - 1:
                print(f"  Progress: {idx / total * 100:.1f}% ({idx + 1}/{total})")
            for f in weather_features:
                lag, conf = self.find_optimal_lag_for_day(
                    df, f, idx, df['Daily_Cases'], sp, lookback_days=60)
                daily_lags[f].append({
                    'date': df['Date'].iloc[idx], 'day_index': idx,
                    'lag_days': lag, 'lag_weeks': lag / 7, 'confidence': conf
                })

        daily_lag_dfs = {}
        for f in weather_features:
            ldf = pd.DataFrame(daily_lags[f])
            if len(ldf) > 0:
                daily_lag_dfs[f] = ldf.set_index('date')['lag_days']

        print("\n3. Daily lag variability:")
        for f in weather_features:
            lags = [x['lag_days'] for x in daily_lags[f]]
            if lags:
                print(f"  {f}: mean={np.mean(lags):.1f}d, std={np.std(lags):.1f}d, "
                      f"range={min(lags)}-{max(lags)}d")
        return daily_lag_dfs, daily_lags, sp


# ============================================================================
# PART 2: ADAPTIVE LAG FEATURE CREATOR (modified for 28-day horizon shift)
# ============================================================================
class AdaptiveLagFeatureCreator:
    def __init__(self, daily_lags):
        self.daily_lags = daily_lags

    def create_daily_optimal_lag_features(self, df, weather_features,
                                          horizon=FORECAST_HORIZON):
        print("\n" + "=" * 80)
        print(f"CREATING DAILY OPTIMAL LAG FEATURES (horizon={horizon} days)")
        print("=" * 80)
        print(f"Weather lookup at (i + {horizon} - lag_i); since lag ≥ 28, this ≤ i "
              "→ observable at origin.")

        df = df.copy()
        lag_features = []
        lag_info = []
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.set_index('Date')

        for f in weather_features:
            dl = self.daily_lags[f]
            aligned = dl.reindex(df.index)
            aligned = aligned.fillna(dl.iloc[0] if len(dl) > 0 else 56)
            col = f'{f}_optimal_daily_lag'
            df[col] = np.nan
            ok = 0
            for idx in range(len(df)):
                lag = int(aligned.iloc[idx])
                lookup = idx + horizon - lag          # <<< HORIZON SHIFT
                if lookup >= 0:
                    df.loc[df.index[idx], col] = df[f].iloc[lookup]
                    ok += 1
            lag_features.append(col)
            lag_info.append({
                'feature': f, 'mean_lag': aligned.mean(), 'std_lag': aligned.std(),
                'lag_range': (aligned.min(), aligned.max()),
                'successful_lags_pct': ok / len(df) * 100
            })
            print(f"  {f}: {col}, mean={aligned.mean():.1f}d, applied={ok}/{len(df)}")

        print("  Fixed-lag comparison columns:")
        fixed_lags = {}
        for f in weather_features:
            ls = self.daily_lags[f]
            ml = int(ls.mean()) if len(ls) > 0 else 56
            fixed_lags[f] = ml
            col = f'{f}_fixed_lag_{ml}'
            df[col] = df[f].shift(ml - horizon)       # <<< also horizon-shifted
            print(f"    {f}: fixed lag={ml}d")

        df = df.reset_index()
        return df, lag_features, lag_info, fixed_lags


# ============================================================================
# PART 3: MODEL & PHYSICS LOSS (unchanged)
# ============================================================================
class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.scale = hidden_dim ** 0.5

    def forward(self, x):
        Q, K, V = self.query(x), self.key(x), self.value(x)
        attn = torch.softmax(torch.matmul(Q, K.transpose(-2, -1)) / self.scale, dim=-1)
        return torch.matmul(attn, V)


class DenguePINNWithAdaptiveLags(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_layers=5, dropout_rate=0.2):
        super().__init__()
        self.input_norm = nn.BatchNorm1d(input_dim)
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout_rate))
        self.temporal_attention = TemporalAttention(hidden_dim)
        self.res_blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim),
                          nn.GELU(), nn.Dropout(dropout_rate))
            for _ in range(num_layers)])
        self.infected_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(),
            nn.Dropout(dropout_rate), nn.Linear(hidden_dim // 2, 1))
        self.recovered_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(),
            nn.Dropout(dropout_rate), nn.Linear(hidden_dim // 2, 1))
        self.vector_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(),
            nn.Dropout(dropout_rate), nn.Linear(hidden_dim // 2, 1), nn.Softplus())

    def forward(self, x, return_all=False):
        x = self.input_norm(x)
        h = self.feature_extractor(x)
        h = self.temporal_attention(h.unsqueeze(1)).squeeze(1)
        for rb in self.res_blocks:
            h = h + rb(h)
        I = torch.sigmoid(self.infected_head(h))
        R = torch.sigmoid(self.recovered_head(h))
        n = torch.nn.functional.softplus(self.vector_head(h)) + 1e-6
        total = I + R
        if total.max() > 1:
            I = I / (total + 1e-6)
            R = R / (total + 1e-6)
        return (I, R, n) if return_all else I


class AdaptivePhysicsLoss:
    def __init__(self):
        self.beta_h_base = 0.75
        self.gamma_h = 1 / 14
        self.mu_h = 1 / (75 * 365)
        self.beta_v_base = 0.375
        self.mu_v = 1 / 4
        self.physics_weight = 0.01

    def compute_beta_v_time_varying(self, t_days):
        period_days = 26 * 7
        return 0.029352 * (1 + 0.963436 * torch.abs(
            torch.cos(np.pi * t_days / period_days)))

    def compute_combined_loss(self, model, t, features, cases,
                              time_varying_lags=None, enable_physics=True, epoch=0):
        inputs = torch.cat([t, features], dim=1)
        pred = model(inputs, return_all=False)
        loss_data = nn.MSELoss()(pred, cases)
        if not enable_physics:
            return loss_data, loss_data, torch.tensor(0.0)

        self.physics_weight = min(0.5, 0.001 * epoch)
        t_phys = t.clone().detach().requires_grad_(True)
        inputs_phys = torch.cat([t_phys, features], dim=1)
        I, R, n = model(inputs_phys, return_all=True)
        dI_dt = grad(I.sum(), t_phys, create_graph=True)[0]
        dR_dt = grad(R.sum(), t_phys, create_graph=True)[0]
        I = I.clamp(1e-6, 1 - 1e-6)
        R = R.clamp(1e-6, 1 - 1e-6)
        n = n.clamp(1e-6)
        beta = self.beta_v_base / self.mu_v
        t_days = t_phys * 365
        beta_v_t = self.compute_beta_v_time_varying(t_days)
        transmission = (beta * I) / (beta * I + 1.0)
        S = (1 - I - R).clamp(min=1e-6, max=1)
        infection_rate = beta_v_t * n * transmission * S
        resI = dI_dt - (infection_rate - (self.mu_h + self.gamma_h) * I)
        resR = dR_dt - (self.gamma_h * I - self.mu_h * R)
        huber = nn.HuberLoss(delta=0.1)
        loss_physics = huber(resI, torch.zeros_like(resI)) + \
                       huber(resR, torch.zeros_like(resR))
        return loss_data + self.physics_weight * loss_physics, loss_data, loss_physics


# ============================================================================
# PART 4: DATA PREP (with 28-day horizon)
# ============================================================================
def prepare_data(df, lag_range=(28, 84), horizon=FORECAST_HORIZON):
    print("=" * 80)
    print(f"DATA PREPARATION FOR {horizon}-DAY-AHEAD FORECAST")
    print("=" * 80)
    if 'week_start' in df.columns:
        df['Date'] = pd.to_datetime(df['week_start'])
    elif 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
    else:
        raise KeyError("No date column found")
    if 'dengue_cases' in df.columns and 'Daily_Cases' not in df.columns:
        df['Daily_Cases'] = df['dengue_cases']

    df = df.sort_values('Date').reset_index(drop=True)
    df['Days'] = (df['Date'] - df['Date'].min()).dt.days
    df['Month'] = df['Date'].dt.month
    df['Month_Sin'] = np.sin(2 * np.pi * df['Month'] / 12)
    df['Month_Cos'] = np.cos(2 * np.pi * df['Month'] / 12)
    df['Day_of_Year'] = df['Date'].dt.dayofyear
    df['Day_Sin'] = np.sin(2 * np.pi * df['Day_of_Year'] / 365)
    df['Day_Cos'] = np.cos(2 * np.pi * df['Day_of_Year'] / 365)
    df['Week'] = df['Date'].dt.isocalendar().week
    df['Week_Sin'] = np.sin(2 * np.pi * df['Week'] / 52)
    df['Week_Cos'] = np.cos(2 * np.pi * df['Week'] / 52)
    df['Year'] = df['Date'].dt.year
    df['Week_Of_Year'] = df['Date'].dt.isocalendar().week

    weather_features = ['Temperature', 'Humidity', 'Rainfall']

    opt = DynamicLagOptimizer(lag_range=lag_range, min_lookback=30)
    daily_lags, lag_history, seasonal_patterns = opt.optimize_lags_daily(
        df, weather_features)

    creator = AdaptiveLagFeatureCreator(daily_lags)
    df, lag_features, lag_info, fixed_lags = creator.create_daily_optimal_lag_features(
        df, weather_features, horizon=horizon)

    print("\nAdding rolling averages...")
    for w in [7, 14, 21, 28]:
        df[f'Rainfall_rolling_{w}'] = df['Rainfall'].rolling(w, min_periods=1).mean()
        df[f'Temp_rolling_{w}'] = df['Temperature'].rolling(w, min_periods=1).mean()
        df[f'Humidity_rolling_{w}'] = df['Humidity'].rolling(w, min_periods=1).mean()

    df['Temp_Rainfall'] = df['Temperature'] * df['Rainfall']
    df['Temp_Humidity'] = df['Temperature'] * df['Humidity']
    df['Rainfall_Humidity'] = df['Rainfall'] * df['Humidity']

    print("Adding case history features...")
    for lag in [7, 14, 21, 28]:
        df[f'Cases_lag{lag}'] = df['Daily_Cases'].shift(lag)
    for w in [7, 14, 21]:
        df[f'Cases_rolling_{w}'] = df['Daily_Cases'].rolling(w, min_periods=1).mean()

    # ---- 4-WEEK-AHEAD TARGET + date markers ----
    df['Daily_Cases_Future'] = df['Daily_Cases'].shift(-horizon)
    df['Origin_Date'] = df['Date']
    df['Target_Date'] = df['Date'] + pd.Timedelta(days=horizon)
    print(f"Created Daily_Cases_Future = Daily_Cases.shift(-{horizon})")

    init_len = len(df)
    df = df.dropna().reset_index(drop=True)
    print(f"Data shape: {init_len} → {len(df)} (dropped {init_len - len(df)} NaN rows)")

    max_cases = df['Daily_Cases'].max()
    print(f"Max daily cases: {max_cases:.2f}")

    rolling_cols = [c for c in df.columns if 'rolling' in c and 'Cases' not in c]
    case_lag_cols = [c for c in df.columns if 'Cases_lag' in c]
    case_rolling_cols = [c for c in df.columns if 'Cases_rolling' in c]

    weather_cols = (weather_features + lag_features + rolling_cols +
                    ['Month_Sin', 'Month_Cos', 'Week_Sin', 'Week_Cos',
                     'Temp_Rainfall', 'Temp_Humidity', 'Rainfall_Humidity'])

    scaler_w = StandardScaler()
    scaler_t = StandardScaler()
    df_scaled = df.copy()
    df_scaled[weather_cols] = scaler_w.fit_transform(df[weather_cols])
    df_scaled[case_lag_cols] = df[case_lag_cols] / max_cases
    df_scaled[case_rolling_cols] = df[case_rolling_cols] / max_cases
    df_scaled['Daily_Cases_Normalized'] = df['Daily_Cases'] / max_cases
    df_scaled['Daily_Cases_Future_Normalized'] = df['Daily_Cases_Future'] / max_cases
    df_scaled['Days'] = scaler_t.fit_transform(df[['Days']])

    all_feature_cols = weather_cols + case_lag_cols + case_rolling_cols
    print(f"Total features: {len(all_feature_cols)}")
    return (df_scaled, df, scaler_w, scaler_t, all_feature_cols, max_cases,
            daily_lags, lag_history, seasonal_patterns, lag_info, fixed_lags)


# ============================================================================
# PART 5: DATASET & TRAINING (target = future cases)
# ============================================================================
class DengueDataset(torch.utils.data.Dataset):
    def __init__(self, df_scaled, feature_cols):
        self.features = torch.FloatTensor(df_scaled[feature_cols].values)
        self.time = torch.FloatTensor(df_scaled['Days'].values).reshape(-1, 1)
        self.cases = torch.FloatTensor(
            df_scaled['Daily_Cases_Future_Normalized'].values).reshape(-1, 1)

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, idx):
        return self.features[idx], self.time[idx], self.cases[idx]


def train_model(model, train_loader, val_loader, physics_loss,
                num_epochs=800, lr=0.0005, weight_decay=0.001,
                physics_warmup_epochs=80, patience=80):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=50, T_mult=2)
    train_losses, val_losses, data_losses, physics_losses_list = [], [], [], []
    best_val = float('inf')
    pc = 0

    print("\n" + "=" * 90)
    print(f"{'Epoch':<8} {'Data':<14} {'Physics':<14} {'Total':<14} {'Val':<14} {'Status'}")
    print("=" * 90)

    for epoch in range(num_epochs):
        model.train()
        el_d = el_p = el_t = 0
        enable_p = epoch >= physics_warmup_epochs
        for features, time, cases in train_loader:
            optimizer.zero_grad()
            lt, ld, lp = physics_loss.compute_combined_loss(
                model, time, features, cases, enable_physics=enable_p, epoch=epoch)
            lt.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
            el_t += lt.item(); el_d += ld.item()
            if enable_p:
                el_p += lp.item()

        model.eval()
        vl = 0
        with torch.no_grad():
            for features, time, cases in val_loader:
                inputs = torch.cat([time, features], dim=1)
                pred = model(inputs, return_all=False)
                vl += nn.MSELoss()(pred, cases).item()

        ad = el_d / len(train_loader)
        ap = el_p / len(train_loader) if enable_p else 0
        at = el_t / len(train_loader)
        av = vl / len(val_loader)
        train_losses.append(at); val_losses.append(av)
        data_losses.append(ad); physics_losses_list.append(ap)
        scheduler.step()

        status = ""
        if av < best_val:
            best_val = av; pc = 0
            torch.save(model.state_dict(), 'best_dengue_model.pth')
            status = "✓ Best"
        else:
            pc += 1
            if pc >= patience:
                print(f"\nEarly stopping at epoch {epoch + 1}")
                break
            status = f"Pat: {pc}"

        if (epoch + 1) % 50 == 0 or epoch == 0:
            phase = "Physics ON" if enable_p else "Data Only"
            print(f"{epoch + 1:<8} {ad:<14.6f} {ap:<14.6f} {at:<14.6f} {av:<14.6f} "
                  f"{status} ({phase})")

    model.load_state_dict(torch.load('best_dengue_model.pth'))
    print("=" * 90)
    print(f"Best val loss: {best_val:.6f}")
    return train_losses, val_losses, data_losses, physics_losses_list


# ============================================================================
# PART 6: DAILY EVALUATION
# ============================================================================
def evaluate_daily(model, df_scaled, df_original, feature_cols, max_cases,
                   train_size, horizon=FORECAST_HORIZON):
    model.eval()
    ds = DengueDataset(df_scaled, feature_cols)

    all_pred, all_I, all_R, all_n = [], [], [], []
    with torch.no_grad():
        for i in range(len(ds)):
            f, t, _ = ds[i]
            inp = torch.cat([t.unsqueeze(0), f.unsqueeze(0)], dim=1)
            p = model(inp, return_all=False)
            I, R, n = model(inp, return_all=True)
            all_pred.append(p.item())
            all_I.append(I.item()); all_R.append(R.item()); all_n.append(n.item())

    forecasts = np.array(all_pred) * max_cases
    I_arr = np.array(all_I); R_arr = np.array(all_R); n_arr = np.array(all_n)

    origin_dates = pd.to_datetime(df_scaled['Origin_Date'].values)
    target_dates = pd.to_datetime(df_scaled['Target_Date'].values)
    actual_future = df_scaled['Daily_Cases_Future'].values

    daily = pd.DataFrame({
        'Origin_Date': origin_dates,
        'Target_Date': target_dates,
        'Actual_At_Target': actual_future,
        'Forecast': forecasts,
        'I_pred': I_arr,
        'R_pred': R_arr,
        'n_pred': n_arr,
        'Is_Test_Origin': np.arange(len(df_scaled)) >= train_size,
        'Is_COVID_Target': (target_dates >= COVID_START) & (target_dates <= COVID_END),
    })

    train_d = daily[(~daily['Is_Test_Origin']) & (~daily['Is_COVID_Target'])]
    test_d = daily[(daily['Is_Test_Origin']) & (~daily['Is_COVID_Target'])]

    def metrics(actual, pred):
        valid = ~(np.isnan(actual) | np.isnan(pred))
        a, p = actual[valid], pred[valid]
        if len(a) == 0:
            return {'rmse': np.nan, 'mae': np.nan, 'r2': np.nan, 'mape': np.nan, 'n': 0}
        rmse = np.sqrt(mean_squared_error(a, p))
        mae = mean_absolute_error(a, p)
        r2 = r2_score(a, p)
        nz = a > 1
        mape = (np.mean(np.abs((a[nz] - p[nz]) / a[nz])) * 100) if nz.sum() > 0 else np.nan
        return {'rmse': rmse, 'mae': mae, 'r2': r2, 'mape': mape, 'n': len(a)}

    train_m = metrics(train_d['Actual_At_Target'].values, train_d['Forecast'].values)
    test_m = metrics(test_d['Actual_At_Target'].values, test_d['Forecast'].values)

    print("\n" + "=" * 80)
    print(f"DAILY EVALUATION — {horizon}-DAY-AHEAD FORECAST")
    print("=" * 80)
    print(f"COVID excluded from TARGET dates: {COVID_START.date()} → {COVID_END.date()}")
    print(f"\nTRAIN ({train_m['n']} days):")
    print(f"  RMSE: {train_m['rmse']:.2f} | MAE: {train_m['mae']:.2f} | R²: {train_m['r2']:.4f}")
    print(f"\nTEST ({test_m['n']} days, excluding COVID targets):")
    print(f"  RMSE: {test_m['rmse']:.2f} | MAE: {test_m['mae']:.2f} | R²: {test_m['r2']:.4f}")
    if not np.isnan(test_m['mape']):
        print(f"  MAPE: {test_m['mape']:.1f}%")

    return daily, {'train': train_m, 'test': test_m}


# ============================================================================
# PART 7: WEEKLY AGGREGATION (group by TARGET date week)
# ============================================================================
def aggregate_to_weekly(daily_df):
    d = daily_df.copy()
    d['Week_Year'] = d['Target_Date'].dt.isocalendar().year
    d['Week_Num'] = d['Target_Date'].dt.isocalendar().week
    d['Year_Week'] = (d['Week_Year'].astype(str) + '-W' +
                      d['Week_Num'].astype(str).str.zfill(2))

    weekly = d.groupby('Year_Week').agg(
        Week_Start_Date=('Target_Date', 'min'),
        Week_End_Date=('Target_Date', 'max'),
        Weekly_Actual=('Actual_At_Target', 'sum'),
        Weekly_Forecast=('Forecast', 'sum'),
        N_Days=('Actual_At_Target', 'count'),
        All_Test_Origins=('Is_Test_Origin', 'all'),
        Any_Test_Origin=('Is_Test_Origin', 'any'),
    ).reset_index()

    weekly['Is_COVID_Week'] = (
        (weekly['Week_Start_Date'] <= COVID_END) &
        (weekly['Week_End_Date'] >= COVID_START)
    )
    weekly = weekly.sort_values('Week_Start_Date').reset_index(drop=True)
    return weekly


# ============================================================================
# PART 8: WEEKLY EVALUATION + last 4 weeks
# ============================================================================
def evaluate_weekly(weekly):
    def metrics(a, p):
        valid = ~(np.isnan(a) | np.isnan(p))
        a, p = a[valid], p[valid]
        if len(a) == 0:
            return {'rmse': np.nan, 'mae': np.nan, 'r2': np.nan, 'mape': np.nan, 'n': 0}
        rmse = np.sqrt(mean_squared_error(a, p))
        mae = mean_absolute_error(a, p)
        r2 = r2_score(a, p)
        nz = a > 1
        mape = (np.mean(np.abs((a[nz] - p[nz]) / a[nz])) * 100) if nz.sum() > 0 else np.nan
        return {'rmse': rmse, 'mae': mae, 'r2': r2, 'mape': mape, 'n': len(a)}

    train_w = weekly[(~weekly['Any_Test_Origin']) & (~weekly['Is_COVID_Week'])]
    test_w = weekly[(weekly['Any_Test_Origin']) & (~weekly['Is_COVID_Week'])]

    train_m = metrics(train_w['Weekly_Actual'].values, train_w['Weekly_Forecast'].values)
    test_m = metrics(test_w['Weekly_Actual'].values, test_w['Weekly_Forecast'].values)

    print("\n" + "=" * 80)
    print("WEEKLY EVALUATION (aggregated from daily, grouped by TARGET-date week)")
    print("=" * 80)
    print(f"COVID weeks excluded: {COVID_START.date()} → {COVID_END.date()}")
    print(f"\nTRAIN ({train_m['n']} weeks):")
    print(f"  RMSE: {train_m['rmse']:.2f} | MAE: {train_m['mae']:.2f} | R²: {train_m['r2']:.4f}")
    print(f"\nTEST ({test_m['n']} weeks, excluding COVID weeks):")
    print(f"  RMSE: {test_m['rmse']:.2f} | MAE: {test_m['mae']:.2f} | R²: {test_m['r2']:.4f}")
    if not np.isnan(test_m['mape']):
        print(f"  MAPE: {test_m['mape']:.1f}%")

    last_4 = weekly.tail(4).copy()
    print(f"\nLAST 4 WEEKS (28-day-ahead forecast window):")
    print(f"  {last_4['Week_Start_Date'].iloc[0].date()} → "
          f"{last_4['Week_End_Date'].iloc[-1].date()}")
    print(f"  {'Week start':<14} {'Actual':<10} {'Forecast':<10} {'Error':<10} {'N days'}")
    for _, r in last_4.iterrows():
        err = r['Weekly_Actual'] - r['Weekly_Forecast']
        print(f"  {r['Week_Start_Date'].strftime('%Y-%m-%d'):<14} "
              f"{r['Weekly_Actual']:<10.1f} {r['Weekly_Forecast']:<10.1f} "
              f"{err:<10.1f} {int(r['N_Days'])}")

    return {'train': train_m, 'test': test_m}, last_4


# ============================================================================
# PART 9: PLOTS
# ============================================================================
def plot_daily(daily, train_end_date, last4_dates):
    fig, ax = plt.subplots(figsize=(16, 6))
    train = daily[~daily['Is_Test_Origin']]
    test = daily[daily['Is_Test_Origin']]

    ax.plot(daily['Target_Date'], daily['Actual_At_Target'],
            label='Actual (at target date)', color='red', lw=1.5, alpha=0.7)
    ax.plot(train['Target_Date'], train['Forecast'],
            label='PINN forecast (train origins)', color='blue', lw=1.0, alpha=0.6)
    ax.plot(test['Target_Date'], test['Forecast'],
            label='PINN forecast (test origins)', color='darkred', lw=1.0, alpha=0.7)

    ax.axvline(x=train_end_date, color='green', ls='--', alpha=0.6,
               label='Train/Test boundary')
    ax.axvspan(COVID_START, COVID_END, alpha=0.15, color='gray',
               label='COVID (excluded from test metrics)')
    ax.axvspan(last4_dates[0], last4_dates[1], alpha=0.15, color='orange',
               label='Last 4 weeks forecast window')

    ax.set_title(f'DAILY {FORECAST_HORIZON}-day-ahead forecast')
    ax.set_xlabel('Target Date'); ax.set_ylabel('Daily Cases')
    ax.legend(fontsize=9, loc='upper left'); ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.tight_layout()
    plt.savefig('1_daily_forecast.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_weekly(weekly, last_4, train_end_date):
    fig, ax = plt.subplots(figsize=(16, 7))
    train = weekly[~weekly['Any_Test_Origin']]
    test = weekly[weekly['Any_Test_Origin']]

    ax.plot(train['Week_Start_Date'], train['Weekly_Actual'], 'o-',
            color='blue', lw=2, ms=4, label='Actual - Training')
    ax.plot(train['Week_Start_Date'], train['Weekly_Forecast'], 'o-',
            color='red', lw=2, ms=4, alpha=0.6, label='PINN Forecast - Training')
    ax.plot(test['Week_Start_Date'], test['Weekly_Actual'], 'o-',
            color='darkblue', lw=2, ms=4, label='Actual - Testing')
    ax.plot(test['Week_Start_Date'], test['Weekly_Forecast'], 'o-',
            color='darkred', lw=2, ms=4, alpha=0.6, label='PINN Forecast - Testing')

    ax.axvline(x=train_end_date, color='green', ls='--', lw=2, alpha=0.7,
               label='Train/Test boundary')
    ax.axvspan(COVID_START, COVID_END, alpha=0.15, color='gray',
               label='COVID (excluded from test metrics)')

    fs = last_4['Week_Start_Date'].iloc[0]
    fe = last_4['Week_End_Date'].iloc[-1]
    ax.axvspan(fs, fe, alpha=0.15, color='orange',
               label='Last 4 weeks forecast window')
    ax.plot(last_4['Week_Start_Date'], last_4['Weekly_Forecast'], marker='*',
            ms=18, ls='none', color='gold', markeredgecolor='red',
            markeredgewidth=1, zorder=10,
            label='PINN 4-week forecast (last 4 weeks)')
    ax.plot(last_4['Week_Start_Date'], last_4['Weekly_Actual'], marker='D',
            ms=10, ls='none', color='black', zorder=10,
            label='Actual (last 4 weeks)')

    ax.set_title('WEEKLY cases: actual vs 28-day-ahead PINN forecast')
    ax.set_xlabel('Week start date (target date)'); ax.set_ylabel('Weekly cases')
    ax.legend(fontsize=9, loc='upper left'); ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.tight_layout()
    plt.savefig('2_weekly_forecast.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_last_4_weeks_zoom(weekly, last_4):
    fig, ax = plt.subplots(figsize=(14, 5))
    n = len(weekly)
    ctx_start = max(0, n - 4 - 12)
    ctx = weekly.iloc[ctx_start:n - 4]

    ax.plot(ctx['Week_Start_Date'], ctx['Weekly_Actual'],
            color='black', lw=1.5, label='Observed (context)')
    ax.scatter(last_4['Week_Start_Date'], last_4['Weekly_Actual'],
               color='black', s=90, zorder=5, label='Observed (last 4 weeks)')
    ax.plot(last_4['Week_Start_Date'], last_4['Weekly_Forecast'],
            color='red', ls='--', marker='*', ms=16, lw=2,
            label='PINN 28-day-ahead forecast')
    ax.axvline(x=last_4['Week_Start_Date'].iloc[0],
               color='gray', ls=':', lw=1.5)

    ax.set_title(f'ZOOM: last 4 weeks forecast '
                 f'({last_4["Week_Start_Date"].iloc[0].date()} → '
                 f'{last_4["Week_End_Date"].iloc[-1].date()})')
    ax.set_xlabel('Week start date'); ax.set_ylabel('Weekly cases')
    ax.legend(fontsize=10, ncol=2); ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b\n%Y'))
    plt.tight_layout()
    plt.savefig('3_weekly_last4_zoom.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_scatter(weekly):
    fig, ax = plt.subplots(figsize=(10, 8))
    train = weekly[(~weekly['Any_Test_Origin']) & (~weekly['Is_COVID_Week'])]
    test = weekly[(weekly['Any_Test_Origin']) & (~weekly['Is_COVID_Week'])]
    ax.scatter(train['Weekly_Actual'], train['Weekly_Forecast'], s=80, alpha=0.7,
               color='blue', edgecolor='black', label='Training weeks')
    ax.scatter(test['Weekly_Actual'], test['Weekly_Forecast'], s=100, alpha=0.7,
               color='red', edgecolor='black', marker='^', label='Testing weeks')
    m = max(weekly['Weekly_Actual'].max(), weekly['Weekly_Forecast'].max())
    mn = min(weekly['Weekly_Actual'].min(), weekly['Weekly_Forecast'].min())
    ax.plot([mn, m], [mn, m], 'k--', lw=2, label='Perfect prediction')
    ax.set_xlabel('Actual weekly cases')
    ax.set_ylabel('PINN forecast weekly cases')
    ax.set_title('Weekly scatter — 28-day-ahead forecast (COVID excluded)')
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('4_weekly_scatter.png', dpi=300, bbox_inches='tight')
    plt.show()


# ============================================================================
# PART 10: MAIN
# ============================================================================
def main():
    print("=" * 80)
    print(f"COMBINED PIPELINE — {FORECAST_HORIZON}-DAY-AHEAD FORECAST (last 4 weeks)")
    print("=" * 80)

    df = pd.read_csv('Final daily_dengue_cases in CMC from 2008 to 2024.csv')
    print(f"Loaded {df.shape[0]} rows")

    (df_scaled, df_original, scaler_w, scaler_t, feature_cols, max_cases,
     daily_lags, lag_history, seasonal_patterns, lag_info, fixed_lags) = \
        prepare_data(df, lag_range=(28, 84), horizon=FORECAST_HORIZON)

    n = len(df_scaled)
    train_size = int(0.7 * n)
    val_size = int(0.15 * train_size)
    test_size = n - train_size
    print(f"\nSplit: Train={train_size - val_size}, "
          f"Val={val_size}, Test={test_size}")

    train_df = df_scaled.iloc[:train_size - val_size]
    val_df = df_scaled.iloc[train_size - val_size:train_size]
    test_df = df_scaled.iloc[train_size:]    # not used directly (evaluated in-loop)

    train_ds = DengueDataset(train_df, feature_cols)
    val_ds = DengueDataset(val_df, feature_cols)

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=64, shuffle=False)

    input_dim = 1 + len(feature_cols)
    print(f"Building model (input_dim={input_dim})")
    model = DenguePINNWithAdaptiveLags(input_dim=input_dim, hidden_dim=128,
                                       num_layers=5, dropout_rate=0.2)
    print(f"Total params: {sum(p.numel() for p in model.parameters()):,}")

    physics_loss = AdaptivePhysicsLoss()

    print("\n--- TRAINING ---")
    train_model(model, train_loader, val_loader, physics_loss,
                num_epochs=800, lr=0.0005, weight_decay=0.001,
                physics_warmup_epochs=80, patience=80)

    print("\n--- DAILY EVALUATION ---")
    daily, daily_metrics = evaluate_daily(
        model, df_scaled, df_original, feature_cols, max_cases,
        train_size, horizon=FORECAST_HORIZON)
    daily.to_csv('daily_forecast_results.csv', index=False)
    print("✓ Saved daily_forecast_results.csv")

    print("\n--- WEEKLY AGGREGATION (from daily) ---")
    weekly = aggregate_to_weekly(daily)
    print(f"Weekly rows: {len(weekly)}")

    print("\n--- WEEKLY EVALUATION ---")
    weekly_metrics, last_4 = evaluate_weekly(weekly)
    weekly.to_csv('weekly_forecast_results.csv', index=False)
    last_4.to_csv('last_4_weeks_forecast.csv', index=False)
    print("✓ Saved weekly_forecast_results.csv, last_4_weeks_forecast.csv")

    # Plot boundaries
    train_end_date = (daily[daily['Is_Test_Origin']]['Target_Date'].iloc[0]
                      if daily['Is_Test_Origin'].any()
                      else daily['Target_Date'].iloc[-1])
    last4_dates = (last_4['Week_Start_Date'].iloc[0],
                   last_4['Week_End_Date'].iloc[-1])

    print("\n--- PLOTS ---")
    plot_daily(daily, train_end_date, last4_dates)
    plot_weekly(weekly, last_4, train_end_date)
    plot_last_4_weeks_zoom(weekly, last_4)
    plot_scatter(weekly)

    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE")
    print("=" * 80)
    print(f"Horizon: {FORECAST_HORIZON} days ({FORECAST_HORIZON // 7} weeks)")
    print(f"COVID exclusion: {COVID_START.date()} → {COVID_END.date()}")
    print("Files saved:")
    print("  - daily_forecast_results.csv")
    print("  - weekly_forecast_results.csv")
    print("  - last_4_weeks_forecast.csv")
    print("  - 1_daily_forecast.png")
    print("  - 2_weekly_forecast.png")
    print("  - 3_weekly_last4_zoom.png")
    print("  - 4_weekly_scatter.png")
    print("  - best_dengue_model.pth")


if __name__ == "__main__":
    main()
