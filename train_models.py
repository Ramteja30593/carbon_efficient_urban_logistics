"""
Train and save the models the Streamlit app uses, with exactly the notebook's pipeline:
cleaning (Part 2), features and XGBoost (Part 3), forecast-error covariance (Part 4).

Run once:  .venv/bin/python train_models.py      (about a minute)
Writes:    models/speed_xgb.json, models/speed_meta.json, models/uncertainty.npz
"""
import json
import os

import numpy as np
import pandas as pd
import xgboost as xgb

os.makedirs("models", exist_ok=True)

# ---------------- Part 2: clean to an hourly km/h matrix (notebook cell 61)
spd = pd.read_csv("data/raw/metr_la/METR-LA.csv", index_col=0, parse_dates=True).replace(0, np.nan)
spd = spd.interpolate(limit=6, limit_area="inside") * 1.609
hr = spd.resample("1h").mean()
hr.loc[hr.isna().mean(axis=1) > 0.5] = np.nan
sensors = hr.columns.tolist()

# time-ordered split (cell 63)
all_days = np.array(sorted(hr.index.normalize().unique()))
nd = len(all_days)
train_days = all_days[: int(0.6 * nd)]
val_days = all_days[int(0.6 * nd): int(0.7 * nd)]
cal_days = all_days[int(0.7 * nd): int(0.8 * nd)]
test_days = all_days[int(0.8 * nd):]

# typical profile per sensor, hour, weekend (cell 65)
long = hr.stack(future_stack=True).rename("v").reset_index()
long.columns = ["t", "sensor", "v"]
long["day"] = long["t"].dt.normalize()
long["hour"] = long["t"].dt.hour
long["we"] = (long["t"].dt.dayofweek >= 5).astype(int)
prof = (long[long["day"].isin(train_days)].groupby(["sensor", "hour", "we"])["v"]
        .agg(["mean", "std"]).rename(columns={"mean": "pm", "std": "ps"}))
long = long.join(prof, on=["sensor", "hour", "we"])

sens_loc = pd.read_csv("data/raw/metr_la/graph_sensor_locations.csv")
sens_loc["sensor_id"] = sens_loc["sensor_id"].astype(str)
sens_loc = sens_loc.set_index("sensor_id").loc[sensors]

# ---------------- Part 3: features (cell 75)
H = hr.copy()
lag1 = H.shift(24).stack(future_stack=True).rename("lag1").reset_index()
lag7 = H.shift(24 * 7).stack(future_stack=True).rename("lag7").reset_index()
lag1.columns = ["t", "sensor", "lag1"]
lag7.columns = ["t", "sensor", "lag7"]
at7 = H[H.index.hour == 7].copy()
at7.index = at7.index.normalize()
v7 = at7.stack(future_stack=True).rename("v7").reset_index()
v7.columns = ["day", "sensor", "v7"]
p7 = prof.reset_index()
p7 = p7[p7["hour"] == 7][["sensor", "we", "pm"]].rename(columns={"pm": "pm7"})

df = (long.merge(lag1, on=["t", "sensor"]).merge(lag7, on=["t", "sensor"])
          .merge(v7, on=["day", "sensor"], how="left").merge(p7, on=["sensor", "we"], how="left"))
df = df[(df["hour"] >= 8) & (df["hour"] <= 20)].copy()
for col in ["lag1", "lag7", "v7"]:
    df[col] = df[col].fillna(df["pm"])
df["dev7"] = df["v7"] - df["pm7"]
df["dev7_decay"] = df["dev7"] * np.exp(-(df["hour"] - 7) / 3)
df["hs"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hc"] = np.cos(2 * np.pi * df["hour"] / 24)

lat, lon = np.radians(sens_loc["latitude"].values), np.radians(sens_loc["longitude"].values)
hav = (np.sin((lat[:, None] - lat[None]) / 2) ** 2
       + np.cos(lat[:, None]) * np.cos(lat[None]) * np.sin((lon[:, None] - lon[None]) / 2) ** 2)
nn5 = np.argsort(2 * 6371 * np.arcsin(np.sqrt(hav)), axis=1)[:, 1:6]
dev7_day = df.groupby(["day", "sensor"])["dev7"].first().unstack()[sensors]
nb = pd.DataFrame(np.nanmean(dev7_day.values[:, nn5], axis=2), index=dev7_day.index, columns=sensors)
nb = nb.stack(future_stack=True).rename("nb_dev7").reset_index()
nb.columns = ["day", "sensor", "nb_dev7"]
df = df.merge(nb, on=["day", "sensor"], how="left")
df["nb_dev7_decay"] = df["nb_dev7"] * np.exp(-(df["hour"] - 7) / 3)

features = ["pm", "ps", "lag1", "lag7", "v7", "dev7", "dev7_decay", "nb_dev7", "nb_dev7_decay", "we", "hs", "hc"]
df = df.dropna(subset=features)
lab = df.dropna(subset=["v"]).copy()

# XGBoost with the settings the notebook chose by early stopping (cell 84: depth 6, 72 trees)
tr = lab["day"].isin(train_days)
model = xgb.XGBRegressor(n_estimators=72, max_depth=6, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, random_state=42)
model.fit(lab.loc[tr, features], lab.loc[tr, "v"])
model.save_model("models/speed_xgb.json")
lab["pred"] = model.predict(lab[features])
va = lab["day"].isin(val_days)
mae = float(np.abs(lab.loc[va, "pred"] - lab.loc[va, "v"]).mean())
print(f"XGBoost validation MAE {mae:.2f} km/h (notebook: 6.82)")

# relative error r = v_hat / v - 1 (cell 89)
lab["r"] = lab["pred"] / lab["v"].clip(lower=5) - 1


def resid_matrix(days):
    return lab[lab["day"].isin(days)].pivot_table(index=["day", "hour"], columns="sensor", values="r").reindex(columns=sensors)


R_train, R_val, R_cal, R_test = (resid_matrix(d) for d in (train_days, val_days, cal_days, test_days))

# ---------------- Part 4: low-rank + diagonal covariance from training errors (cell 94), k = 10
R_est = R_train.values.copy()
lo, hi = np.nanquantile(R_est, [0.01, 0.99])
R_est = np.clip(R_est, lo, hi)
mu_r = np.nanmean(R_est, axis=0)
Sig = np.nan_to_num(pd.DataFrame(R_est).cov(min_periods=30).values)
ev, V = np.linalg.eigh(Sig)
ev, V = ev[::-1], V[:, ::-1]
K = 10
Uk, lk = V[:, :K], np.maximum(ev[:K], 0)
Dg = np.maximum(np.diag(Sig) - np.diag((Uk * lk) @ Uk.T), 1e-4)
F = np.vstack([np.sqrt(lk)[:, None] * Uk.T, np.diag(np.sqrt(Dg))])   # F^T F = Uk diag(lk) Uk^T + D

# per-reading conformal interval for a single forecast, from calibration days
r_cal = R_cal.values[~np.isnan(R_cal.values)]
q_lo, q_hi = np.quantile(r_cal, [0.05, 0.95])

# typical weekday profile per sensor and hour (what a user sees as default inputs) and congestion ratio
wd = long[(long["day"].isin(train_days)) & (long["we"] == 0)]
free_flow = wd.groupby("sensor")["v"].quantile(0.95).reindex(sensors).values
prof_wd = prof.xs(0, level="we")["pm"].unstack("hour").reindex(sensors)
ratio = np.clip(prof_wd[list(range(8, 21))].values / free_flow[:, None], 0.1, 1.0).T          # 13 hours x 207

# real error days for Monte Carlo testing (calibration + test days, weekdays), hours 8..20
pool = pd.concat([R_cal, R_test])
pool_days = [d for d in pool.index.get_level_values(0).unique() if pd.Timestamp(d).dayofweek < 5]
stack = np.stack([pool.loc[d].reindex(range(8, 21)).values for d in pool_days])
stack = np.where(np.isnan(stack), mu_r[None, None, :], stack)

xy = np.column_stack([sens_loc["longitude"].values, sens_loc["latitude"].values])
np.savez_compressed("models/uncertainty.npz", mu_r=mu_r, F=F, ratio=ratio, err_pool=stack.astype(np.float32),
                    sensor_xy=xy, free_flow=free_flow)

# defaults for the prediction form: median over sensors of the typical weekday / weekend profile by hour
def prof_table(we):
    t = prof.xs(we, level="we").groupby("hour")[["pm", "ps"]].median()
    return {int(h): [float(r.pm), float(r.ps)] for h, r in t.iterrows()}


meta = {
    "features": features,
    "val_mae_kmh": mae,
    "rel_error_q05": float(q_lo), "rel_error_q95": float(q_hi),
    "rho_conformal": 1.687, "rho_tuned": 1.5, "k_factors": K,
    "profile_weekday": prof_table(0), "profile_weekend": prof_table(1),
    "pm7_weekday": float(prof.xs(0, level="we").xs(7, level="hour")["pm"].median()),
    "pm7_weekend": float(prof.xs(1, level="we").xs(7, level="hour")["pm"].median()),
    "n_error_days": len(pool_days),
}
json.dump(meta, open("models/speed_meta.json", "w"), indent=1)
print("saved models/: speed_xgb.json, speed_meta.json, uncertainty.npz",
      f"| error days for testing: {len(pool_days)} | interval quantiles r: {q_lo:.3f}, {q_hi:.3f}")
