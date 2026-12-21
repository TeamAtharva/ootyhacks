"""PS1 baseline: visible()-guarded features -> LightGBM, leave-one-cutoff-out on CAL01."""
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.ndimage import maximum_filter, distance_transform_edt
from sklearn.metrics import average_precision_score, roc_auc_score
from clean import load, visible, clean_thermal, clean_weather, clean_terrain

N = 64


def grid(ter, col):
    g = np.full((N, N), np.nan)
    idx = ter["cell_id"].str[1:].astype(int).to_numpy()
    g[idx // N, idx % N] = ter[col].to_numpy()
    return g


def features(scn, cutoff, th, wx, ter):
    th = visible(th[th.scenario_id == scn], cutoff)
    wx = visible(wx[wx.scenario_id == scn], cutoff)
    th = th.assign(v=th.thermal_value * th.quality_hint)
    recent = th[th.event_step >= cutoff - 3]
    cells = th["cell_id"].str[1:].astype(int)
    hot = np.zeros((N, N)); hot_recent = np.zeros((N, N)); cnt = np.zeros((N, N))
    np.maximum.at(hot, (cells // N, cells % N), th["v"].to_numpy())
    rc = recent["cell_id"].str[1:].astype(int)
    np.maximum.at(hot_recent, (rc // N, rc % N), recent["v"].to_numpy())
    np.add.at(cnt, (cells // N, cells % N), 1)
    dist = distance_transform_edt(hot_recent < 0.3)
    w = wx[wx.event_step >= cutoff - 6]
    th_rad = np.deg2rad(w["wind_from_deg"]) if len(w) else np.array([0.0])
    ws = w["wind_speed"].mean() if len(w) else np.nan
    wu = -(w["wind_speed"] * np.sin(th_rad)).mean() if len(w) else np.nan
    wv = -(w["wind_speed"] * np.cos(th_rad)).mean() if len(w) else np.nan
    f = pd.DataFrame({
        "cell_id": [f"C{i:04d}" for i in range(N * N)],
        "hot": hot.ravel(), "hot_recent": hot_recent.ravel(), "cnt": cnt.ravel(),
        "hot_nb": maximum_filter(hot, 5).ravel(), "hot_recent_nb": maximum_filter(hot_recent, 5).ravel(),
        "dist_hot": dist.ravel(), "wind_speed": ws, "wind_u": wu, "wind_v": wv,
        "elev": grid(ter, "elevation").ravel(), "fuel": grid(ter, "fuel_density").ravel(),
        "moist": grid(ter, "fuel_moisture").ravel(),
    })
    f["cutoff_step"] = cutoff
    return f


def main():
    th, wx, ter = clean_thermal(load("thermal_packets")), clean_weather(load("weather_packets")), clean_terrain(load("terrain"))
    truth = load("calibration_truth")
    X = pd.concat([features("CAL01", c, th, wx, ter) for c in sorted(truth.cutoff_step.unique())])
    D = truth.merge(X, on=["cell_id", "cutoff_step"])
    D = D[(D.burnable == 1) & (D.affected_now == 0)]  # only cells that can newly ignite
    feats = [c for c in D.columns if c in X.columns and c not in ("cell_id", "cutoff_step")]
    for target in ("new_affected_3", "new_affected_6"):
        print(f"\n{target}  (base rate {D[target].mean():.4f})")
        for c in sorted(D.cutoff_step.unique()):
            tr, te = D[D.cutoff_step != c], D[D.cutoff_step == c]
            m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20, verbose=-1)
            m.fit(tr[feats], tr[target])
            p = m.predict_proba(te[feats])[:, 1]
            naive = te["hot_recent_nb"].to_numpy()
            print(f"cutoff {c}: LGBM PR-AUC {average_precision_score(te[target], p):.3f} ROC {roc_auc_score(te[target], p):.3f}"
                  f" | naive PR-AUC {average_precision_score(te[target], naive):.3f} ROC {roc_auc_score(te[target], naive):.3f}")


if __name__ == "__main__":
    main()
