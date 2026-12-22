"""Risk evaluation on one patch: baselines, ablation ladder, ignition split, day-bootstrap CIs, calibration.

python -m app.risk.evaluate nilgiris      -> research/results/risk_nilgiris.json
Weather is the same-day ERA5 value unless `lag` is 1 (yesterday's weather). Same-day weather is a
perfect-forecast assumption, so the lag-1 rows are the honest deployable numbers.
"""
import json
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from app.config import RESULTS, SEED, TEST_YEARS, TRAIN_YEARS, VAL_YEARS
from app.data.dataset import OUT
from app.risk.metrics import top_hits
from app.risk.model import COVER, TERRAIN, WEATHER, fit
from app.risk.tables import splits

PEOPLE = ["road_km"]  # village distance exists for Nilgiris only, so it is not used
STATIC = WEATHER + TERRAIN + COVER + PEOPLE
LADDER = {
    "weather + FWI": WEATHER,
    "weather + FWI + terrain": WEATHER + TERRAIN,
    "+ land cover + roads": STATIC,
    "+ past seasons": STATIC + ["hist_rate"],
    "+ last 3 days": STATIC + ["hist_rate", "recent_near"],
}
BOOT, NEG_KEEP = 200, 0.1


def day_bootstrap(y, score, day, rng):
    """Point estimate and 95% CI (resampling days) for top-5% capture and PR-AUC."""
    labels, hits, fires = top_hits(y, score, day)
    n = len(labels)
    cap = [hits[i].sum() / max(fires[i].sum(), 1) for i in (rng.integers(0, n, n) for _ in range(BOOT))]
    # PR-AUC on all fires + 10% of the rest (weight 10), resampling the same days
    keep = (y == 1) | (rng.random(len(y)) < NEG_KEEP)
    ys, ss, ds = y[keep], score[keep], day[keep]
    w = np.where(ys == 1, 1.0, 1 / NEG_KEEP)
    where = {d: np.flatnonzero(ds == d) for d in labels}
    ap = []
    for _ in range(100):
        idx = np.concatenate([where[d] for d in labels[rng.integers(0, n, n)]])
        ap.append(average_precision_score(ys[idx], ss[idx], sample_weight=w[idx]) if ys[idx].any() else np.nan)
    per_day = hits[fires > 0] / fires[fires > 0]
    ci = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
    return {"caught_top5": float(hits.sum() / max(fires.sum(), 1)), "caught_top5_ci95": ci(cap),
            "mean_per_fire_day_top5": float(per_day.mean()), "fire_days": int((fires > 0).sum()),
            "pr_auc": float(average_precision_score(y, score)), "pr_auc_ci95": ci(ap),
            "roc_auc": float(roc_auc_score(y, score)), "fire_cell_days": int(y.sum())}


def prior_shift(p_raw, train_rate):
    """Undo the 1:30 negative sampling: odds_true = odds_raw * 30 * rate / (1 - rate). Needs no validation years."""
    odds = p_raw / (1 - p_raw) * 30 * train_rate / (1 - train_rate)
    return odds / (1 + odds)


def reliability(y, p_raw, calibrator, train_rate, cuts=(0, 50, 80, 90, 95, 99, 100)):
    """Predicted vs observed fire rate in quantile bins of the unsampled test set, for two calibrators."""
    edges = np.percentile(p_raw, cuts)
    bins = np.clip(np.searchsorted(edges, p_raw, side="right") - 1, 0, len(cuts) - 2)
    base_brier = brier_score_loss(y, np.full(len(y), train_rate))
    out = {"test_base_rate": float(y.mean()), "train_base_rate": train_rate}
    for name, p in (("prior_shift", prior_shift(p_raw, train_rate)), ("isotonic_on_val", calibrator.predict(p_raw))):
        rows, ece = [], 0.0
        for b in range(len(cuts) - 1):
            m = bins == b
            if m.any():
                rows.append({"bin": f"{cuts[b]}-{cuts[b + 1]}%", "n": int(m.sum()), "fires": int(y[m].sum()),
                             "predicted": float(p[m].mean()), "observed": float(y[m].mean())})
                ece += m.mean() * abs(p[m].mean() - y[m].mean())
        brier = brier_score_loss(y, p)
        out[name] = {"bins": rows, "ece": float(ece), "mean_predicted": float(p.mean()), "brier": float(brier),
                     "brier_skill_vs_train_rate": float(1 - brier / base_brier)}
    return out


def run(patch, lag=0):
    rng = np.random.default_rng(SEED)
    d = splits(patch, lag=lag)
    # fire rate of the full (unsampled) training seasons: sampled rows are 1 fire : 30 others
    n_pos = d["train"].fire.sum()
    train_rate = float(n_pos / sum(len(pd.read_parquet(OUT / patch / "days" / f"{y}.parquet", columns=["fire"]))
                                   for y in TRAIN_YEARS))
    test = d["test"]
    y, day = test.fire.to_numpy(), test.date.to_numpy()
    res = {"baseline: fire history only": day_bootstrap(y, test.hist_rate.fillna(0).to_numpy(), day, rng),
           "baseline: FWI only": day_bootstrap(y, test.fwi.to_numpy(), day, rng),
           "baseline: persistence (fire within 3x3 cells in last 3 days)": day_bootstrap(y, test.recent_near.to_numpy(), day, rng)}
    final = None
    for name, cols in LADDER.items():
        model = fit(d["train"], d["val_s"], cols)
        raw = model.predict(test[cols])
        res[name] = day_bootstrap(y, raw, day, rng) | {"trees": model.best_iteration}
        print(patch, f"lag{lag}", name, round(res[name]["caught_top5"], 3), round(res[name]["pr_auc"], 4), flush=True)
        final = (model, cols, raw)
    model, cols, raw = final
    calib = IsotonicRegression(out_of_bounds="clip").fit(model.predict(d["val"][cols]), d["val"].fire)
    cal = reliability(y, raw, calib, train_rate)

    # new ignitions: only cells with no fire nearby in the last 3 days
    ign_tr = lambda s: s[s.recent_near == 0]
    tr, vs = ign_tr(d["train"]), ign_tr(d["val_s"])
    t0 = test[test.recent_near == 0]
    y0, day0 = t0.fire.to_numpy(), t0.date.to_numpy()
    icols = STATIC + ["hist_rate"]
    m0 = fit(tr, vs, icols)
    ign = {"share_of_test_fires_that_are_new_ignitions": float(y0.sum() / y.sum()), "fire_cell_days": int(y0.sum()),
           "ignition-only model": day_bootstrap(y0, m0.predict(t0[icols]), day0, rng) | {"trees": m0.best_iteration},
           "full model scored on same cells": day_bootstrap(y0, model.predict(t0[cols]), day0, rng),
           "baseline: fire history only": day_bootstrap(y0, t0.hist_rate.fillna(0).to_numpy(), day0, rng),
           "baseline: FWI only": day_bootstrap(y0, t0.fwi.to_numpy(), day0, rng)}
    shap = np.abs(model.predict(test.sample(20000, random_state=SEED)[cols], pred_contrib=True))[:, :-1].mean(axis=0)
    if not lag:
        with open(OUT / patch / "risk_model.pkl", "wb") as f:
            pickle.dump({"model": model, "calibrator": calib, "train_rate": train_rate, "features": cols}, f)
    return {"results": res, "calibration": cal, "ignition_split": ign,
            "shap_mean_abs": dict(sorted(zip(cols, shap.round(4).tolist()), key=lambda kv: -kv[1])),
            "test_rows": len(test), "test_fire_cell_days": int(y.sum()), "test_days": int(len(np.unique(day)))}


def main(patch):
    out = {"patch": patch, "train_years": list(TRAIN_YEARS), "val_years": list(VAL_YEARS), "test_years": list(TEST_YEARS),
           "weather": {"same_day": run(patch, 0), "lag_1_day": run(patch, 1)}}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"risk_{patch}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "nilgiris")
