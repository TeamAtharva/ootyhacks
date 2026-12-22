"""M2 blend: fit() = weighted average of bagged LightGBM + GPU MLP ensemble (+ optional ExtraTrees), on boost features; plugs into m2_eval.run (honest LOCO).
Run by hand: cd app/ps1 && python ../../docs/ps1_blackout/m2_ml_blend/m2_blend.py. Called by nothing. No duplicate: m2_eval has LGBM-only fits, m2_boost has features only.
Reads frames from m2_eval.run (cols cell_id, cutoff_step, features, targets). Writes stdout only. User said: "make it best is what i asked do whatever u can change the model make architecutre best and betterm".
"""
import sys, os, numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import m2_eval as M, m2_boost as B
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import QuantileTransformer

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class MLPBag:
    def __init__(self, X, y, n=5, epochs=40, hid=128, wd=1e-3, drop=0.2):
        X = np.nan_to_num(np.asarray(X, dtype=np.float32)); y = np.asarray(y, dtype=np.float32)
        self.qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=10**9).fit(X)
        Xt = torch.tensor(self.qt.transform(X), dtype=torch.float32, device=DEV); yt = torch.tensor(y, device=DEV)
        self.pw = float(min(20.0, (1 - y.mean()) / max(y.mean(), 1e-4)) ** 0.5)
        pw = torch.tensor(self.pw, device=DEV)
        self.nets = []
        for s in range(n):
            torch.manual_seed(s)
            net = nn.Sequential(nn.Linear(X.shape[1], hid), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid, hid), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid, 1)).to(DEV)
            opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=wd)
            lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
            for ep in range(epochs):
                net.train(); perm = torch.randperm(len(Xt), device=DEV)
                for i in range(0, len(Xt), 2048):
                    idx = perm[i:i + 2048]; opt.zero_grad(); lossf(net(Xt[idx]).squeeze(1), yt[idx]).backward(); opt.step()
            net.eval(); self.nets.append(net)

    def predict_proba(self, X):
        Xt = torch.tensor(self.qt.transform(np.nan_to_num(np.asarray(X, dtype=np.float32))), dtype=torch.float32, device=DEV)
        with torch.no_grad(): lg = np.mean([n(Xt).squeeze(1).cpu().numpy() for n in self.nets], 0)
        p = 1 / (1 + np.exp(-lg))
        p = p / (p + (1 - p) * self.pw)  # undo pos_weight prior shift
        return np.c_[1 - p, p]


def make_blend(w=(0.5, 0.3, 0.2), seeds=(0, 1, 2, 3, 4), use_et=True):
    lgb_fit = M.make_fit(seeds=seeds, num_leaves=7, n_estimators=300)
    def fit(X, y):
        a = lgb_fit(X, y); b = MLPBag(X, y)
        e = ExtraTreesClassifier(300, min_samples_leaf=5, max_features=0.5, n_jobs=8, random_state=0).fit(np.nan_to_num(np.asarray(X)), y) if use_et else None
        class Bl:
            def predict_proba(self, Xq):
                pa, pb = a.predict_proba(Xq)[:, 1], b.predict_proba(Xq)[:, 1]
                if e is None:
                    p = (w[0] * pa + w[1] * pb) / (w[0] + w[1])
                else:
                    pe = e.predict_proba(np.nan_to_num(np.asarray(Xq)))[:, 1]
                    p = (w[0] * pa + w[1] * pb + w[2] * pe) / sum(w)
                return np.c_[1 - p, p]
        return Bl()
    return fit


if __name__ == "__main__":
    M.add_feats = B.boost_feats
    M.run(make_blend(use_et=False, w=(0.6, 0.4, 0)), extra=True, tag="blend lgb+mlp")
    M.run(make_blend(), extra=True, tag="blend lgb+mlp+et")
