"""M2 CNN baseline: small U-Net on stacked 64x64 feature maps, honest leave-one-cutoff-out on CAL01 (train 4 frames, test the 5th).
Purpose: test the standard grid-CNN approach against the LightGBM/MLP/ET blend; time-boxed ablation, not a replacement.
Run by hand: cd app/ps1 && python ../../m2/m2_cnn.py. Called by nothing. Reads CAL01 via stages.load and m2_boost.boost_feats; writes stdout only.
Heads: burning_now, new_affected_3, new_affected_6 (masked like m2_eval.run). Metric: mean PR-AUC over 5 held-out cutoffs.
User said: "goo yeaaa" (go on the CNN baseline).
"""
import sys, os, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "app", "ps1"))
import m2_boost as B
from sklearn.metrics import average_precision_score as AP
from sklearn.preprocessing import QuantileTransformer
from stages import load, clean_thermal, clean_weather, clean_terrain, ignition_model, N
from pipeline import build, feats_of

DEV = "cuda" if torch.cuda.is_available() else "cpu"
HEADS = ["burning_now", "new_affected_3", "new_affected_6"]


class UNet(nn.Module):
    def __init__(self, cin, w=32, drop=0.2):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        self.e1, self.e2, self.e3 = blk(cin, w), blk(w, 2 * w), blk(2 * w, 4 * w)
        self.d2, self.d1 = blk(6 * w, 2 * w), blk(3 * w, w)
        self.drop = nn.Dropout2d(drop); self.out = nn.Conv2d(w, len(HEADS), 1)

    def forward(self, x):
        a = self.e1(x); b = self.e2(Fn.max_pool2d(a, 2)); c = self.drop(self.e3(Fn.max_pool2d(b, 2)))
        b = self.d2(torch.cat([b, Fn.interpolate(c, scale_factor=2)], 1))
        a = self.d1(torch.cat([a, Fn.interpolate(b, scale_factor=2)], 1))
        return self.out(a)


def frames(FA, cols):
    X, Y, M = {}, {}, {}
    for c, d in FA.groupby("cutoff_step"):
        d = d.sort_values("cell_id")
        X[c] = d[cols].to_numpy(dtype=np.float32).T.reshape(len(cols), N, N)
        Y[c] = np.stack([d[t].to_numpy(dtype=np.float32).reshape(N, N) for t in HEADS])
        bu = (d.burnable == 1).to_numpy().reshape(N, N); un = (d.affected_now == 0).to_numpy().reshape(N, N)
        M[c] = np.stack([bu, bu & un, bu & un]).astype(np.float32)
    return X, Y, M


def train_predict(Xtr, Ytr, Mtr, Xte, seeds=5, steps=250, crop=40, bs=16, aug=False):
    cin = Xte.shape[0]; P = []
    Xt = torch.tensor(np.stack(Xtr), device=DEV); Yt = torch.tensor(np.stack(Ytr), device=DEV); Mt = torch.tensor(np.stack(Mtr), device=DEV)
    rate = [((Yt[:, h] * Mt[:, h]).sum() / Mt[:, h].sum()).item() for h in range(len(HEADS))]
    pw = torch.tensor([float(np.clip((1 - r) / max(r, 1e-4), 1, 20)) ** 0.5 for r in rate], device=DEV).view(1, -1, 1, 1)
    xe = torch.tensor(Xte[None], device=DEV)
    for s in range(seeds):
        torch.manual_seed(s); np.random.seed(s)
        net = UNet(cin).to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
        for _ in range(steps):
            net.train(); idx = np.random.randint(0, len(Xt), bs); i0, j0 = np.random.randint(0, N - crop + 1, 2)
            x = Xt[idx, :, i0:i0 + crop, j0:j0 + crop]; y = Yt[idx, :, i0:i0 + crop, j0:j0 + crop]; m = Mt[idx, :, i0:i0 + crop, j0:j0 + crop]
            if aug:  # random dihedral flip/rotate (feature channels are all non-directional scalars)
                k, f = np.random.randint(4), np.random.randint(2)
                T = lambda t: torch.rot90(torch.flip(t, [3]) if f else t, k, [2, 3])
                x, y, m = T(x), T(y), T(m)
            l = Fn.binary_cross_entropy_with_logits(net(x), y, reduction="none", pos_weight=pw)
            loss = (l * m).sum() / m.sum().clamp(min=1); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): P.append(torch.sigmoid(net(xe))[0].cpu().numpy())
    return np.mean(P, 0)


def main():
    th, wx, ter = clean_thermal(load("thermal_packets")), clean_weather(load("weather_packets")), clean_terrain(load("terrain"))
    truth = load("calibration_truth"); cuts = sorted(truth.cutoff_step.unique()); ign = ignition_model()
    FA = pd.concat([build("CAL01", c, th, wx, ter, ign, "C2015")[0] for c in cuts]).merge(truth, on=["cell_id", "cutoff_step"])
    FA = B.boost_feats(FA)
    cols = [c for c in feats_of(FA) if FA[c].dtype != object]
    FA[cols] = FA[cols].astype(float).fillna(0)
    X, Y, M = frames(FA, cols); res = {h: [] for h in HEADS}
    for c in cuts:
        tr = [k for k in cuts if k != c]
        qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=10**9).fit(np.concatenate([X[k].reshape(len(cols), -1).T for k in tr]))
        nz = lambda a: qt.transform(a.reshape(len(cols), -1).T).T.reshape(len(cols), N, N).astype(np.float32)
        P = train_predict([nz(X[k]) for k in tr], [Y[k] for k in tr], [M[k] for k in tr], nz(X[c]))
        for i, h in enumerate(HEADS):
            m = M[c][i] > 0; res[h].append(AP(Y[c][i][m], P[i][m]))
        print(c, {h: round(res[h][-1], 3) for h in HEADS}, flush=True)
    print("CNN mean PR", {h: round(float(np.mean(v)), 3) for h, v in res.items()})
    print("ref LGBM boost .443/.496/.648, blend v2 .450/.522/.666 (burning/new3/new6)")


if __name__ == "__main__":
    main()
