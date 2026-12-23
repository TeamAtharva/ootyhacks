"""Model classes for PS1. Module-level so they can be saved and loaded.

Blend = 0.5 LightGBM + 0.3 small neural net (MLP) + 0.2 ExtraTrees.
UNet  = image model over the 64x64 grid, averaged over several seeds.
"""
import lightgbm as lgb
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import QuantileTransformer

HEADS = ["burning_now", "new_affected_3", "new_affected_6"]
LGB = dict(n_estimators=300, learning_rate=0.04, num_leaves=7, min_child_samples=15, subsample=0.8,
           subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=8)
FULL = dict(bag=5, lgb_trees=300, et_trees=300, mlp_epochs=40, cnn_seeds=5, cnn_steps=600)
QUICK = dict(bag=1, lgb_trees=20, et_trees=20, mlp_epochs=2, cnn_seeds=1, cnn_steps=5)  # tests only


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def quantile():
    return QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=10**9)


class MLPBag:
    """Trains with torch; predicts with numpy, so prediction gives the same answer on any machine."""

    def __init__(self, n, epochs, seed, hid=128):
        self.n, self.epochs, self.seed, self.hid = n, epochs, seed, hid

    def fit(self, X, y):
        import torch
        from torch import nn
        dev = device()
        self.qt = quantile().fit(X)
        self.pw = min(20, (1 - y.mean()) / max(y.mean(), 1e-4)) ** 0.5
        Xt = torch.tensor(self.qt.transform(X).astype(np.float32), device=dev)
        yt = torch.tensor(y.astype(np.float32), device=dev)
        self.layers = []
        for s in range(self.seed, self.seed + self.n):
            torch.manual_seed(s)
            h = self.hid
            net = nn.Sequential(nn.Linear(X.shape[1], h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, h),
                                nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, 1)).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
            loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(self.pw, device=dev, dtype=torch.float32))
            for _ in range(self.epochs):
                for ix in torch.randperm(len(Xt), device=dev).split(2048):
                    opt.zero_grad()
                    loss(net(Xt[ix])[:, 0], yt[ix]).backward()
                    opt.step()
            self.layers.append([(net[i].weight.detach().cpu().numpy(), net[i].bias.detach().cpu().numpy())
                                for i in (0, 3, 6)])
        return self

    def predict(self, X):
        x = self.qt.transform(X).astype(np.float32)
        z = 0
        for (w1, b1), (w2, b2), (w3, b3) in self.layers:
            h = np.maximum(x @ w1.T + b1, 0)
            h = np.maximum(h @ w2.T + b2, 0)
            z = z + (h @ w3.T + b3)[:, 0]
        p = 1 / (1 + np.exp(np.clip(-z / len(self.layers), -80, 80)))
        return p / (p + (1 - p) * self.pw)  # undo the class weighting


class Blend:
    def __init__(self, size, seed=0):
        self.size, self.seed = size, seed

    def fit(self, X, y):
        y = np.asarray(y).astype(int)
        self.const = float(y[0]) if len(np.unique(y)) < 2 else None
        if self.const is not None:
            return self
        s = self.size
        self.lgbs = [lgb.LGBMClassifier(**{**LGB, "n_estimators": s["lgb_trees"]}, random_state=self.seed + i)
                     .fit(X, y) for i in range(s["bag"])]
        Z = np.nan_to_num(X.to_numpy(np.float32))
        self.mlp = MLPBag(s["bag"], s["mlp_epochs"], self.seed).fit(Z, y)
        self.et = ExtraTreesClassifier(s["et_trees"], min_samples_leaf=5, max_features=0.5, n_jobs=8,
                                       random_state=self.seed).fit(Z, y)
        return self

    def predict(self, X, parts=None):
        """Blended probability. A dict passed as `parts` also receives each member's own answer."""
        if self.const is not None:
            return np.full(len(X), self.const)
        Z = np.nan_to_num(X.to_numpy(np.float32))
        g = np.mean([m.predict_proba(X)[:, 1] for m in self.lgbs], axis=0)
        m, e = self.mlp.predict(Z), self.et.predict_proba(Z)[:, 1]
        if parts is not None:
            parts.update(lightgbm=g, neural_net=m, extra_trees=e)
        return 0.5 * g + 0.3 * m + 0.2 * e


def make_unet(cin, w=32, drop=0.2):
    import torch
    from torch import nn
    import torch.nn.functional as F

    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1, self.e2, self.e3 = blk(cin, w), blk(w, 2 * w), blk(2 * w, 4 * w)
            self.d2, self.d1 = blk(6 * w, 2 * w), blk(3 * w, w)
            self.dr, self.out = nn.Dropout2d(drop), nn.Conv2d(w, len(HEADS), 1)

        def forward(self, x):
            a = self.e1(x)
            b = self.e2(F.max_pool2d(a, 2))
            c = self.dr(self.e3(F.max_pool2d(b, 2)))
            d = self.d2(torch.cat([b, F.interpolate(c, scale_factor=2)], 1))
            return self.out(self.d1(torch.cat([a, F.interpolate(d, scale_factor=2)], 1)))
    return UNet()


def fit_cnn(X, Y, M, seeds, steps, seed=0, crop=40, bs=16):
    """X (checkpoints, features, 64, 64); Y and M (checkpoints, heads, 64, 64). Returns CPU state_dicts."""
    import torch
    import torch.nn.functional as F
    dev, states = device(), []
    X, Y, M = (torch.tensor(np.asarray(a, np.float32), device=dev) for a in (X, Y, M))
    r = (Y * M).sum((0, 2, 3)) / M.sum((0, 2, 3)).clamp(min=1)
    pw = (((1 - r) / r.clamp(min=1e-4)).clamp(1, 20) ** 0.5).view(1, -1, 1, 1)
    for s in range(seed, seed + seeds):
        torch.manual_seed(s)
        rng = np.random.default_rng(s)
        net = make_unet(X.shape[1]).to(dev).train()
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
        for _ in range(steps):
            pick = [(rng.integers(len(X)), *rng.integers(0, X.shape[2] - crop + 1, 2)) for _ in range(bs)]
            flip, k = rng.random() < 0.5, int(rng.integers(4))
            x, y, m = (torch.stack([t[i, :, a:a + crop, b:b + crop] for i, a, b in pick]) for t in (X, Y, M))
            if flip:
                x, y, m = (t.flip(3) for t in (x, y, m))
            x, y, m = (torch.rot90(t, k, (2, 3)) for t in (x, y, m))
            loss = F.binary_cross_entropy_with_logits(net(x), y, pos_weight=pw, reduction="none")
            loss = (loss * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        states.append({k: v.detach().cpu() for k, v in net.state_dict().items()})
    return states


def predict_cnn(states, x):
    """x (features, 64, 64) -> (heads, 64, 64), averaged over seeds, on CPU."""
    import torch
    out = 0
    for st in states:
        net = make_unet(x.shape[0])
        net.load_state_dict(st)
        net.eval()
        with torch.no_grad():
            out = out + torch.sigmoid(net(torch.tensor(np.asarray(x[None], np.float32))))[0].numpy()
    return out / len(states)
