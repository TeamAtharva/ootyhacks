"""Greedy crew plan. Our own assumed semantics (organizers allow this): unit travels from start_cell at speed_m_per_min, then treats
capacity_cells cells nearest its target within the 6-step (60 min) horizon; one dispatch per unit; treated cells disjoint."""
import numpy as np, pandas as pd
N = 64; CELL = 100.0

def plan(p, res, horizon_min=60, avail=None):
    """p: (N,N) risk grid (0 for unburnable/already-affected). Returns list of (unit, target_cell, treated_cell_idx)."""
    taken = np.zeros((N, N), bool); out = []; rr, cc = np.mgrid[0:N, 0:N]
    for u in res.sort_values("capacity_cells", ascending=False).itertuples():
        s = int(u.start_cell[1:]); sr, sc = s // N, s % N
        reach = np.hypot(rr - sr, cc - sc) * CELL / u.speed_m_per_min <= horizon_min * 0.6
        best = (0.0, None, None)
        for r, c in zip(*np.nonzero(reach & ~taken & (p > 0.01))):
            d = np.hypot(rr - r, cc - c); d = np.where(taken, 1e9, d)
            k = np.argsort(d, axis=None)[: u.capacity_cells]
            val = p.ravel()[k].sum()
            if val > best[0]: best = (val, (r, c), k)
        if best[1] is None: continue
        taken.ravel()[best[2]] = True; out.append((u.unit_id, f"C{best[1][0]*N+best[1][1]:04d}", best[2]))
    return out

def evaluate(preds, res, truth_col="new_affected_6"):
    rows = []
    for c, g in preds[preds.target == truth_col].groupby("cutoff_step"):
        g = g.sort_values("cell_id"); ok = g.ok.to_numpy(); y = g.y.to_numpy(); rng = np.random.default_rng(0)
        tot = y[ok].sum(); res_row = dict(cutoff=c, true_new=int(tot))
        for name, score in (("model", g.p.to_numpy()), ("random", rng.random(len(g)))):
            sc = np.where(ok, score, 0).reshape(N, N)
            idx = np.concatenate([x[2] for x in plan(sc, res)]); res_row[name] = int(y[idx].sum()); res_row[name + "_cells"] = len(idx)
        rows.append(res_row)
    return pd.DataFrame(rows)

if __name__ == "__main__":
    res = pd.read_csv("../../data/ps1/core_reference/resources.csv"); P = pd.read_csv("cal01_preds.csv")
    R = evaluate(P, res); print(R.to_string()); print(R[["true_new", "model", "random", "model_cells"]].sum())
    R.to_csv("crew_results.csv", index=False)
