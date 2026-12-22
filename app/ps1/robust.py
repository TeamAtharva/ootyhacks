"""Corruption test: degrade CAL01 thermal packets, rerun LOCO, compare mean PR to clean run."""
import numpy as np, pandas as pd, pipeline as P
orig = P.clean_thermal
def corrupt(df, seed=0):
    r = np.random.default_rng(seed); d = df.copy()
    d = d[r.random(len(d)) > 0.30]                                   # lose 30% of packets
    d = pd.concat([d, d.sample(frac=0.15, random_state=1)])           # 15% duplicate packets
    j = r.random(len(d)) < 0.10; d.loc[j, "thermal_value"] = r.random(j.sum())  # 10% garbage readings
    return d
P.clean_thermal = lambda df: corrupt(orig(df))
P.main()
