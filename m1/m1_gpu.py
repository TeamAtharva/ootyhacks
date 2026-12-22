"""M1: stochastic cellular-automaton fire spread, batched over an ensemble on the GPU (torch).
Start state = belief (b burning, a affected) from app/ps1/prior.py; each member samples its own start state,
then spreads with per-member jittered scale/stay. Output = mean over members (probabilities)."""
import sys, os
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app", "ps1"))
from stages import OFFS, N

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_ensemble(b0, a0, P, steps, scale=0.5, stay=0.9, n=300, jitter=0.15, seed=0):
    """b0,a0: (N,N) beliefs in 0-1. P: (8,N,N) pair probs. Returns (new_prob, burn_prob, aff_prob) each (N,N)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=DEV)
    b0, a0, P = f(b0), f(a0), f(P)
    a0 = torch.maximum(a0, b0)
    rnd = lambda *s: torch.rand(*s, generator=g, device=DEV)
    b = (rnd(n, N, N) < b0).float()
    a = torch.maximum((rnd(n, N, N) < a0).float(), b)
    sc = (scale * (1 + jitter * (2 * rnd(n, 1, 1) - 1))).clamp(0, 1.5)
    st = (stay + (1 - stay) * jitter * (2 * rnd(n, 1, 1) - 1)).clamp(0, 1)
    new_tot = torch.zeros(n, N, N, device=DEV)
    for _ in range(steps):
        surv = torch.ones(n, N, N, device=DEV)
        for k, (dr, dc) in enumerate(OFFS):
            bj = torch.roll(b, (-dr, -dc), (1, 2))
            surv = surv * (1 - (sc * P[k]).clamp(0, 1) * bj)
        new = ((rnd(n, N, N) < (1 - surv)).float()) * (1 - a)
        keep = (rnd(n, N, N) < st).float() * b
        b = torch.clamp(keep + new, 0, 1)
        a = torch.clamp(a + new, 0, 1)
        new_tot += new
    out = lambda t: t.mean(0).cpu().numpy()
    return out((new_tot > 0).float()), out(b), out(a)


if __name__ == "__main__":
    print("device:", DEV, torch.cuda.get_device_name(0) if DEV.type == "cuda" else "")
