# M1 cellular automaton experiment architecture

## Scope and status

Implemented experiment around the PS1 physics spread model: a batched stochastic cellular-automaton ensemble on GPU/CPU (`m1_gpu.py`), comparison against deterministic `stages.simulate`, leave-one-cutoff-out tuning, improvement sweeps, and sanity tests.

This is **not** the `app/ps1` production entry point. `app/ps1/pipeline.py` uses the deterministic noisy-OR simulator in `stages.py`; `run_ensemble` is a separate experiment.

## Inputs and flow

All scripts import PS1 helpers from `app/ps1` (`stages`, `prior`, `pipeline`, `clean`) and read PS1 CSVs through `clean.load` (`data/ps1/` at repo root). That data is organizer-supplied and not present in this checkout.

| Script | Role |
|---|---|
| `m1_gpu.py` | `run_ensemble(b0, a0, P, steps, scale=.5, stay=.9, n=300, jitter=.15, seed=0)`: samples an ensemble of start states from beliefs `b0`,`a0`, jitters spread scale/persistence per member, spreads over 8 neighbour probabilities `P` (each member's spread probability is `scale * P`), returns mean new-burning, burning and affected probabilities. Uses `torch` CUDA when available. |
| `eval_m1.py` | Compares deterministic `simulate()` with GPU ensemble (`n=300`) on CAL01 cutoffs 18/30/42/54/66 for `new_affected_3/6`. Writes stdout. |
| `tune_loco.py` | Grid over scale/stay (5×3), held-out cutoff selection, ensemble `n=100`; prints LOCO mean vs fixed (0.5, 0.9). Writes stdout. |
| `improve.py` | Deterministic sweeps: assimilation `w`×threshold×radius (48 combos), per-source weighting, and spread-probability exponent. Writes stdout. |
| `test_m1.py` | Four sanity tests: shape/range, zero probability = no spread, spread stays local, wind direction. |

## Outputs and evidence

Scripts write stdout only; retained results are in [`RESULTS.md`](RESULTS.md) and logs/results elsewhere under `docs/ps1_blackout/`.

From [`RESULTS.md`](RESULTS.md) (CAL01, burnable cells, PR-AUC, RTX 5060 CUDA):

| Target | Deterministic | GPU ensemble (n=300) |
|---|---|---|
| `new_affected_3` | .274 | .290 |
| `new_affected_6` | .405 | .418 |

- Ensemble runtime about 0.05 s per forecast after a 3.5 s warm-up.
- LOCO tuning of scale/stay: held-out mean .328 vs fixed (0.5, 0.9) .340; the best grid cell on all cutoffs was also (0.5, 0.9). Tuning gave no honest gain.
- Sweep found deterministic baseline average of new3/new6 .323; best assimilation combo .331 (within noise), radius >= 3 hurt strongly (.106), per-source weighting was below baseline (.298-.307), and no spread exponent beat 1.0. M1 sits around .32-.33 average and is below the M2 LightGBM model.

## Commands

The docstrings inside these files still show the pre-reorganisation commands (`cd app/ps1 && python ../../m1/...`). The backup folder was renamed in `dab7a7a`. From the current layout, the import paths in `eval_m1.py`, `improve.py`, `tune_loco.py` and `test_m1.py` rely on `app/ps1` being importable; set `PYTHONPATH` while running from `app/ps1`:

```powershell
cd app\ps1
$env:PYTHONPATH = (Get-Location).Path
python ..\..\docs\ps1_blackout\m1_cellular_automaton\eval_m1.py
python ..\..\docs\ps1_blackout\m1_cellular_automaton\tune_loco.py
python ..\..\docs\ps1_blackout\m1_cellular_automaton\improve.py
python -m pytest ..\..\docs\ps1_blackout\m1_cellular_automaton\test_m1.py
```

Requirements: PS1 data extracted to `data/ps1`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, and `torch` (GPU optional but the retained timing used CUDA). `PYTHONPATH` may alternatively be set to `<repo>\app\ps1`.

## Verification in this audit

- `python -m compileall -q ... docs/ps1_blackout/m1_cellular_automaton` passed.
- Tests were not executed: `torch`, `lightgbm` and `pytest` are not installed here, and the PS1 raw CSVs are absent. The retained report says 4 tests passed when run on the original machine.

## Limitations

- CAL01 has one fire and five correlated folds; parameters were tuned on CAL01; no true test set.
- Ensemble is a stochastic spread model with simplified fire physics and jittered parameters; it is not calibrated uncertainty with coverage guarantees.
- M1 alone scores below the M2 learned model; its documented role is a physics prior/ensemble spread source.
- Official metric/output format are unconfirmed (`TODO: confirm`).
- Runtime/device claims (RTX 5060, timings) were reported on the original machine, not re-measured here.

## History

M1 scripts were first backed up in `f32a4ad` (2026-12-22) under `docs/ps1_blackout/code/m1/`, results updated in the same/previous PS1 commits, and renamed to `docs/ps1_blackout/m1_cellular_automaton/` in `dab7a7a`. See `docs/ARCHITECTURE_HISTORY.md`.
