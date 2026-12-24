# M7 synthetic spread comparison

## Three-run decision · synthetic only

**Keep M7 experimental and outside replay.** The refitted blend ranked spread higher than raw M7 at both horizons on the predeclared standard packets. M7 missed the required +0.020 PR-AUC gain and the strict majority of eligible fires in every run. The existing #14 registry record stays `skip` with no plugin. No registration change is proposed.

[All models, intervals, win counts and damage levels](FOLLOWUP_SCORES.md) · [Predeclared rules](FOLLOWUP.md) · [Per-fire scores and reliability bins](../outputs/neural_spread_followup.json) · [Commands, validation and work log](CHAITYANYASOLVING.md) · [Implementation](ARCHITECTURE.md)

| Synthetic standard packets | M7 (919,796) PR-AUC | Best comparator PR-AUC | M7 gain [paired 95% CI] | M7 wins by run | Wins overall |
|---|---:|---:|---|---|---:|
| 30 minutes | 0.094894 | 0.104449 | −0.009555 [−0.039179, +0.008754] | 1/7, 3/8, 8/10 | 12/25 |
| 60 minutes | 0.178208 | 0.200047 | −0.021839 [−0.056052, +0.001833] | 1/7, 2/8, 4/10 | 7/25 |

The blend tied its calibrated version at 30 minutes and led outright at 60. The width-44 U-Net (917,976 parameters) also ranked ahead of M7 at 0.101726 / 0.190060. For burning now, the blend led M7 0.355573 to 0.316082. For affected now, M7 led the blend 0.747535 to 0.741288, just below width 44 at 0.747734.

**No single fire reverses the pooled result.** Dropping any one eligible fire leaves M7’s mean spread margin between −0.011037 and −0.007052 at 30 minutes and between −0.024700 and −0.019077 at 60. Run 2 alone favored M7 at both horizons. Both hierarchical intervals include zero. The evidence fails the promotion rule without establishing a universal ranking. Only three independent refits inform between-run uncertainty.

Each run used ten whole training fires, four separate validation fires and ten test fires. Five test fires had no positive burning or new spread observations (`0:SYN047`, `0:SYN048`, `0:SYN052`, `1:SYN044`, `1:SYN053`). Their PR-AUCs for those targets are null. All 30 contributed affected PR-AUC and all Brier scores. Fire means weight eligible fires equally. Each simulator run shares the organizer map and assumptions. These scores provide **no real-fire evidence**. CAL01 was used for tuning elsewhere and its earlier one-fire check was neither repeated nor pooled.

### Calibration and sensor damage

| Synthetic standard packets | 30 min Brier | 60 min Brier | 30 min ECE | 60 min ECE |
|---|---:|---:|---:|---:|
| M7 (919,796) | 0.008064 | 0.015706 | 0.006492 | 0.012196 |
| M7 + Platt (919,796) | 0.007981 | 0.015472 | 0.003098 | 0.005652 |
| Refitted blend | 0.007953 | 0.015440 | 0.002188 | 0.005564 |
| Blend + Platt | 0.007992 | 0.015556 | 0.002971 | 0.006671 |

Validation-only Platt calibration passed the standard-packet rule for M7 on all four targets. The largest PR-AUC decrease was under 0.00004. Keep it as an experimental candidate only. Additional blend calibration worsened Brier and ECE on **every** target and is rejected. Even calibrated M7 had higher spread Brier than the raw blend.

| Synthetic packets | M7 (919,796) spread PR-AUC, 30 / 60 min | Blend PR-AUC | M7 spread Brier | Blend Brier |
|---|---|---|---|---|
| Light | 0.082419 / 0.157549 | 0.078495 / 0.154236 | 0.008254 / 0.016420 | 0.008076 / 0.015850 |
| Heavy | 0.043095 / 0.090614 | 0.041253 / 0.082542 | 0.008736 / 0.018461 | 0.008324 / 0.016883 |

Under both damage levels raw M7 ranked spread above the blend but had higher probability error. Under heavy damage even zero-spread persistence had lower Brier (0.008490 / 0.017570). Applying the standard M7 calibrator to heavy damage increased affected-now Brier from 0.062083 to 0.072500 and reduced PR-AUC from 0.446267 to 0.432863. These stress tests cannot substitute for the primary comparison.

The full CUDA run took **11,603.902 seconds** on an NVIDIA GeForce RTX 5060 Laptop GPU. The following sections preserve the two older studies on different splits. Their scores are historical and do not enter this decision.

## Final bounded improvement attempt · synthetic only

**Failed; M7 stays `skip` and experimental, replay unchanged.** The predeclared
[validation-selected checkpoint attempt](IMPROVEMENT.md) ran on
`NVIDIA GeForce RTX 4060 Laptop GPU` (CUDA, torch 2.11.0+cu130, 1,010.792 s)
without reading CAL01 or tuning on test fires. It selected milestones 300 / 300
/ 450 on validation fires per run.

| Standard synthetic test fires | Improved M7 PR-AUC | Best comparator (trained_blend) | Gain [95% paired CI] | Wins by run | Brier new / comp | ECE new / comp |
|---|---:|---:|---|---|---:|---:|
| 30 min | 0.112153 | 0.104449 | +0.007704 [−0.002250, +0.016082] | 5/7, 6/8, 8/10 (19/25) | 0.007873 / 0.007953 | 0.005154 / 0.002188 |
| 60 min | 0.199201 | 0.200047 | −0.000846 [−0.015856, +0.012870] | 3/7, 3/8, 6/10 (12/25) | 0.015064 / 0.015440 | 0.007006 / 0.005564 |

The 30-minute gain did not reach +0.020; the 60-minute gain was negative. Full
per-run choices, intervals, leave-one-fire-out margins and reliability are in
[`neural_spread_improvement.json`](../outputs/neural_spread_improvement.json).
All numbers are synthetic-only simulator evidence, never real-fire or PS1/CAL01
evidence.

### Ranked research follow-ups (also negative on gate)

- **Rank 1 — OneCycleLR + EMA(0.99) over 1,000 steps**
  ([protocol](SCHEDULE_EMA.md), [JSON](../outputs/neural_spread_schedule_ema.json)):
  30/60 min PR-AUC **0.114469 / 0.207577** vs blend 0.104449 / 0.200047
  (gains +0.010020 / +0.007529; wins 20/25 and 15/25). Below +0.020 and
  60-min run 1 lacked majority. This is the best M7 result so far, but still
  fails the gate and remains synthetic-only.
- **Rank 2 — prevalence-weighted BCE + masked soft-Dice + spread head weights**
  ([protocol](LOSS_WEIGHTING.md), [JSON](../outputs/neural_spread_loss_weighting.json)):
  30/60 min **0.107825 / 0.193875** (gains +0.003376 / −0.006172, 14/25 and
  10/25 wins) with much worse calibration (Brier 0.015013/0.026325, ECE
  0.027960/0.039312). Rejected.
- **Rank 3 — full 64×64 training windows with reflect-pad random shift**
  ([protocol](FULL_GRID.md), [JSON](../outputs/neural_spread_full_grid.json)):
  30/60 min **0.111399 / 0.198887** (gains +0.006950 / −0.001160, 18/25 and
  11/25 wins; Brier 0.007942/0.015266, ECE 0.008555/0.012951). Rejected.

## Historical expanded evaluation · #25

**Keep M7 experimental.** On standard packets, raw M7 ranked spread better than the size control and the refitted blend at both horizons. This time no single positive fire explains the mean advantage. The blend still ranked active burning better (0.371450 versus 0.356437). Under heavy damage, M7's spread Brier was worse than simply predicting no new spread. No registry entry is proposed.

[Full per-fire tables, means, win counts and ranges](EXPANDED.md) · [Protocol](ARCHITECTURE.md) · [Machine-readable results](../outputs/neural_spread_expanded.json) · [Work log](CHAITYANYASOLVING.md)

### Main comparison

All ten predictor variants used the same eight synthetic test fires, of which seven had spread positives. These numbers describe ensembles. Parameter counts are per paired member. All Brier means include SYN019, whose active-burning and spread PR-AUC values are undefined.

| Standard packets | PR-AUC 30 min | PR-AUC 60 min | Brier 30 min | Brier 60 min |
|---|---:|---:|---:|---:|
| M7 (919,796) | 0.115689 | 0.215620 | 0.007784 | 0.015055 |
| U-Net 44 (917,976) | 0.110378 | 0.200527 | 0.007813 | 0.015236 |
| U-Net 32 (491,364) | 0.109604 | 0.196186 | 0.008320 | 0.016567 |
| Native CNN + blend affected | 0.107834 | 0.192093 | 0.015150 | 0.027641 |
| Refitted blend | 0.101678 | 0.194165 | 0.007923 | 0.015560 |
| Persistence | 0.009622 | 0.020140 | 0.008419 | 0.017622 |
| Distance | 0.019170 | 0.035851 | 0.011198 | 0.031162 |
| Physics | 0.016740 | 0.035444 | 0.015923 | 0.043530 |
| M7 + Platt | 0.115689 | 0.215620 | 0.007770 | 0.015043 |
| Blend + Platt | 0.101678 | 0.194119 | 0.007967 | 0.015567 |

Against width 44, M7 won 6/7 and 7/7 fires on 30- and 60-minute PR-AUC. Removing any one eligible fire left average margins of +0.001222 to +0.007826 and +0.011369 to +0.017584. Against the refitted blend, M7 won 5/7 and 6/7, with corresponding ranges of +0.011155 to +0.017794 and +0.015689 to +0.027186. Individual M7 training seeds varied substantially. Their 60-minute PR-AUC ranged from 0.138477 to 0.221188 (sample SD 0.033448). The experiment does not establish significance across new terrains or training splits.

### Calibration and sensor damage

The extra Platt maps used SYN010–013 only. With standard packets **M7 passed** the four-target rule. Each Brier mean fell and the largest PR-AUC decrease was below 0.000001. Pooled spread ECE fell from 0.003744 to 0.000764 at 30 minutes and from 0.006226 to 0.001328 at 60 minutes. Keep the calibrated variant as a standard-condition experimental candidate. **Reject the extra blend calibration** under this rule. It improved both current-state Brier scores but worsened both spread Brier scores.

| Packet condition | Raw M7 PR-AUC 30 / 60 | Raw M7 Brier 30 / 60 | Calibrated M7 Brier 30 / 60 | Refitted blend PR-AUC 30 / 60 |
|---|---|---|---|---|
| Standard | 0.115689 / 0.215620 | 0.007784 / 0.015055 | 0.007770 / 0.015043 | 0.101678 / 0.194165 |
| Light | 0.097929 / 0.187326 | 0.007904 / 0.015459 | 0.007892 / 0.015664 | 0.072121 / 0.144629 |
| Heavy | 0.049480 / 0.091851 | 0.008652 / 0.018307 | 0.008526 / 0.019042 | 0.049687 / 0.088248 |

Do not apply the standard calibration universally. At 60 minutes it increased M7 Brier under both damage conditions. Under heavy damage, even the uncalibrated M7 exceeded persistence error (0.008419 / 0.017622). A low persistence Brier is possible because positives are rare. Persistence has no spread ranking signal. The [full score tables](EXPANDED.md) show ECE, strict wins and per-fire variation under all conditions.

### Secondary CAL01 check

The frozen synthetic-trained M7 was evaluated once. In burning / affected / new 30 / new 60 order, PR-AUC was **0.262594 / 0.960318 / 0.146848 / 0.226405** and Brier was **0.061037 / 0.087169 / 0.043055 / 0.078329**. CAL01 is one organizer scenario used for tuning elsewhere. It was excluded from these model fits, calibration and synthetic aggregates. The synthetic generator shares assumptions with the pipeline. Neither result establishes real-world performance.

### Execution and checks

All four requested commands exited 0. Evaluation used the RTX 5060 Laptop GPU with CUDA 13.4, Python 3.14.10 and torch 2.15.0+cu134. The pinned CPU installation (Python 3.12.16, torch 2.11.0+cpu) ran the tests. No dependency files changed. Runtime was **3,571.235 seconds**. Full test results were **112 passed, 11 warnings**. The focused suite passed 11 tests. Compilation was silent.

Independent aggregation checked all 960 model/condition/fire/target records, 240 means, 216 paired comparisons, 48 pooled ECE summaries and 24 seed summaries. All matched. The earlier [six-training-fire report](../outputs/neural_spread.json) remains unchanged.

<details>
<summary>Commands and output (local environment paths abbreviated)</summary>

```text
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
python -m app.ps1.neural_spread.evaluate --data data/ps1 --seed 0 --steps 600 --members 5 --expanded --cal01 --out docs/ps1_blackout/outputs/neural_spread_expanded.json
{"train": ["SYN000", "SYN001", "SYN002", "SYN003", "SYN004", "SYN005", "SYN006", "SYN007", "SYN008", "SYN009"], "validation": ["SYN010", "SYN011", "SYN012", "SYN013"], "test": ["SYN014", "SYN015", "SYN016", "SYN017", "SYN018", "SYN019", "SYN020", "SYN021"], "seed": 0, "seeds": [0, 1, 2, 3, 4], "cutoffs": [18, 30, 42, 54, 66], "steps_per_seed": 600, "batch": 16, "crop": 40, "learning_rate": 0.002, "model_class": "ResNet18UNet", "width": 16, "comparator": "models.make_unet (four heads)", "blend_config": {"bag": 5, "lgb_trees": 300, "et_trees": 300, "mlp_epochs": 40, "cnn_seeds": 5, "cnn_steps": 600}, "device": "cuda", "cuda_available": true, "device_name": "NVIDIA GeForce RTX 5060 Laptop GPU", "torch_version": "2.15.0+cu134", "cuda_version": "13.4", "python": "3.14.10", "versions": {"numpy": "2.5.4", "pandas": "3.1.2", "lightgbm": "4.7.0", "scikit-learn": "1.10.0", "scipy": "1.18.1"}}
  out-of-fold 1/10
  out-of-fold 2/10
  out-of-fold 3/10
  out-of-fold 4/10
  out-of-fold 5/10
  out-of-fold 6/10
  out-of-fold 7/10
  out-of-fold 8/10
  out-of-fold 9/10
  out-of-fold 10/10
  out-of-fold 1/10
  out-of-fold 2/10
  out-of-fold 3/10
  out-of-fold 4/10
  out-of-fold 5/10
  out-of-fold 6/10
  out-of-fold 7/10
  out-of-fold 8/10
  out-of-fold 9/10
  out-of-fold 10/10
  out-of-fold 1/10
  out-of-fold 2/10
  out-of-fold 3/10
  out-of-fold 4/10
  out-of-fold 5/10
  out-of-fold 6/10
  out-of-fold 7/10
  out-of-fold 8/10
  out-of-fold 9/10
  out-of-fold 10/10
  out-of-fold 1/10
  out-of-fold 2/10
  out-of-fold 3/10
  out-of-fold 4/10
  out-of-fold 5/10
  out-of-fold 6/10
  out-of-fold 7/10
  out-of-fold 8/10
  out-of-fold 9/10
  out-of-fold 10/10
Full blend fitted. Building paired grids.
small_unet_4head seed 0 complete (491364 parameters)
small_unet_4head seed 1 complete (491364 parameters)
small_unet_4head seed 2 complete (491364 parameters)
small_unet_4head seed 3 complete (491364 parameters)
small_unet_4head seed 4 complete (491364 parameters)
unet_w44 seed 0 complete (917976 parameters)
unet_w44 seed 1 complete (917976 parameters)
unet_w44 seed 2 complete (917976 parameters)
unet_w44 seed 3 complete (917976 parameters)
unet_w44 seed 4 complete (917976 parameters)
m7 seed 0 complete (919796 parameters)
m7 seed 1 complete (919796 parameters)
m7 seed 2 complete (919796 parameters)
m7 seed 3 complete (919796 parameters)
m7 seed 4 complete (919796 parameters)
Fitting calibration on validation fires
Scoring standard damage on 8 held-out fires
Scoring light damage on 8 held-out fires
Scoring heavy damage on 8 held-out fires
Scoring frozen M7 once on CAL01
persistence {'burning_now': 0.03708191485879662, 'affected_now': 0.11310488287988915, 'new_affected_3': 0.009621740727139184, 'new_affected_6': 0.020139551964744765} {'burning_now': 0.025469151670951158, 'affected_now': 0.13654241645244214, 'new_affected_3': 0.008419023136246786, 'new_affected_6': 0.017622107969151674}
distance {'burning_now': 0.03708191485879662, 'affected_now': 0.11310488287988915, 'new_affected_3': 0.01917023857904741, 'new_affected_6': 0.0358513670877877} {'burning_now': 0.025469151670951158, 'affected_now': 0.13654241645244214, 'new_affected_3': 0.011197646838953905, 'new_affected_6': 0.031162475334487107}
trained_blend {'burning_now': 0.37144950722683684, 'affected_now': 0.7878670985464888, 'new_affected_3': 0.10167793573510994, 'new_affected_6': 0.19416542929884995} {'burning_now': 0.017488170439360157, 'affected_now': 0.020520830689373347, 'new_affected_3': 0.00792267785601877, 'new_affected_6': 0.015560315416577606}
physics_baseline {'burning_now': 0.06485424609731419, 'affected_now': 0.5684960050125814, 'new_affected_3': 0.016740065165113466, 'new_affected_6': 0.03544411443152656} {'burning_now': 0.04657788551970589, 'affected_now': 0.1801145114422633, 'new_affected_3': 0.01592272841719821, 'new_affected_6': 0.043529820419526015}
native_cnn_with_blend_affected {'burning_now': 0.3249170312085027, 'affected_now': 0.7900794278462808, 'new_affected_3': 0.10783439201296585, 'new_affected_6': 0.1920931830352001} {'burning_now': 0.03121353606394027, 'affected_now': 0.025778868046308526, 'new_affected_3': 0.015149764124903785, 'new_affected_6': 0.027640773112506886}
small_unet_4head {'burning_now': 0.32851006162209145, 'affected_now': 0.7987158063391828, 'new_affected_3': 0.10960435067995393, 'new_affected_6': 0.19618647512043097} {'burning_now': 0.018360173807018404, 'affected_now': 0.01851299072515173, 'new_affected_3': 0.008319705966115474, 'new_affected_6': 0.01656719739433117}
unet_w44 {'burning_now': 0.3378486965139343, 'affected_now': 0.7999603042828916, 'new_affected_3': 0.11037797382120193, 'new_affected_6': 0.20052692934223248} {'burning_now': 0.017524556680969087, 'affected_now': 0.017361181331420457, 'new_affected_3': 0.007812813597824767, 'new_affected_6': 0.0152359517068296}
m7 {'burning_now': 0.3564371384041409, 'affected_now': 0.806475390841056, 'new_affected_3': 0.11568868583202041, 'new_affected_6': 0.21562015704453422} {'burning_now': 0.01792897833799091, 'affected_now': 0.018403416673957736, 'new_affected_3': 0.007784440944105319, 'new_affected_6': 0.015055199096382067}
m7_platt {'burning_now': 0.35643713700399365, 'affected_now': 0.8065305648919727, 'new_affected_3': 0.11568868498714688, 'new_affected_6': 0.21561963349058816} {'burning_now': 0.01736095069173707, 'affected_now': 0.016830019931832994, 'new_affected_3': 0.007770387930586009, 'new_affected_6': 0.01504331021942839}
trained_blend_platt {'burning_now': 0.37144950722683684, 'affected_now': 0.7877042722657257, 'new_affected_3': 0.10167793573510994, 'new_affected_6': 0.19411874451614688} {'burning_now': 0.01743151796299651, 'affected_now': 0.020490296838701044, 'new_affected_3': 0.007967112475085419, 'new_affected_6': 0.015567007757555668}
neural_spread_expanded.json runtime_seconds=3571.235

$env:PYTEST_ADDOPTS = "-p no:cacheprovider"
python -m pytest tests/test_neural_spread.py -q
...........                                                              [100%]
11 passed in 19.55s

python -m pytest tests -q
........................................................................ [ 64%]
........................................                                 [100%]
============================== warnings summary ===============================
..\auditenv\Lib\site-packages\fastapi\testclient.py:1
  <env>\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
    from starlette.testclient import TestClient as TestClient  # noqa

<frozen importlib._bootstrap>:488
  <frozen importlib._bootstrap>:488: DeprecationWarning: builtin type SwigPyPacked has no __module__ attribute

<frozen importlib._bootstrap>:488
  <frozen importlib._bootstrap>:488: DeprecationWarning: builtin type SwigPyObject has no __module__ attribute

<frozen importlib._bootstrap>:488
  <frozen importlib._bootstrap>:488: DeprecationWarning: builtin type swigvarlink has no __module__ attribute

tests/test_risk_trust.py::test_platt_calibration_improves_miscalibrated_scores
tests/test_risk_trust.py::test_trust_layer_end_to_end_synthetic
tests/test_risk_trust.py::test_coverage_by_trust_both_methods_and_empty_subsets
tests/test_risk_trust.py::test_trust_layer_low_support_and_group_flags
tests/test_risk_trust.py::test_trust_layer_low_support_and_group_flags
tests/test_risk_trust.py::test_synthetic_selftest_is_labelled_and_complete
tests/test_risk_trust.py::test_build_report_missing_data_is_explicit
  <env>\Lib\site-packages\sklearn\linear_model\_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
    warnings.warn(depr_msg, FutureWarning)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
112 passed, 11 warnings in 123.91s (0:02:03)

python -m compileall -q app/ps1/neural_spread
```

</details>

## Original six-train, four-test run

The following sections describe the original split at commit `47cc73e`. They use different test fires and cannot be compared directly to the expanded means.

**Keep M7 experimental.** M7 led mean average precision on all four targets in this run. The advantage over the matched U-Net was just 0.000961 at 30 minutes and 0.006878 at 60 minutes. The refitted blend gave lower Brier error for both spread horizons. The matched U-Net also gave marginally lower affected-state Brier error than M7.

Only three of the four held-out fires contributed spread positives. At 30 minutes M7 beat the matched U-Net on SYN007 and lost on SYN008 and SYN009. At 60 minutes M7 beat the refitted blend only on SYN009, where its PR-AUC was 0.256784 versus 0.17413 for the blend. That one fire was enough to reverse the mean comparison. No registry or replay change is recommended from this split.

These are synthetic fires sharing our simulator assumptions. They provide no real-fire validation. CAL01 remains one fire also used for tuning, with optimistic scores. This experiment used neither its truth nor its saved weights. No blind scores are inferred.

## Mean PR-AUC (higher is better)

| Model | Burning | Affected | New 30 min | New 60 min |
|---|---:|---:|---:|---:|
| M7 | 0.341980 | 0.777133 | 0.111872 | 0.199368 |
| Matched small U-Net | 0.331503 | 0.748073 | 0.110910 | 0.192489 |
| Native CNN + blend affected | 0.327186 | 0.696884 | 0.098042 | 0.193397 |
| Refitted blend | 0.339509 | 0.689864 | 0.090826 | 0.184483 |
| Physics fallback | 0.067942 | 0.640690 | 0.017464 | 0.036078 |

## Mean Brier (lower is better)

| Model | Burning | Affected | New 30 min | New 60 min |
|---|---:|---:|---:|---:|
| M7 | 0.016577 | 0.016749 | 0.007191 | 0.015286 |
| Matched small U-Net | 0.017103 | 0.016747 | 0.007523 | 0.015375 |
| Native CNN + blend affected | 0.022881 | 0.019177 | 0.010773 | 0.020263 |
| Refitted blend | 0.016761 | 0.020182 | 0.007098 | 0.014721 |
| Physics fallback | 0.044571 | 0.174172 | 0.014725 | 0.042572 |

## M7 by held-out fire

Each column lists burning, affected, 30-minute spread and 60-minute spread in that order. Counts are cell-checkpoint observations.

| Fire | Positive observations | M7 PR-AUC | M7 Brier |
|---|---|---|---|
| SYN006 | 0 / 5 / 0 / 0 | null / 0.403297 / null / null | 0.000678 / 0.002399 / 0.000316 / 0.001473 |
| SYN007 | 943 / 3032 / 299 / 674 | 0.378324 / 0.934912 / 0.099818 / 0.176400 | 0.036254 / 0.031928 / 0.014436 / 0.030778 |
| SYN008 | 396 / 1086 / 179 / 387 | 0.366059 / 0.882009 / 0.082040 / 0.164918 | 0.015575 / 0.015551 / 0.008843 / 0.018451 |
| SYN009 | 332 / 1256 / 105 / 212 | 0.281558 / 0.888314 / 0.153756 / 0.256784 | 0.013802 / 0.017116 / 0.005167 / 0.010441 |

SYN006 contributes only to affected PR-AUC and to all four Brier means. SYN007–009 have positives for every target. Among the training fires only SYN002 lacks active-burning and spread positives. See [full precision scores, counts and configuration](../outputs/neural_spread.json) and [training protocol](ARCHITECTURE.md).

## Verification and environment

- Based on main at `f62e2fc`. The ignored organizer inputs were restored locally from the archived PS1 release. No dataset, checkpoint, downloaded weights or model registry changes are included.
- The run trained on SYN000–005 and tested SYN006–009, with 67 feature channels and five checkpoints per fire. The matched networks each used five seeds and 600 updates per seed. The native CNN has only three heads. The affected estimate in its comparison comes from the blend and is subsequently constrained by CNN burning.
- All 80 model/fire/target records matched the archived evaluation's row and positive counts. Independent per-fire averaging reproduced all 40 reported means to within 1e-12. Physics PR-AUC and Brier matched the archive exactly. The blend was refitted and its results differ slightly from the archive. All comparisons here use the current run.
- CUDA training ran on NVIDIA GeForce RTX 5060 Laptop GPU with Python 3.14.10 and PyTorch 2.15.0+cu134 (CUDA 13.4). The locally available pinned PyTorch 2.11.0+cpu build had no CUDA. Tests ran with that pinned CPU build on Python 3.12.16. No dependency files changed. Training runtime was 1142.071 seconds. Both environments used OMP_NUM_THREADS=4 and OPENBLAS_NUM_THREADS=1.
- Commands below ran from the repository root. All exited 0. Pytest cache and automatic bytecode writes were disabled. Local absolute environment paths in warnings are shortened to `<env>`.

<details>
<summary>Validation commands and output</summary>

```text
python -m pytest tests/test_neural_spread.py -q
.....                                                                    [100%]
5 passed in 31.71s

python -m pytest tests -q
........................................................................ [ 67%]
..................................                                       [100%]
============================== warnings summary ===============================
..\auditenv\Lib\site-packages\fastapi\testclient.py:1
  <env>\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
    from starlette.testclient import TestClient as TestClient  # noqa

<frozen importlib._bootstrap>:488
  <frozen importlib._bootstrap>:488: DeprecationWarning: builtin type SwigPyPacked has no __module__ attribute

<frozen importlib._bootstrap>:488
  <frozen importlib._bootstrap>:488: DeprecationWarning: builtin type SwigPyObject has no __module__ attribute

<frozen importlib._bootstrap>:488
  <frozen importlib._bootstrap>:488: DeprecationWarning: builtin type swigvarlink has no __module__ attribute

tests/test_risk_trust.py::test_platt_calibration_improves_miscalibrated_scores
tests/test_risk_trust.py::test_trust_layer_end_to_end_synthetic
tests/test_risk_trust.py::test_coverage_by_trust_both_methods_and_empty_subsets
tests/test_risk_trust.py::test_trust_layer_low_support_and_group_flags
tests/test_risk_trust.py::test_trust_layer_low_support_and_group_flags
tests/test_risk_trust.py::test_synthetic_selftest_is_labelled_and_complete
tests/test_risk_trust.py::test_build_report_missing_data_is_explicit
  <env>\Lib\site-packages\sklearn\linear_model\_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
    warnings.warn(depr_msg, FutureWarning)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
106 passed, 11 warnings in 132.89s (0:02:12)

python -m compileall -q app/ps1/neural_spread
```

Compileall produced no output.

</details>

<details>
<summary>Training and evaluation command and output</summary>

```text
python -m app.ps1.neural_spread.evaluate --data data/ps1 --seed 0 --steps 600 --members 5
{"train": ["SYN000", "SYN001", "SYN002", "SYN003", "SYN004", "SYN005"], "test": ["SYN006", "SYN007", "SYN008", "SYN009"], "seed": 0, "seeds": [0, 1, 2, 3, 4], "cutoffs": [18, 30, 42, 54, 66], "steps_per_seed": 600, "batch": 16, "crop": 40, "learning_rate": 0.002, "model_class": "ResNet18UNet", "width": 16, "comparator": "models.make_unet (four heads)", "blend_config": {"bag": 5, "lgb_trees": 300, "et_trees": 300, "mlp_epochs": 40, "cnn_seeds": 5, "cnn_steps": 600}, "device": "cuda", "cuda_available": true, "device_name": "NVIDIA GeForce RTX 5060 Laptop GPU", "torch_version": "2.15.0+cu134", "cuda_version": "13.4", "python": "3.14.10", "versions": {"numpy": "2.5.4", "pandas": "3.1.2", "lightgbm": "4.7.0", "scikit-learn": "1.10.0", "scipy": "1.18.1"}}
  out-of-fold 1/6
  out-of-fold 2/6
  out-of-fold 3/6
  out-of-fold 4/6
  out-of-fold 5/6
  out-of-fold 6/6
  out-of-fold 1/6
  out-of-fold 2/6
  out-of-fold 3/6
  out-of-fold 4/6
  out-of-fold 5/6
  out-of-fold 6/6
  out-of-fold 1/6
  out-of-fold 2/6
  out-of-fold 3/6
  out-of-fold 4/6
  out-of-fold 5/6
  out-of-fold 6/6
  out-of-fold 1/6
  out-of-fold 2/6
  out-of-fold 3/6
  out-of-fold 4/6
  out-of-fold 5/6
  out-of-fold 6/6
small_unet seed 0 complete
small_unet seed 1 complete
small_unet seed 2 complete
small_unet seed 3 complete
small_unet seed 4 complete
ResNet18UNet seed 0 complete
ResNet18UNet seed 1 complete
ResNet18UNet seed 2 complete
ResNet18UNet seed 3 complete
ResNet18UNet seed 4 complete
trained_blend {'burning_now': 0.33950912253631405, 'affected_now': 0.689863927099896, 'new_affected_3': 0.09082566005414906, 'new_affected_6': 0.18448344917497084} {'burning_now': 0.016760692747115682, 'affected_now': 0.020182072763875285, 'new_affected_3': 0.00709839810686636, 'new_affected_6': 0.014720510295584945}
physics_baseline {'burning_now': 0.06794249606850368, 'affected_now': 0.640689542706835, 'new_affected_3': 0.017464431134194307, 'new_affected_6': 0.0360777834040897} {'burning_now': 0.04457116316393424, 'affected_now': 0.1741720607064463, 'new_affected_3': 0.014724608048799903, 'new_affected_6': 0.04257162631735725}
native_cnn_with_blend_affected {'burning_now': 0.32718629772680663, 'affected_now': 0.6968841785733322, 'new_affected_3': 0.09804241403491071, 'new_affected_6': 0.19339652382567832} {'burning_now': 0.022880507043842445, 'affected_now': 0.0191774815341839, 'new_affected_3': 0.010772956313953896, 'new_affected_6': 0.02026274816436579}
small_unet_4head {'burning_now': 0.3315033106274821, 'affected_now': 0.748072948418335, 'new_affected_3': 0.11091020103590406, 'new_affected_6': 0.19248941380085904} {'burning_now': 0.017102770504595376, 'affected_now': 0.016747282893934783, 'new_affected_3': 0.007522937450199288, 'new_affected_6': 0.015375110748740548}
m7 {'burning_now': 0.341980484481684, 'affected_now': 0.7771329871959727, 'new_affected_3': 0.11187152661939737, 'new_affected_6': 0.19936760599517436} {'burning_now': 0.016577229430768652, 'affected_now': 0.016748566885400443, 'new_affected_3': 0.007190561401044628, 'new_affected_6': 0.015285687098960112}
docs/ps1_blackout/outputs/neural_spread.json runtime_seconds=1142.071
```

</details>
