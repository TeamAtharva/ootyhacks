# Combining models in Fireline

This is the decision record for model combinations. Results are from the retained research record and are not claims about an unrun combination.

## Summary

| Question | Decision |
|---|---|
| Combine data columns in one model? | Yes. The daily 1 km table combines weather/FWI, terrain, land cover, roads/villages and recent fire history. |
| Pool regions into one model? | Yes for a transfer baseline, with separate per-region results and a fire-history comparison. |
| Chain stages? | Yes. Risk feeds crew placement and observed fire feeds the spread scenario. |
| Blend LightGBM and XGBoost? | No for the demo. A 50:50 blend improved one pilot's AP but did not improve the patrol-recall decision enough to justify more inference and harder explanations. |
| Combine a spread automaton with U-Net residuals? | Not yet measured fairly. An automaton-plus-LightGBM correction tested locally and lost to persistence and buffer baselines. |

## Risk data ablation

The Nilgiris test (2023-2025) measured fire cells caught in the daily top 5%:

| Inputs | Caught |
|---|---|
| FWI only | 6% |
| Fire history | 28% |
| + weather | 15% |
| + terrain | 16% |
| + land cover | 27% |
| + roads and villages | 29% |
| + past seasons | 32% |
| + fires in last 3 days | 46% |

Only information known before the target day may enter the model. Target-day FIRMS detections are labels, not features.

## Pooling and transfer

One transfer baseline pooled the four Indian regions for training and was scored on held-out regions:

| Region | Pooled model top-5% recall | Fire-history baseline |
|---|---|---|
| Nilgiris | 34.7% | 26.7% |
| Uttarakhand | 24.2% | 10.4% |
| Central India | 27.3% | 14.6% |
| Mizoram | 21.5% | 16.3% |

The pooled model beat fire history in all four regions, but it is not evidence for six-biome or cross-continent transfer. Its own-region fire-history features remain inputs.

## Ensemble pilots

Nilgiris validation, not a production benchmark:

| Model | Average precision | Top-5% recall |
|---|---|---|
| LightGBM | 0.00712 | 37.6% |
| XGBoost | 0.00897 | 37.0% |
| LightGBM + XGBoost | 0.01016 | 37.6% |
| LightGBM + logistic | 0.00668 | 39.9% |

The pooled-region blend did not provide a stable patrol-recall gain. It would also double inference and complicate SHAP explanations. Decision: ship one LightGBM and keep the blend rows as benchmark evidence.

## Physics + ML spread

The intended hybrid is `logit(p) = logit(p_automaton) + U-Net(x)`. It has not been measured fairly. Local evidence:

| Spread model | IoU |
|---|---|
| 200 m buffer | 0.172 |
| Persistence | 0.167 |
| Cellular automaton | 0.155 |
| Automaton + LightGBM correction | 0.106 |

The hybrid should be promoted only after a matched NDWS or local validation beats both persistence/buffer and an independent learned baseline.

## Crew planners

Crew plans are compared rather than blended:

| Plan | Real fires reached within 45 min | Mean damage |
|---|---|---|
| Greedy | 47% | 94.0 |
| CVaR | 34-41% | 103.9-107.2 |

Use greedy for the demonstration until CVaR wins on held-out real-event and scenario metrics.

## Future evidence rules

1. Select blend weights only from out-of-fold validation, never test years.
2. Calibrate after blending on separate validation data.
3. Require stable patrol recall across regions and time blocks.
4. Keep matched labels and baselines for spread combinations.
5. Preserve negative results when a more complex model loses.
