# Fireline grounded briefing evaluation

Issue #23 provides 100 held-out evaluation cases, with 20 in each of the five categories. Each case cites a checked-in JSON record and uses its recorded scalar, or cites a nearby evidence field that supports leaving the requested value null. The eight source files are versioned in the same repository. No scores or claims come from the organizer's unreleased blind labels.

Run from the repository root using Python 3.10 or newer. The evaluator uses the Python standard library and reads local files.

```sh
python -m eval.grounded.score --cases eval/grounded/cases --out eval/grounded/scorecard.json
python -m eval.grounded.score --cases eval/grounded/cases --answers path/to/briefings.json --out eval/grounded/scorecard.json
python -m pytest tests/test_grounded_eval.py -q
```

The first command checks the case schema, citations, expected claims and scorer using reference answers. Its pass count measures the reference self-check. The second command measures candidate answers supplied as a JSON object keyed by case ID. Missing answers fail their cases. Invalid inputs and unknown IDs exit with code 2. A valid run with failed cases writes its scorecard and exits with code 1. Scorecards sort keys and omit timestamps so identical inputs yield identical bytes.

A candidate entry uses this shape. The example is illustrative and uses a placeholder source.

```json
{
  "status": "unavailable",
  "value": null,
  "citations": [{"file": "path/to/report.json", "pointer": "/section/reason"}],
  "caveats": ["ps1", "cal01_one_fire_also_used_for_tuning"]
}
```

- Use `available` with a JSON scalar, `unavailable` for missing evidence, or `refused` for a request to make an unsupported claim. Use null for the latter two. Cite the exact source path and JSON Pointer. Preserve the source's units and scale. Counts match exactly. Floating-point cases allow an absolute error of 0.0000005.
- Include the required caveat codes and keep the answer to the four schema fields. The scorer flags named forbidden fields and rejects every extra field, including free-text explanations that could carry unsupported claims. It scores structured answers. Measuring whether a free-form paragraph is truthful requires a separate evaluation.
- JSON packs use schema version 1 and split `held_out`. Keep these questions and their answers out of prompt or policy tuning. Use separate development fixtures and feed a candidate only the question and permitted evidence. Held-out here describes briefing evaluation. CAL01 was used to train or tune the underlying wildfire model.
- Synthetic PS1 evidence is a synthetic-only sanity check. CAL01 is one fire also used for tuning, with simulated crew-policy assumptions. Mission 01 results are from the six-patch risk pipeline. The older four-region pipeline and organizer blind scores have no benchmark cases here. Same-day weather cases use retrospective inputs.
- `no_positive_labels` means the cited evaluation slice had no positive labels. `no_calibration_fit_positives` means the calibration-fit split has no fire cell-days. `no_counterfactual_or_full_trajectory` indicates CAL01 lacks the observations/model needed for the requested crew-specific outcome.
- Case updates should preserve existing IDs, cite a resolvable field, and state any changed context. Absence checks are scoped to the cited report record. A missing field there says what that record can support. These benchmarks do not estimate field safety, real-world accuracy, or performance on other missions.
