"""Fire-level statistics and validation-only calibration for the M7 experiment."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from .model import TARGETS

METRICS = ("pr_auc", "brier")
AP_TOLERANCE = .005


def descriptive(values):
    valid = [v for v in values if v is not None]
    if not valid:
        return dict(n=0, mean=None, sd=None, minimum=None, maximum=None)
    return dict(n=len(valid), mean=float(np.mean(valid)),
                sd=float(np.std(valid, ddof=1)) if len(valid) > 1 else None,
                minimum=float(min(valid)), maximum=float(max(valid)))


def compare(models):
    """Ranges are observed fire ranges. Count only strict paired improvements."""
    reference = models["m7"]["fires"]
    for tag, summary in models.items():
        stats = {}
        for target in TARGETS:
            pairs = [(reference[f][target], summary["fires"][f][target]) for f in reference]
            stats[target] = {"positive_fires": sum(a["positives"] > 0 for a, _ in pairs)}
            for metric in METRICS:
                vals = [(a[metric], b[metric]) for a, b in pairs if a[metric] is not None]
                if any(b is None for _, b in vals):
                    raise ValueError("inconsistent comparator support")
                row = descriptive([b for _, b in vals])
                if tag != "m7":
                    sign = 1 if metric == "pr_auc" else -1
                    delta = [(a - b) * sign for a, b in vals]
                    row["m7_wins"] = sum(v > 0 for v in delta)
                    row["ties"] = sum(v == 0 for v in delta)
                    # Positive paired margin means M7 is better for either metric.
                    row["m7_margin"] = descriptive(delta)
                    loo = [(sum(delta) - v) / (len(delta) - 1) for v in delta] if len(delta) > 1 else []
                    row["leave_one_fire_out_margin_range"] = [min(loo), max(loo)] if loo else None
                stats[target][metric] = row
        summary["across_fires"] = stats


def _logits(p):
    return logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))


def fit_platt(pred, truth, validation, test):
    """Fit monotone logistic maps on validation rows only. No tuning on test labels."""
    import forecast_eval
    if not validation or set(validation) & set(test):
        raise ValueError("validation and test must be disjoint")
    if set(pred.scenario_id) != set(validation) or set(truth.scenario_id) != set(validation):
        raise ValueError("expected only validation fires")
    fitted = {}
    for target, p, y in forecast_eval._pairs(pred, truth):
        if np.unique(y).size < 2:
            fitted[target] = None
            continue
        x = _logits(p)

        def objective(params):
            z = params[0] * x + params[1]
            error = expit(z) - y
            return np.mean(np.logaddexp(0, z) - y * z), np.array([(error * x).mean(), error.mean()])

        opt = minimize(objective, [1., 0.], jac=True, method="L-BFGS-B",
                       bounds=[(.001, 20.), (-30., 30.)], options={"gtol": 1e-9})
        if not opt.success:
            raise RuntimeError(f"Platt fit for {target} failed: {opt.message}")
        fitted[target] = opt.x.tolist()
    return fitted


def calibrate(pred, params, terrain):
    import forecast
    out = pred.copy()
    for target, pair in params.items():
        if pair is not None:
            out[target] = expit(pair[0] * _logits(pred[target]) + pair[1])
    return forecast.apply_constraints(out, terrain)


def reliability(pred, truth):
    import forecast_eval
    rows = forecast_eval.reliability_table(pred, truth, bins=10)
    result = {}
    for target in TARGETS:
        bins = rows[rows.target == target].drop(columns="target")
        ece = np.average(abs(bins.mean_predicted - bins.observed), weights=bins["count"])
        result[target] = dict(ece=float(ece), bins=bins.to_dict("records"))
    return result


def calibration_gate(raw, calibrated):
    """A diagnostic for the whole four-head model. Does not replace any predictions."""
    passed = {}
    for target in TARGETS:
        ap = raw["mean_pr_auc"][target]
        after = calibrated["mean_pr_auc"][target]
        passed[target] = (ap is not None and after is not None and after >= ap - AP_TOLERANCE
                          and calibrated["mean_brier"][target] < raw["mean_brier"][target])
    return dict(per_target=passed, all_targets=all(passed.values()), pr_auc_tolerance=AP_TOLERANCE)
