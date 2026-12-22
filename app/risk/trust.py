"""Mission 01 Stage 2: validation-only calibration, split conformal sets and trust flags.

This module is the Mission 01 risk trust layer. It is separate from PS1's isotonic calibration
in ``app/ps1/`` and does not import anything from ``app/ps1/``.

What it provides
----------------
* ``prior_shift(p_raw, train_rate)``: the 1:30 negative-sampling correction used by
  ``app/risk/evaluate.py`` (same formula, kept local so this module imports without LightGBM,
  rasterio or Parquet support).
* ``fit_platt(...)`` / ``PlattCalibrator``: smooth logit/Platt scaling fitted on validation years
  only. Isotonic regression is deliberately not the default on ~0.03% rare events.
* ``calibration_report(...)``: equal-frequency reliability bins, ECE, Brier score and no-skill
  Brier baseline (constant rate).
* ``fit_split_conformal_sets(...)`` / ``SplitConformalSets`` and
  ``fit_split_conformal_interval(...)`` / ``SplitConformalInterval``: split-conformal binary
  prediction sets and absolute-residual probability intervals with a stated target coverage.
  Reports realised coverage, shortfall, set size and fire-class inclusion honestly.
* ``FeatureSupportDetector``: robust feature-space distance fitted on training features; distances
  above the training quantile are flagged out-of-support/OOD.
* ``TrustLayer``: convenience object that combines calibration, conformal, support flags and
  low-support flags. ``low_support`` is True when calibration/fit positives are below
  ``min_positives`` or when ``group_support=False`` (e.g. an unseen shifted biome). ``untrusted``
  is the union of OOD and low-support flags.
* ``run_patch(patch, lag=1)`` / ``build_report(...)`` / CLI ``python -m app.risk.trust``: evaluate
  on the six-patch tables when ``FIRELINE_DATA/processed_patches`` exists. Default report path is
  ``trust_report.json`` for all/multiple patches and ``trust_{patch}.json`` for a single patch
  (``--out`` overrides both). When data/deps are missing the report records explicit
  ``insufficient_data`` entries, build prerequisites and missing FIRMS files; it never invents
  metrics.

Leakage rule
------------
Calibration, conformal quantiles and the feature-support model are fitted only on training
(2012-2020) and validation (2021-2022) rows. The test years (2023-2025) are used only for
reporting. ``run_patch`` splits validation by day into a fit part and a conformal part so the
same validation rows are not used both to fit Platt scaling and to compute conformal quantiles.

Example
-------
>>> layer = TrustLayer(train_rate=0.0003, target_coverages=(0.9, 0.95), min_positives=30)
>>> layer.fit(p_raw_val_fit, y_val_fit, p_raw_val_conf, y_val_conf,
...           features_fit=X_train)
>>> out = layer.predict(p_raw_test, features=X_test)
>>> report = layer.evaluate(y_test, p_raw_test, features=X_test)

``predict`` returns per-row arrays for both calibrators, prediction sets/intervals, support
distances and boolean trust flags. ``evaluate`` adds aggregate calibration, coverage, support and
trusted/untrusted breakdown tables.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from app.config import RESULTS, SEED, TEST_YEARS, TRAIN_YEARS, VAL_YEARS

NEG_PER_POS = 30
DEFAULT_COVERAGES = (0.9, 0.95)
DEFAULT_MIN_POSITIVES = 30
EPS = 1e-12


class InsufficientDataError(ValueError):
    """Raised when there are too few labels/classes to fit a trust component honestly."""


def _as_1d_float(values: Any, name: str = "values") -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        raise InsufficientDataError(f"{name} is empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _as_1d_labels(values: Any) -> np.ndarray:
    arr = np.asarray(values).ravel()
    if arr.size == 0:
        raise InsufficientDataError("labels are empty")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError("labels must be binary 0/1")
    return arr.astype(int)


def _clip_prob(p: Any, eps: float = EPS) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)


def _logit(p: Any) -> np.ndarray:
    pc = _clip_prob(p)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: Any) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def prior_shift(p_raw: Any, train_rate: float, neg_per_pos: int = NEG_PER_POS) -> np.ndarray:
    """Undo 1:``neg_per_pos`` negative sampling.

    Mirrors ``app/risk/evaluate.py::prior_shift``::

        odds_true = odds_raw * neg_per_pos * train_rate / (1 - train_rate)

    ``train_rate`` is the fire rate of the full (unsampled) training seasons. Needs no
    validation labels. Returns probabilities clipped away from 0 and 1.
    """
    if not 0.0 < float(train_rate) < 1.0:
        raise ValueError("train_rate must be strictly between 0 and 1")
    if int(neg_per_pos) < 1:
        raise ValueError("neg_per_pos must be >= 1")
    p_raw = np.asarray(p_raw, dtype=float)
    pc = _clip_prob(p_raw)
    factor = float(neg_per_pos) * float(train_rate) / (1.0 - float(train_rate))
    odds = pc / (1.0 - pc) * factor
    return odds / (1.0 + odds)


@dataclass
class PlattCalibrator:
    """Platt / logit scaling: ``sigmoid(slope * logit(p_raw) + intercept)``."""

    slope: float
    intercept: float
    method: str = "platt_logit"
    n_fit: int = 0
    n_fit_positives: int = 0

    def predict(self, p_raw: Any) -> np.ndarray:
        p = _as_1d_float(p_raw, "p_raw")
        return _sigmoid(self.slope * _logit(p) + self.intercept)

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "slope": float(self.slope),
            "intercept": float(self.intercept),
            "n_fit": int(self.n_fit),
            "n_fit_positives": int(self.n_fit_positives),
        }


def fit_platt(
    p_raw: Any,
    y: Any,
    *,
    C: float = 1.0,
    sample_weight: Any | None = None,
) -> PlattCalibrator:
    """Fit smooth Platt/logit scaling on validation rows only.

    Both classes are required; one-class fits raise ``InsufficientDataError`` rather than
    silently returning a constant. ``C`` is the inverse L2 regularisation strength.
    """
    p = _as_1d_float(p_raw, "p_raw")
    y = _as_1d_labels(y)
    if p.size != y.size:
        raise ValueError("p_raw and y must have the same length")
    if np.unique(y).size < 2:
        raise InsufficientDataError("Platt calibration needs both fire and non-fire rows")
    z = _logit(p).reshape(-1, 1)
    clf = LogisticRegression(C=float(C), solver="lbfgs", max_iter=1000)
    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype=float).ravel()
        if w.size != y.size:
            raise ValueError("sample_weight must match y")
        clf.fit(z, y, sample_weight=w)
    else:
        clf.fit(z, y)
    return PlattCalibrator(
        slope=float(clf.coef_[0][0]),
        intercept=float(clf.intercept_[0]),
        n_fit=int(y.size),
        n_fit_positives=int(y.sum()),
    )


def reliability_bins(y: Any, p: Any, n_bins: int = 10) -> list[dict]:
    """Equal-frequency reliability table sorted by predicted probability.

    Rank splitting avoids empty/duplicate quantile edges for tied rare-event scores.
    """
    y = _as_1d_labels(y)
    p = _as_1d_float(p, "p")
    if y.size != p.size:
        raise ValueError("y and p must have the same length")
    n_bins = max(1, min(int(n_bins), int(y.size)))
    order = np.argsort(p, kind="mergesort")
    rows: list[dict] = []
    for i, idx in enumerate(np.array_split(order, n_bins)):
        if idx.size == 0:
            continue
        rows.append(
            {
                "bin": i + 1,
                "n": int(idx.size),
                "positives": int(y[idx].sum()),
                "predicted_min": float(p[idx].min()),
                "predicted_max": float(p[idx].max()),
                "predicted": float(p[idx].mean()),
                "observed": float(y[idx].mean()),
            }
        )
    return rows


def calibration_report(
    y: Any,
    p: Any,
    *,
    n_bins: int = 10,
    baseline_rate: float | None = None,
) -> dict:
    """Reliability table, ECE, Brier score and no-skill Brier baseline."""
    y = _as_1d_labels(y)
    p = _as_1d_float(p, "p")
    if y.size != p.size:
        raise ValueError("y and p must have the same length")
    if np.any(p < -1e-9) or np.any(p > 1.0 + 1e-9):
        raise ValueError("probabilities must lie in [0, 1]")
    bins = reliability_bins(y, p, n_bins=n_bins)
    n = float(y.size)
    ece = float(sum((b["n"] / n) * abs(b["predicted"] - b["observed"]) for b in bins))
    brier = float(np.mean((p - y) ** 2))
    observed_rate = float(y.mean())
    base = observed_rate if baseline_rate is None else float(baseline_rate)
    no_skill = float(np.mean((base - y) ** 2))
    no_skill_test_rate = float(np.mean((observed_rate - y) ** 2))
    return {
        "n": int(y.size),
        "positives": int(y.sum()),
        "observed_rate": observed_rate,
        "mean_predicted": float(p.mean()),
        "ece": ece,
        "brier": brier,
        "baseline_rate": base,
        "no_skill_brier": no_skill,
        "brier_skill": float(1.0 - brier / no_skill) if no_skill > 0 else None,
        "no_skill_brier_test_rate": no_skill_test_rate,
        "brier_skill_vs_test_rate": (
            float(1.0 - brier / no_skill_test_rate) if no_skill_test_rate > 0 else None
        ),
        "bins": bins,
    }


def _conformal_quantile(scores: Any, alpha: float, *, cap: float = 1.0) -> float:
    """Finite-sample split-conformal quantile ``ceil((n+1)(1-alpha))/n``.

    If the requested order statistic exceeds n, returns ``cap`` instead of +inf; for bounded
    scores/residuals in [0, 1], cap=1.0 corresponds to the widest possible set/interval.
    """
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")
    s = np.sort(np.asarray(scores, dtype=float).ravel())
    n = s.size
    if n == 0:
        raise InsufficientDataError("conformal calibration set is empty")
    k = int(math.ceil((n + 1) * (1.0 - float(alpha))))
    if k > n:
        return float(cap)
    return float(s[k - 1])


@dataclass
class SplitConformalSets:
    """Split-conformal binary prediction sets (nonconformity score = 1 - p(true class))."""

    alpha: float
    qhat: float
    n_calibration: int
    n_positives: int
    method: str = "split_conformal_binary"

    @property
    def target_coverage(self) -> float:
        return 1.0 - float(self.alpha)

    def membership(self, p: Any) -> dict[str, np.ndarray]:
        p = _clip_prob(_as_1d_float(p, "p"))
        has_no_fire = p <= self.qhat
        has_fire = (1.0 - p) <= self.qhat
        set_size = has_no_fire.astype(int) + has_fire.astype(int)
        return {
            "includes_no_fire": has_no_fire,
            "includes_fire": has_fire,
            "set_size": set_size,
            "empty": set_size == 0,
            "ambiguous": set_size == 2,
        }

    def evaluate(self, y: Any, p: Any) -> dict:
        y = _as_1d_labels(y)
        p = _as_1d_float(p, "p")
        if y.size != p.size:
            raise ValueError("y and p must have the same length")
        m = self.membership(p)
        contained = np.where(y == 1, m["includes_fire"], m["includes_no_fire"])
        coverage = float(contained.mean())
        target = self.target_coverage
        pos = y == 1
        neg = ~pos
        return {
            "method": self.method,
            "alpha": float(self.alpha),
            "target_coverage": target,
            "qhat": float(self.qhat),
            "n": int(y.size),
            "positives": int(y.sum()),
            "n_calibration": int(self.n_calibration),
            "calibration_positives": int(self.n_positives),
            "coverage": coverage,
            "coverage_shortfall": float(max(0.0, target - coverage)),
            "meets_target": bool(coverage >= target - 1e-12),
            "fire_class_inclusion": float(m["includes_fire"][pos].mean()) if pos.any() else None,
            "nonfire_class_inclusion": float(m["includes_no_fire"][neg].mean()) if neg.any() else None,
            "mean_set_size": float(m["set_size"].mean()),
            "empty_rate": float(m["empty"].mean()),
            "both_classes_rate": float(m["ambiguous"].mean()),
        }

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "alpha": float(self.alpha),
            "target_coverage": self.target_coverage,
            "qhat": float(self.qhat),
            "n_calibration": int(self.n_calibration),
            "n_positives": int(self.n_positives),
        }


def fit_split_conformal_sets(p_cal: Any, y_cal: Any, alpha: float) -> SplitConformalSets:
    """Fit split-conformal binary prediction sets on a held-out calibration split."""
    p = _clip_prob(_as_1d_float(p_cal, "p_cal"))
    y = _as_1d_labels(y_cal)
    if p.size != y.size:
        raise ValueError("p_cal and y_cal must have the same length")
    scores = np.where(y == 1, 1.0 - p, p)  # 1 - p(true class)
    qhat = _conformal_quantile(scores, alpha, cap=1.0)
    return SplitConformalSets(
        alpha=float(alpha), qhat=qhat, n_calibration=int(y.size), n_positives=int(y.sum())
    )


@dataclass
class SplitConformalInterval:
    """Split-conformal absolute-residual interval for the binary outcome probability."""

    alpha: float
    qhat: float
    n_calibration: int
    n_positives: int
    method: str = "split_conformal_absolute_residual"

    @property
    def target_coverage(self) -> float:
        return 1.0 - float(self.alpha)

    def predict(self, p: Any) -> tuple[np.ndarray, np.ndarray]:
        p = np.clip(_as_1d_float(p, "p"), 0.0, 1.0)
        low = np.clip(p - self.qhat, 0.0, 1.0)
        high = np.clip(p + self.qhat, 0.0, 1.0)
        return low, high

    def evaluate(self, y: Any, p: Any) -> dict:
        y = _as_1d_labels(y)
        low, high = self.predict(p)
        if y.size != low.size:
            raise ValueError("y and p must have the same length")
        inside = (y >= low) & (y <= high)
        coverage = float(inside.mean())
        target = self.target_coverage
        pos = y == 1
        neg = ~pos
        return {
            "method": self.method,
            "alpha": float(self.alpha),
            "target_coverage": target,
            "qhat": float(self.qhat),
            "n": int(y.size),
            "positives": int(y.sum()),
            "n_calibration": int(self.n_calibration),
            "calibration_positives": int(self.n_positives),
            "coverage": coverage,
            "coverage_shortfall": float(max(0.0, target - coverage)),
            "meets_target": bool(coverage >= target - 1e-12),
            "fire_class_inclusion": float(inside[pos].mean()) if pos.any() else None,
            "nonfire_class_inclusion": float(inside[neg].mean()) if neg.any() else None,
            "mean_width": float((high - low).mean()),
        }

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "alpha": float(self.alpha),
            "target_coverage": self.target_coverage,
            "qhat": float(self.qhat),
            "n_calibration": int(self.n_calibration),
            "n_positives": int(self.n_positives),
        }


def fit_split_conformal_interval(p_cal: Any, y_cal: Any, alpha: float) -> SplitConformalInterval:
    """Fit a split-conformal absolute-residual interval on a calibration split."""
    p = np.clip(_as_1d_float(p_cal, "p_cal"), 0.0, 1.0)
    y = _as_1d_labels(y_cal)
    if p.size != y.size:
        raise ValueError("p_cal and y_cal must have the same length")
    scores = np.abs(y - p)
    qhat = _conformal_quantile(scores, alpha, cap=1.0)
    return SplitConformalInterval(
        alpha=float(alpha), qhat=qhat, n_calibration=int(y.size), n_positives=int(y.sum())
    )


@dataclass
class FeatureSupportDetector:
    """Robust feature-space distance detector fitted on training rows only."""

    centre: np.ndarray
    scale: np.ndarray
    threshold: float
    quantile: float = 0.99
    method: str = "robust_scaled_distance"
    n_reference: int = 0

    @classmethod
    def fit(cls, X: Any, quantile: float = 0.99) -> "FeatureSupportDetector":
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise InsufficientDataError("feature support reference matrix is empty or not 2D")
        if not 0.0 < float(quantile) <= 1.0:
            raise ValueError("quantile must be in (0, 1]")
        with np.errstate(all="ignore"):
            centre = np.nanmedian(arr, axis=0)
            centre = np.where(np.isfinite(centre), centre, 0.0)
            q75, q25 = np.nanpercentile(arr, [75.0, 25.0], axis=0)
            iqr = q75 - q25
            std = np.nanstd(arr, axis=0)
        scale = np.where(
            np.isfinite(iqr) & (iqr > 1e-12),
            iqr,
            np.where(np.isfinite(std) & (std > 1e-12), std, 1.0),
        )
        filled = np.where(np.isfinite(arr), arr, centre)
        dist = np.sqrt(np.mean(((filled - centre) / scale) ** 2, axis=1))
        threshold = float(np.quantile(dist, float(quantile)))
        return cls(
            centre=centre.astype(float),
            scale=scale.astype(float),
            threshold=threshold,
            quantile=float(quantile),
            n_reference=int(arr.shape[0]),
        )

    def _check_features(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2 or arr.shape[1] != self.centre.size:
            raise ValueError(
                f"expected features with {self.centre.size} columns, got shape {arr.shape}"
            )
        return arr

    def distance(self, X: Any) -> np.ndarray:
        arr = self._check_features(X)
        filled = np.where(np.isfinite(arr), arr, self.centre)
        return np.sqrt(np.mean(((filled - self.centre) / self.scale) ** 2, axis=1))

    def is_ood(self, X: Any) -> np.ndarray:
        return self.distance(X) > self.threshold

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "quantile": float(self.quantile),
            "threshold": float(self.threshold),
            "n_reference": int(self.n_reference),
            "n_features": int(self.centre.size),
            "centre": self.centre.tolist(),
            "scale": self.scale.tolist(),
        }


class TrustLayer:
    """Validation-only calibration + split conformal + support flags for rare-fire risk.

    ``fit`` receives validation fit rows and a separate validation conformal split. It never
    receives test data. ``predict`` returns calibrated probabilities, prediction sets/intervals,
    support distance/OOD flags and low-support/untrusted flags. ``evaluate`` returns report tables.
    """

    def __init__(
        self,
        train_rate: float,
        *,
        neg_per_pos: int = NEG_PER_POS,
        min_positives: int = DEFAULT_MIN_POSITIVES,
        target_coverages: Sequence[float] = DEFAULT_COVERAGES,
    ) -> None:
        if not 0.0 < float(train_rate) < 1.0:
            raise ValueError("train_rate must be strictly between 0 and 1")
        if int(min_positives) < 1:
            raise ValueError("min_positives must be >= 1")
        covers = tuple(float(c) for c in target_coverages)
        if not covers or any(not 0.0 < c < 1.0 for c in covers):
            raise ValueError("target_coverages must be in (0, 1)")
        self.train_rate = float(train_rate)
        self.neg_per_pos = int(neg_per_pos)
        self.min_positives = int(min_positives)
        self.target_coverages = covers
        self.platt: PlattCalibrator | None = None
        self.support: FeatureSupportDetector | None = None
        self.sets: dict[tuple[str, float], SplitConformalSets] = {}
        self.intervals: dict[tuple[str, float], SplitConformalInterval] = {}
        self.n_fit = 0
        self.n_fit_positives = 0
        self.n_conf = 0
        self.n_conf_positives = 0
        self.low_support_calibration = True
        self._fitted = False

    def fit(
        self,
        p_raw_fit: Any,
        y_fit: Any,
        p_raw_conf: Any,
        y_conf: Any,
        *,
        features_fit: Any | None = None,
        platt_C: float = 1.0,
    ) -> "TrustLayer":
        p_fit = _as_1d_float(p_raw_fit, "p_raw_fit")
        y_fit = _as_1d_labels(y_fit)
        p_conf = _as_1d_float(p_raw_conf, "p_raw_conf")
        y_conf = _as_1d_labels(y_conf)
        if p_fit.size != y_fit.size:
            raise ValueError("p_raw_fit and y_fit must have the same length")
        if p_conf.size != y_conf.size:
            raise ValueError("p_raw_conf and y_conf must have the same length")
        self.platt = fit_platt(p_fit, y_fit, C=platt_C)
        p_conf_by_method = {
            "prior_shift": prior_shift(p_conf, self.train_rate, self.neg_per_pos),
            "platt": self.platt.predict(p_conf),
        }
        for cov in self.target_coverages:
            alpha = 1.0 - cov
            for name, p_conf_cal in p_conf_by_method.items():
                self.sets[(name, cov)] = fit_split_conformal_sets(p_conf_cal, y_conf, alpha)
                self.intervals[(name, cov)] = fit_split_conformal_interval(p_conf_cal, y_conf, alpha)
        self.support = (
            FeatureSupportDetector.fit(features_fit) if features_fit is not None else None
        )
        self.n_fit = int(y_fit.size)
        self.n_fit_positives = int(y_fit.sum())
        self.n_conf = int(y_conf.size)
        self.n_conf_positives = int(y_conf.sum())
        self.low_support_calibration = (
            min(self.n_fit_positives, self.n_conf_positives) < self.min_positives
        )
        self._fitted = True
        return self

    def _require_fitted(self) -> None:
        if not self._fitted or self.platt is None:
            raise RuntimeError("TrustLayer.fit must be called before predict/evaluate")

    def predict(
        self,
        p_raw: Any,
        *,
        features: Any | None = None,
        group_support: Any | None = None,
    ) -> dict:
        """Per-row trust outputs. Test labels are not accepted here."""
        self._require_fitted()
        p = _as_1d_float(p_raw, "p_raw")
        assert self.platt is not None
        probs = {
            "prior_shift": prior_shift(p, self.train_rate, self.neg_per_pos),
            "platt": self.platt.predict(p),
        }
        prediction_sets: dict[str, dict[str, dict]] = {"prior_shift": {}, "platt": {}}
        intervals: dict[str, dict[str, dict]] = {"prior_shift": {}, "platt": {}}
        for cov in self.target_coverages:
            key = f"{cov:g}"
            for name in ("prior_shift", "platt"):
                prediction_sets[name][key] = self.sets[(name, cov)].membership(probs[name])
                low, high = self.intervals[(name, cov)].predict(probs[name])
                intervals[name][key] = {"low": low, "high": high, "width": high - low}
        n = int(p.size)
        if group_support is None:
            group_mask = np.ones(n, dtype=bool)
        else:
            gs = np.asarray(group_support, dtype=bool)
            if gs.ndim == 0:
                group_mask = np.full(n, bool(gs), dtype=bool)
            else:
                gs = gs.ravel()
                if gs.size != n:
                    raise ValueError("group_support must be scalar or match p_raw length")
                group_mask = gs
        low_support = np.full(n, bool(self.low_support_calibration), dtype=bool)
        low_support = low_support | (~group_mask)
        if self.support is not None and features is not None:
            distances = self.support.distance(features)
            if distances.size != n:
                raise ValueError("features and p_raw must have the same number of rows")
            ood = distances > self.support.threshold
            support_out = {
                "distance": distances,
                "ood": ood,
                "threshold": float(self.support.threshold),
                "quantile": float(self.support.quantile),
                "method": self.support.method,
            }
        else:
            ood = np.zeros(n, dtype=bool)
            support_out = None
        untrusted = ood | low_support
        return {
            "probabilities": probs,
            "probability": probs["platt"],
            "prediction_sets": prediction_sets,
            "intervals": intervals,
            "support": support_out,
            "flags": {"ood": ood, "low_support": low_support, "untrusted": untrusted},
            "support_metadata": {
                "n_fit": self.n_fit,
                "n_fit_positives": self.n_fit_positives,
                "n_conf": self.n_conf,
                "n_conf_positives": self.n_conf_positives,
                "min_positives": self.min_positives,
                "low_support_calibration": bool(self.low_support_calibration),
                "group_support_all": bool(group_mask.all()),
                "feature_support_available": bool(
                    self.support is not None and features is not None
                ),
                "support_threshold": (
                    float(self.support.threshold) if self.support is not None else None
                ),
            },
        }

    def evaluate(
        self,
        y: Any,
        p_raw: Any,
        *,
        features: Any | None = None,
        group_support: Any | None = None,
        n_bins: int = 10,
    ) -> dict:
        """Report tables on a held-out set; labels are used only for scoring here.

        ``coverage_by_trust[coverage]`` contains ``prior_shift`` and ``platt`` sub-dicts with
        ``trusted``/``untrusted`` subsets (``n``, ``coverage``, ``fire_class_inclusion``; empty
        subsets report ``n=0`` and ``None`` metrics). The top-level ``trusted``/``untrusted`` keys
        are kept as Platt aliases for backward compatibility.
        """
        self._require_fitted()
        y = _as_1d_labels(y)
        p = _as_1d_float(p_raw, "p_raw")
        if y.size != p.size:
            raise ValueError("y and p_raw must have the same length")
        pred = self.predict(p, features=features, group_support=group_support)
        calibration: dict[str, dict] = {}
        conformal_sets: dict[str, dict[str, dict]] = {}
        conformal_intervals: dict[str, dict[str, dict]] = {}
        for name in ("prior_shift", "platt"):
            probs = pred["probabilities"][name]
            calibration[name] = calibration_report(
                y, probs, n_bins=n_bins, baseline_rate=self.train_rate
            )
            conformal_sets[name] = {}
            conformal_intervals[name] = {}
            for cov in self.target_coverages:
                key = f"{cov:g}"
                conformal_sets[name][key] = self.sets[(name, cov)].evaluate(y, probs)
                conformal_intervals[name][key] = self.intervals[(name, cov)].evaluate(y, probs)
        flags = pred["flags"]
        trusted = ~flags["untrusted"]

        def _subset(sets_model: SplitConformalSets, probs: np.ndarray, mask: np.ndarray) -> dict:
            if not mask.any():
                return {"n": 0, "coverage": None, "fire_class_inclusion": None}
            sub = sets_model.evaluate(y[mask], probs[mask])
            return {
                "n": sub["n"],
                "coverage": sub["coverage"],
                "fire_class_inclusion": sub["fire_class_inclusion"],
            }

        coverage_by_trust: dict[str, dict] = {}
        for cov in self.target_coverages:
            key = f"{cov:g}"
            entry: dict[str, Any] = {}
            for name in ("prior_shift", "platt"):
                method_entry = {
                    "trusted": _subset(
                        self.sets[(name, cov)], pred["probabilities"][name], trusted
                    ),
                    "untrusted": _subset(
                        self.sets[(name, cov)], pred["probabilities"][name], ~trusted
                    ),
                }
                entry[name] = method_entry
                if name == "platt":
                    # Backward-compatible top-level keys: previously only Platt was reported.
                    entry["trusted"] = method_entry["trusted"]
                    entry["untrusted"] = method_entry["untrusted"]
            coverage_by_trust[key] = entry
        meta = pred["support_metadata"]
        trust_summary = {
            "n": int(y.size),
            "positives": int(y.sum()),
            "ood_rate": float(flags["ood"].mean()),
            "low_support_rate": float(flags["low_support"].mean()),
            "untrusted_rate": float(flags["untrusted"].mean()),
            "calibration_metadata": meta,
            "platt": self.platt.to_dict() if self.platt is not None else None,
            "support_model": self.support.to_dict() if self.support is not None else None,
            "conformal_configs": {
                "prior_shift": {
                    f"{cov:g}": self.sets[("prior_shift", cov)].to_dict()
                    for cov in self.target_coverages
                },
                "platt": {
                    f"{cov:g}": self.sets[("platt", cov)].to_dict()
                    for cov in self.target_coverages
                },
            },
            "interval_configs": {
                "prior_shift": {
                    f"{cov:g}": self.intervals[("prior_shift", cov)].to_dict()
                    for cov in self.target_coverages
                },
                "platt": {
                    f"{cov:g}": self.intervals[("platt", cov)].to_dict()
                    for cov in self.target_coverages
                },
            },
        }
        return {
            "calibration": calibration,
            "conformal_sets": conformal_sets,
            "conformal_intervals": conformal_intervals,
            "coverage_by_trust": coverage_by_trust,
            "trust": trust_summary,
        }


def split_validation_days(
    dates: Any, *, seed: int = SEED, fit_share: float = 0.5
) -> np.ndarray:
    """Day-level validation split: returns bool mask for the calibration-fit days.

    Splitting whole days keeps near-duplicate rows from the same day out of both the Platt fit
    and the conformal calibration split.
    """
    arr = np.asarray(dates).ravel()
    if arr.size == 0:
        raise InsufficientDataError("validation dates are empty")
    if not 0.0 < float(fit_share) < 1.0:
        raise ValueError("fit_share must be in (0, 1)")
    uniq = np.unique(arr)
    if uniq.size < 2:
        raise InsufficientDataError("need at least two validation days to split fit/conformal")
    rng = np.random.default_rng(int(seed))
    shuffled = uniq.copy()
    rng.shuffle(shuffled)
    n_fit = int(round(uniq.size * float(fit_share)))
    n_fit = max(1, min(uniq.size - 1, n_fit))
    return np.isin(arr, shuffled[:n_fit])


def make_synthetic_fixture(
    seed: int = SEED,
    *,
    n_train: int = 4000,
    n_val_fit: int = 4000,
    n_val_conf: int = 4000,
    n_test: int = 6000,
    nominal_rate: float = 0.02,
    neg_per_pos: int = NEG_PER_POS,
) -> dict:
    """Small deterministic synthetic fixture for tests/demo; not real fire data.

    Raw scores mimic a model trained on 1:30-sampled negatives: true odds are divided by the
    sampling correction factor, then perturbed with slight overconfidence and noise so Platt and
    prior-shift correction differ.
    """
    rng = np.random.default_rng(int(seed))
    factor = float(neg_per_pos) * float(nominal_rate) / (1.0 - float(nominal_rate))

    def _make(n: int) -> dict:
        X = rng.normal(size=(n, 3))
        logit_true = -3.9 + 0.9 * X[:, 0] + 0.6 * X[:, 1] - 0.4 * X[:, 2]
        p_true = _sigmoid(logit_true)
        y = rng.binomial(1, p_true)
        p_sampled = (p_true / (1.0 - p_true)) / factor
        p_sampled = p_sampled / (1.0 + p_sampled)
        raw_logit = 1.15 * _logit(p_sampled) + 0.15 + rng.normal(0.0, 0.15, size=n)
        return {"p_raw": _sigmoid(raw_logit), "y": y.astype(int), "X": X, "p_true": p_true}

    train = _make(n_train)
    val_fit = _make(n_val_fit)
    val_conf = _make(n_val_conf)
    test = _make(n_test)
    return {
        "train": train,
        "val_fit": val_fit,
        "val_conf": val_conf,
        "test": test,
        "train_rate": float(nominal_rate),
        "neg_per_pos": int(neg_per_pos),
        "seed": int(seed),
    }


def synthetic_selftest(seed: int = SEED) -> dict:
    """Run the full trust API on synthetic fixtures and label it clearly as non-evidence."""
    fx = make_synthetic_fixture(seed=seed)
    layer = TrustLayer(
        train_rate=fx["train_rate"],
        neg_per_pos=fx["neg_per_pos"],
        min_positives=20,
        target_coverages=DEFAULT_COVERAGES,
    ).fit(
        fx["val_fit"]["p_raw"],
        fx["val_fit"]["y"],
        fx["val_conf"]["p_raw"],
        fx["val_conf"]["y"],
        features_fit=fx["train"]["X"],
    )
    test = fx["test"]
    evaluation = layer.evaluate(test["y"], test["p_raw"], features=test["X"])
    probe = np.array([[8.0, 8.0, 8.0]])
    probe_pred = layer.predict(np.array([0.5]), features=probe)
    assert probe_pred["support"] is not None
    return {
        "evidence": "synthetic_fixture_not_real_data",
        "warning": (
            "SYNTHETIC FIXTURE ONLY. Generated by app.risk.trust.make_synthetic_fixture; "
            "these numbers are not real wildfire evidence and must not be quoted as results."
        ),
        "seed": int(seed),
        "counts": {
            "train_rows": int(fx["train"]["y"].size),
            "train_positives": int(fx["train"]["y"].sum()),
            "val_fit_rows": int(fx["val_fit"]["y"].size),
            "val_fit_positives": int(fx["val_fit"]["y"].sum()),
            "val_conf_rows": int(fx["val_conf"]["y"].size),
            "val_conf_positives": int(fx["val_conf"]["y"].sum()),
            "test_rows": int(test["y"].size),
            "test_positives": int(test["y"].sum()),
        },
        "train_rate": float(fx["train_rate"]),
        "evaluation": evaluation,
        "ood_probe": {
            "features": [[8.0, 8.0, 8.0]],
            "distance": float(probe_pred["support"]["distance"][0]),
            "threshold": float(probe_pred["support"]["threshold"]),
            "flagged_ood": bool(probe_pred["flags"]["ood"][0]),
            "flagged_untrusted": bool(probe_pred["flags"]["untrusted"][0]),
        },
    }


def _train_rate_full(patch: str, processed_root: str | Path | None = None) -> tuple[float, dict]:
    """Compute the full (unsampled) training fire rate from the six-patch Parquet tables."""
    import pandas as pd

    if processed_root is not None:
        root = Path(processed_root)
    else:
        from app.data.dataset import OUT
        root = OUT
    total = 0
    positives = 0
    for year in TRAIN_YEARS:
        path = root / patch / "days" / f"{year}.parquet"
        if not path.exists():
            raise InsufficientDataError(f"missing training table {path}")
        col = pd.read_parquet(path, columns=["fire"])
        total += int(len(col))
        positives += int(col["fire"].sum())
    if total == 0 or positives == 0:
        raise InsufficientDataError(f"no fire cell-days in full training years for {patch}")
    return float(positives / total), {
        "train_full_rows": int(total),
        "train_full_fire_cell_days": int(positives),
    }


def run_patch(
    patch: str,
    *,
    lag: int = 1,
    min_positives: int = DEFAULT_MIN_POSITIVES,
    target_coverages: Sequence[float] = DEFAULT_COVERAGES,
    processed_root: str | Path | None = None,
) -> dict:
    """Measure calibration/conformal/support for one six-patch patch.

    Requires ``FIRELINE_DATA/processed_patches`` (or ``processed_root``), LightGBM, rasterio and pyarrow.
    Calibrators and conformal quantiles use validation years (split by day); test years are scored only.
    """
    if processed_root is not None:
        root = Path(processed_root)
    else:
        from app.data.dataset import OUT
        root = OUT
    from app.risk import evaluate as risk_evaluate
    from app.risk import model as risk_model
    from app.risk import tables

    days_dir = root / patch / "days"
    if not days_dir.exists() or not any(days_dir.glob("*.parquet")):
        raise InsufficientDataError(
            f"processed_patches table not found at {days_dir}; build with "
            f"`python -m app.data.dataset {patch}`"
        )
    d = tables.splits(patch, lag=int(lag), root=root)
    # Use the same final ablation step and feature list as app/risk/evaluate.py.
    cols = list(risk_evaluate.LADDER.values())[-1]
    model = risk_model.fit(d["train"], d["val_s"], cols)
    train_rate, train_counts = _train_rate_full(patch, root)

    val = d["val"]
    test = d["test"]
    fit_mask = split_validation_days(val["date"].to_numpy(), seed=SEED, fit_share=0.5)
    val_fit = val[fit_mask]
    val_conf = val[~fit_mask]
    if len(val_fit) == 0 or len(val_conf) == 0:
        raise InsufficientDataError("validation day split produced an empty fit or conformal part")

    p_fit_raw = model.predict(val_fit[cols])
    y_fit = val_fit["fire"].to_numpy()
    p_conf_raw = model.predict(val_conf[cols])
    y_conf = val_conf["fire"].to_numpy()
    p_test_raw = model.predict(test[cols])
    y_test = test["fire"].to_numpy()

    if int(y_fit.sum()) == 0:
        raise InsufficientDataError(
            "validation calibration-fit split has no fire cell-days; cannot fit Platt scaling"
        )
    if int(y_conf.sum()) == 0:
        raise InsufficientDataError(
            "validation conformal split has no fire cell-days; cannot measure rare-event coverage"
        )

    X_train_support = d["train"][cols].to_numpy(dtype=float)
    X_test = test[cols].to_numpy(dtype=float)
    layer = TrustLayer(
        train_rate=train_rate,
        min_positives=int(min_positives),
        target_coverages=tuple(float(c) for c in target_coverages),
    ).fit(
        p_fit_raw,
        y_fit,
        p_conf_raw,
        y_conf,
        features_fit=X_train_support,
    )
    group_support = int(train_counts["train_full_fire_cell_days"]) >= int(min_positives)
    evaluation = layer.evaluate(
        y_test, p_test_raw, features=X_test, group_support=group_support
    )
    return {
        "patch": patch,
        "status": "measured",
        "lag": int(lag),
        "features": list(cols),
        "split": {
            "train_years": list(TRAIN_YEARS),
            "val_years": list(VAL_YEARS),
            "test_years": list(TEST_YEARS),
            "validation_split": "day-level random half/half (fixed seed): Platt fit vs conformal",
            "val_fit_days": int(val_fit["date"].nunique()),
            "val_conformal_days": int(val_conf["date"].nunique()),
            "test_days": int(test["date"].nunique()),
        },
        "counts": {
            "train_sample_rows": int(len(d["train"])),
            "train_sample_positives": int(d["train"]["fire"].sum()),
            **train_counts,
            "val_rows": int(len(val)),
            "val_fit_rows": int(len(val_fit)),
            "val_fit_positives": int(y_fit.sum()),
            "val_conformal_rows": int(len(val_conf)),
            "val_conformal_positives": int(y_conf.sum()),
            "test_rows": int(len(test)),
            "test_fire_cell_days": int(y_test.sum()),
        },
        "train_rate_full": float(train_rate),
        "group_support": bool(group_support),
        "evaluation": evaluation,
        "caveats": [
            "Model is trained/evaluated on the same patch as app/risk/evaluate.py; this is not "
            "cross-biome transfer.",
            "Validation years were also used for LightGBM early stopping, so calibration/conformal "
            "is validation-only with respect to test years but not an independent third split.",
            "Split conformal assumes exchangeable days; realised test coverage can fall short when "
            "seasons or biomes shift. Check flags before trusting coverage.",
        ],
    }


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if not math.isfinite(val) else val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _build_prerequisites(patches: Sequence[str], processed: Path) -> dict:
    """Describe expected raw/build inputs and exact missing FIRMS country files."""
    from app.config import DATA, REPO
    from app.data.patches import PATCHES

    try:
        from app.data.dataset import FIRMS_DIR, SEASON_YEARS

        firms_dir = Path(FIRMS_DIR)
        fire_years = list(range(min(SEASON_YEARS) - 1, max(SEASON_YEARS) + 1))
    except Exception:
        firms_dir = Path(DATA) / "raw" / "firms_country"
        fire_years = list(range(2011, 2026))

    countries = sorted({PATCHES[p].firms_country for p in patches})
    expected_firms = [
        firms_dir / f"viirs-snpp_{year}_{country}.csv"
        for country in countries
        for year in fire_years
    ]
    missing_firms = [str(path) for path in expected_firms if not path.exists()]
    local_firms_dir = Path(REPO) / "data" / "raw" / "firms"
    local_firms = (
        sorted(str(path) for path in local_firms_dir.glob("viirs-snpp_*.csv"))
        if local_firms_dir.exists()
        else []
    )
    raw_inputs: dict[str, dict] = {}
    for patch in patches:
        candidates = [
            Path(DATA) / "raw" / "patches" / patch,
            Path(REPO) / "data" / "raw" / "patches" / patch,
        ]
        raw_dir = next(
            (path for path in candidates if (path / "dem.tif").exists()),
            None,
        )
        if raw_dir is None:
            raw_inputs[patch] = {"found": False, "reason": "dem.tif not found under raw/patches"}
            continue
        weather_dir = raw_dir / "weather"
        weather_years = (
            sorted(int(path.stem) for path in weather_dir.glob("*.csv"))
            if weather_dir.exists()
            else []
        )
        raw_inputs[patch] = {
            "found": True,
            "path": str(raw_dir),
            "dem": (raw_dir / "dem.tif").exists(),
            "worldcover": (raw_dir / "worldcover.tif").exists(),
            "osm_roads": (raw_dir / "osm_roads.json").exists(),
            "weather_years": weather_years,
        }
    return {
        "expected_processed_root": str(processed),
        "raw_patch_inputs": raw_inputs,
        "firms": {
            "expected_dir": str(firms_dir),
            "expected_years": fire_years,
            "countries": countries,
            "expected_files_count": len(expected_firms),
            "missing_files_count": len(missing_firms),
            "missing_files": missing_firms,
            "local_repo_data_raw_firms_files": local_firms,
            "note": (
                "Build uses app/data/dataset.py FIRMS_DIR. Existing local files under "
                "data/raw/firms were not renamed, copied or mapped; missing files are recorded."
            ),
        },
    }


def default_report_path(
    patches: Sequence[str] | None, *, results_dir: str | Path | None = None
) -> Path:
    """Default report filename: trust_{patch}.json for one patch, trust_report.json otherwise."""
    base = Path(results_dir) if results_dir is not None else RESULTS
    if patches is not None and len(patches) == 1:
        return base / f"trust_{patches[0]}.json"
    return base / "trust_report.json"


def build_report(
    patches: Sequence[str] | None = None,
    *,
    lag: int = 1,
    processed_root: str | Path | None = None,
    include_selftest: bool = True,
    min_positives: int = DEFAULT_MIN_POSITIVES,
    target_coverages: Sequence[float] = DEFAULT_COVERAGES,
) -> dict:
    """Build the trust report. Missing data/deps become explicit insufficient-data entries."""
    from app.config import DATA
    from app.data.patches import PATCHES

    if patches is None:
        patches = list(PATCHES)
    else:
        unknown = [p for p in patches if p not in PATCHES]
        if unknown:
            raise ValueError(f"unknown patch names: {unknown}")
    processed = (
        Path(processed_root) if processed_root is not None else (Path(DATA) / "processed_patches")
    )
    prerequisites = _build_prerequisites(patches, processed)
    firms_missing_by_country: dict[str, int] = {}
    for path in prerequisites["firms"]["missing_files"]:
        for country in prerequisites["firms"]["countries"]:
            if path.endswith(f"_{country}.csv"):
                firms_missing_by_country[country] = firms_missing_by_country.get(country, 0) + 1
                break
    per_patch: dict[str, dict] = {}
    insufficient: list[dict] = []
    for patch in patches:
        days_dir = processed / patch / "days"
        if not days_dir.exists() or not any(days_dir.glob("*.parquet")):
            country = PATCHES[patch].firms_country
            missing_count = firms_missing_by_country.get(country, 0)
            expected_count = len(prerequisites["firms"]["expected_years"])
            reason = (
                f"processed_patches table not found at {days_dir} "
                f"(expected under FIRELINE_DATA/processed_patches; build with "
                f"`python -m app.data.dataset {patch}`). "
                f"FIRMS country files missing under {prerequisites['firms']['expected_dir']}: "
                f"{missing_count}/{expected_count} for {country} "
                f"(see build_prerequisites.firms.missing_files)"
            )
            per_patch[patch] = {"status": "insufficient_data", "reason": reason}
            insufficient.append({"patch": patch, "reason": reason})
            continue
        try:
            per_patch[patch] = run_patch(
                patch,
                lag=int(lag),
                min_positives=min_positives,
                target_coverages=target_coverages,
                processed_root=processed_root,
            )
        except InsufficientDataError as exc:
            reason = str(exc)
            per_patch[patch] = {"status": "insufficient_data", "reason": reason}
            insufficient.append({"patch": patch, "reason": reason})
        except ImportError as exc:
            reason = f"missing dependency: {type(exc).__name__}: {exc}"
            per_patch[patch] = {"status": "not_run_missing_dependency", "reason": reason}
            insufficient.append({"patch": patch, "reason": reason})
        except Exception as exc:  # keep the report honest instead of crashing half-way
            reason = f"{type(exc).__name__}: {exc}"
            per_patch[patch] = {"status": "error", "reason": reason}
            insufficient.append({"patch": patch, "reason": reason})

    measured = [p for p, v in per_patch.items() if v.get("status") == "measured"]
    if measured and len(measured) == len(patches):
        status = "measured"
    elif measured:
        status = "partial"
    else:
        status = "not_run_insufficient_data"

    report = {
        "report": "mission01_trust_and_conformal",
        "code": "app/risk/trust.py",
        "pipeline": "six-patch (app/data/dataset.py -> app/risk/evaluate.py / tables.py); not four-region",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": status,
        "real_data_measured": bool(measured),
        "primary_patch": "nilgiris",
        "config": {
            "patches": list(patches),
            "lag": int(lag),
            "calibration_methods": ["prior_shift", "platt_logit"],
            "conformal_methods": [
                "split_conformal_binary",
                "split_conformal_absolute_residual",
            ],
            "target_coverages": [float(c) for c in target_coverages],
            "min_positives": int(min_positives),
            "train_years": list(TRAIN_YEARS),
            "val_years": list(VAL_YEARS),
            "test_years": list(TEST_YEARS),
            "leakage_rule": (
                "Calibration, conformal quantiles and feature support fitted on train/validation "
                "only; test years 2023-2025 used only for scoring."
            ),
        },
        "processed_root": str(processed),
        "processed_root_exists": bool(processed.exists()),
        "dependency_status": {
            "lightgbm": _module_available("lightgbm"),
            "rasterio": _module_available("rasterio"),
            "pyarrow": _module_available("pyarrow"),
            "sklearn": _module_available("sklearn"),
        },
        "build_prerequisites": prerequisites,
        "per_patch": per_patch,
        "insufficient_data": insufficient,
    }
    if include_selftest:
        report["synthetic_fixture_selftest"] = synthetic_selftest()
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mission 01 risk trust/calibration/conformal report (six-patch tables)"
    )
    parser.add_argument("patches", nargs="*", help="patch names (default: all six)")
    parser.add_argument("--lag", type=int, default=1, choices=(0, 1))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--no-selftest", action="store_true")
    parser.add_argument("--min-positives", type=int, default=DEFAULT_MIN_POSITIVES)
    args = parser.parse_args(argv)
    patches = args.patches or None
    report = build_report(
        patches=patches,
        lag=args.lag,
        include_selftest=not args.no_selftest,
        min_positives=args.min_positives,
    )
    out = args.out if args.out is not None else default_report_path(patches)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=_json_default))
    measured = [p for p, v in report["per_patch"].items() if v.get("status") == "measured"]
    print(
        f"wrote {out} status={report['status']} measured_patches={len(measured)} "
        f"insufficient={len(report['insufficient_data'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
