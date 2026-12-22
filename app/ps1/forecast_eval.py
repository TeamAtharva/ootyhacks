"""PLACEHOLDER. Owner: Chaitanya. Issue #14. Plan items 7 and 11.

One scoring function for every model, so results can be compared fairly.
"""


def score(pred, truth) -> dict:
    """Per target: PR-AUC, Brier score, base rate and positive count. Always include the baseline."""
    raise NotImplementedError("C4: see ONBOARDING.md section 4")


def reliability_table(pred, truth, bins: int = 10):
    """Predicted probability against observed frequency, per bin."""
    raise NotImplementedError("C4: see ONBOARDING.md section 4")


def evaluate_held_out_fires(train_ids: list, test_ids: list, seed: int = 0):
    """Train on some synthetic fires and score others. No scenario may appear in both lists."""
    raise NotImplementedError("C5: see ONBOARDING.md section 4")
