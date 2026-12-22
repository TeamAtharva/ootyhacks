"""PLACEHOLDER. Owner: Praneeth. Issue #14. Plan item 1.

Fit every PS1 model once and save it, so prediction never retrains.
Port the fitting code from the local-only `predict_blind3.py` (task P1 in ONBOARDING.md).

Save: ignition model, Stage A models, Stage B models with their isotonic calibrators,
the feature QuantileTransformer, feature column lists, CNN state_dict, and metadata
(seed, training scenarios, library versions).
"""
from pathlib import Path

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"


def fit(tables: dict, truth, train_scenarios: list, seed: int = 0) -> dict:
    """Return a bundle of fitted models. Must not read any scenario outside `train_scenarios`."""
    raise NotImplementedError("P2: see ONBOARDING.md section 4")


def save(bundle: dict, out_dir: Path = WEIGHTS_DIR) -> None:
    raise NotImplementedError("P2: see ONBOARDING.md section 4")


def load(weights_dir: Path = WEIGHTS_DIR) -> dict:
    """Must work on a machine without a GPU (load the CNN with map_location='cpu')."""
    raise NotImplementedError("P2: see ONBOARDING.md section 4")
