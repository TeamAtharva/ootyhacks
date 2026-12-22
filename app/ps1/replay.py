"""PLACEHOLDER. Owner: Niranjan. Issue #15. Plan items 3 and 6.

One offline command: input folder in, predictions and crew plan out.

    python app/ps1/replay.py --data <folder> --out <folder>
"""
import argparse


def read_requests(data_dir):
    """(scenario_id, cutoff_step) pairs from the input's `checkpoints.csv`.

    No hardcoded checkpoints or scenario names, and no blind-only filter.
    """
    raise NotImplementedError("N2: see ONBOARDING.md section 4")


def run(data_dir, out_dir) -> None:
    """load_snapshot -> predict_snapshot -> apply_constraints -> plan_checkpoint -> write files.

    Record which model really ran. A fallback must be visible in the output, never silent.
    """
    raise NotImplementedError("N3: see ONBOARDING.md section 4")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a.data, a.out)
