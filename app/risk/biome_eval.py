"""Mission 01 six-patch leave-one-patch-out fold manifest and leakage contract (#20).

Run: python -m app.risk.biome_eval [--out PATH]
Default output: human-facing/research/results/biome_fold_manifest.json
"""
import argparse
import json
from pathlib import Path

from app.config import REPO, SEED, TEST_YEARS, TRAIN_YEARS, VAL_YEARS
from app.data.patches import PATCHES
from app.risk.tables import NEG_PER_POS
from app.risk.transfer import COLS

OUT = REPO / "human-facing" / "research" / "results" / "biome_fold_manifest.json"
FORBIDDEN_FOR_TRANSFER = ["recent_near", "place_km", "doy"]
VERSION = 1


def fold_manifest():
    names = list(PATCHES)
    return {
        "manifest_version": VERSION,
        "scope": "Mission 01 six-patch leave-one-patch-out transfer; separate from four-region app/config.py and PS1",
        "fold_definition": "held-out patch is excluded from all training and validation rows for its fold",
        "train_years": list(TRAIN_YEARS),
        "val_years": list(VAL_YEARS),
        "test_years": list(TEST_YEARS),
        "seed": SEED,
        "neg_per_pos": NEG_PER_POS,
        "weather_lag": 1,
        "features": list(COLS),
        "forbidden_transfer_features": FORBIDDEN_FOR_TRANSFER,
        "folds": [
            {
                "held_out": held,
                "train_patches": [p for p in names if p != held],
                "test_patch": held,
                "few_shot_shares": [0.0, 0.1, 0.25, 1.0],
                "own_history_rows": True,
            }
            for held in names
        ],
    }


def validate_manifest(manifest):
    names = set(PATCHES)
    folds = manifest["folds"]
    assert len(folds) == len(names)
    assert {f["held_out"] for f in folds} == names
    for f in folds:
        assert f["held_out"] == f["test_patch"]
        assert f["held_out"] not in f["train_patches"]
        assert set(f["train_patches"]) == names - {f["held_out"]}
    assert set(manifest["train_years"]).isdisjoint(manifest["val_years"])
    assert set(manifest["train_years"]).isdisjoint(manifest["test_years"])
    assert set(manifest["val_years"]).isdisjoint(manifest["test_years"])
    assert set(manifest["features"]).isdisjoint(manifest["forbidden_transfer_features"])
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write the Mission 01 LOBO fold manifest")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    manifest = fold_manifest()
    validate_manifest(manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
