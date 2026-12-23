"""Model-feasibility triage evidence checks (external NDWS labels, not PS1/CAL01)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _registry():
    with open(ROOT / "app" / "ps1" / "mm" / "registry.json", encoding="utf-8") as f:
        return {m["id"]: m for m in json.load(f)["models"]}


def test_asufm_eval_records_unavailability_without_inventing_score():
    with open(ROOT / "docs" / "vision" / "asufm_eval.json", encoding="utf-8") as f:
        doc = json.load(f)
    assert doc["evaluated"] is False
    assert doc["run"] is False
    assert doc["obtainable"] is False
    assert doc["metrics"] is None
    assert doc["ndws_test_split_metrics"] is None
    assert doc["external_dataset_only"] is True
    assert doc["not_ps1_data"] is True
    assert doc["not_ps1_cal01_evidence"] is True
    assert "not PS1 CAL01 evidence" in doc["label"]
    assert doc["evidence"]["kaggle_model_page"]["http_status"] == 404
    assert doc["evidence"]["kaggle_api_model_get"]["http_status"] == 403
    assert doc["evidence"]["kaggle_api_models_list"]["totalResults"] == 0
    assert doc["evidence"]["github_repo"]["releases"] == []
    assert doc["evidence"]["github_repo"]["tree_has_checkpoint_files"] is False


def test_registry_skips_carry_exact_triage_evidence():
    reg = _registry()

    for model_id in ("M3", "M4", "FirePFN", "Wildfire-FM"):
        assert reg[model_id]["status"] == "skip"
        assert reg[model_id]["plugin"] is None
        assert reg[model_id]["reason"]

    m3 = reg["M3"]["reason"]
    assert "HTTP 404" in m3 and "403" in m3 and "asufm_eval.json" in m3
    m4 = reg["M4"]["reason"]
    assert "HTTP 401" in m4 and "SFSU U-Net" in m4
    assert ".3508" in m4 and ".2551" in m4
    assert "not PS1/CAL01 evidence" in m4
    firepfn = reg["FirePFN"]["reason"]
    assert "tabular" in firepfn.lower() and "223,007,524" in firepfn
    wfm = reg["Wildfire-FM"]["reason"]
    for token in (".520/.650", ".444/.608", ".268/.414", ".128/.216"):
        assert token in wfm
    assert "FIRELINE_SOTA_WEIGHTS" in wfm
