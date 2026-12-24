"""Model-feasibility triage evidence checks (external NDWS labels, not PS1/CAL01)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _registry():
    with open(ROOT / "app" / "ps1" / "mm" / "registry.json", encoding="utf-8") as f:
        return {m["id"]: m for m in json.load(f)["models"]}


def test_asufm_eval_records_external_ndws_only_after_from_scratch_training():
    # ASUFM is no longer only a feasibility note: it was reimplemented from the
    # Apache-2.0 reference code, trained from scratch on local NDWS train, selected
    # on eval and scored once on test. Official weights remain unused/unavailable.
    with open(ROOT / "docs" / "vision" / "asufm_eval.json", encoding="utf-8") as f:
        doc = json.load(f)
    assert doc["evaluated"] is True
    assert doc["run"] is True
    assert doc["external_dataset_only"] is True
    assert doc["not_ps1_data"] is True
    assert doc["not_ps1_cal01_evidence"] is True
    assert "not PS1 CAL01 evidence" in doc["label"]
    assert doc["tiles_evaluated"] == 1689
    assert isinstance(doc["pr_auc_all"], float)
    assert isinstance(doc["pr_auc_spread"], float)
    assert doc["config"]["in_ch"] == 12
    assert doc["provenance"]["weights_committed"] is False
    assert doc["provenance"]["completed_in_one_run"] is True
    assert "did not touch PS1" in doc["limitations"][-1].lower() or "not wired" in doc["limitations"][-1].lower()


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
