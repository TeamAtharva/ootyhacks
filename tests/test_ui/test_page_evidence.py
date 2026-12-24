"""The typed numbers in app/ui/evidence.py must equal the reports they were copied from. Issue #26."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app" / "ui"))
import evidence  # noqa: E402

DOCS = ROOT / "docs" / "ps1_blackout"
README = (DOCS / "README.md").read_text(encoding="utf-8")


def test_journey_equals_the_headline_table():
    table = README.split("## Headline numbers")[1]
    rows = [[float(x) for x in re.search(rf"^\| {re.escape(name)}[^|]*\| (.*?) \|$", table, re.M).group(1).split(" / ")]
            for name in ("naive", "physics prior", "v1 LightGBM", "LightGBM + boost", "blend v2 (LGBM", "blend v2 + 30% CNN (aug)")]
    assert [j[2:] for j in evidence.JOURNEY] == rows


def test_tested_ideas_equal_their_reports():
    said = {t["name"]: t["result"] for t in evidence.TESTED}
    assert ".520/.650 without it" in README and ".444/.608 at weight .1" in README and ".128/.216 alone" in README
    assert all(x in said["Wildfire-FM"] for x in (".650", ".608", ".216"))
    for row in ("| Shipped recipe | .5195 | .3291 |", "| + source trust | .5215 |", "| + local wind | .5285 | .3183 |"):
        assert row in README
    assert ".5195 to .5215" in said["Sensor trust weights"]
    assert ".5195 to .5285" in said["Local wind"] and ".3291 to .3183" in said["Local wind"]
    assert "+.013/+.014" in (DOCS / "m2_ml_blend" / "RESULTS.md").read_text(encoding="utf-8")
    assert "| 60 minutes | 0.178208 | 0.200047 |" in (DOCS / "neural_spread" / "RESULTS.md").read_text(encoding="utf-8")
    assert ".178 against .200" in said["M7 ResNet18 U-Net"]
    crew = json.loads((DOCS / "outputs" / "crew_policies.json").read_text(encoding="utf-8"))["forecasts"]["physics_only"]["policies"]
    assert f"{crew['CVaR']['cells_reached_mean']:.1f} cells against {crew['Adaptive']['cells_reached_mean']:.0f}" in said["CVaR crew planner"]
    assert all((ROOT / t["source"]).exists() for t in evidence.TESTED)


def test_improved_rows_equal_their_json_sources():
    e = evidence.collect()
    rows = {r["id"]: r for r in e["improved"]}
    assert set(rows) == {"m5", "m7", "wildfire_fm", "m4_proxy", "asufm"}
    for row in rows.values():
        for source in row["source"].split("; "):
            assert (ROOT / source).exists(), source
    m5 = json.loads((ROOT / "docs/vision/m5_gate_eval.json").read_text(encoding="utf-8"))["summary"]["combined"]
    assert f"F1 {m5['f1']['mean']:.3f} ± {m5['f1']['std']:.3f}" in rows["m5"]["best"]
    assert "1/90 (1.1%)" in rows["m5"]["best"]
    assert int(round(sum(m5["false_fire_pictures"]["values"]))) == 1
    m7 = json.loads((evidence.M7_BEST).read_text(encoding="utf-8"))["models"]["m7"]["mean_pr_auc"]
    assert f"{m7['new_affected_3']:.6f} / {m7['new_affected_6']:.6f}" in rows["m7"]["best"]
    assert "0.094894 / 0.178208" in rows["m7"]["initial"]
    wf = json.loads((evidence.WILDFIRE_FM).read_text(encoding="utf-8"))
    assert f"{wf['after_fine_tuned']['1.0']['new_affected_3']:.6f} / {wf['after_fine_tuned']['1.0']['new_affected_6']:.6f}" in rows["wildfire_fm"]["best"]
    assert "best blend gain over w0: 0.000000" in rows["wildfire_fm"]["change"]
    assert "best nonzero -0.014141" in rows["wildfire_fm"]["change"]
    assert "0.3775 / 0.2870" in rows["m4_proxy"]["best"]
    assert "0.3508 / 0.2551" in rows["m4_proxy"]["initial"]
    assert "0.348049 / 0.256569" in rows["asufm"]["best"]
    assert all("not PS1" in r["dataset"] or "synthetic only" in r["dataset"] for r in rows.values())


def test_every_result_file_is_found_and_scores_are_probabilities():
    e = evidence.collect()
    assert all(e[k] for k in ("damage", "reliability", "synthetic", "crew", "satellite", "improved"))
    for level in e["damage"]["pr_auc"].values():
        assert all(0 <= v <= 1 for model in level.values() for v in model.values())


def test_missing_files_become_none(monkeypatch, tmp_path):
    for name in ("OUTPUTS", "SYNTHETIC", "R5", "M5_GATE", "M5_EVAL", "M7_FOLLOWUP", "M7_BEST",
                 "WILDFIRE_FM", "M4_PROXY", "ASUFM"):
        monkeypatch.setattr(evidence, name, tmp_path / "missing")
    e = evidence.collect()
    assert [e[k] for k in ("damage", "reliability", "synthetic", "crew", "satellite", "improved")] == [None] * 6


def test_json_cannot_close_the_script(monkeypatch):
    monkeypatch.setattr(evidence, "TESTED", [{"name": "</script>"}])
    assert "<" not in evidence.as_script_json()
