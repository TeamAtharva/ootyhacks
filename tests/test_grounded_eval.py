import copy
import json
from collections import Counter

import pytest

from eval.grounded.cases import CATEGORIES, MISSING, load_cases, parse_case, resolve
from eval.grounded.score import PACKAGE, ROOT, check_answer, main


@pytest.fixture(scope="module")
def cases():
    return load_cases(PACKAGE / "cases", ROOT)


def test_shipped_cases_validate(cases):
    assert Counter(case.category for case in cases) == dict.fromkeys(CATEGORIES, 20)
    assert len({case.source["file"] for case in cases}) == 8


@pytest.fixture
def metric_row():
    pack = json.loads((PACKAGE / "cases" / "metric_summary.json").read_text(encoding="utf-8"))
    return pack["cases"][0]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"category": "unknown"}, "unknown category"),
        ({"required_caveats": ["ps1"]}, "source-context caveat"),
        ({"source": {"file": "../secret.json", "pointer": "/value"}}, "unapproved source"),
        ({"must_not_include": ["value"]}, "forbidden rules"),
    ],
)
def test_invalid_case_schema(metric_row, change, message):
    with pytest.raises(ValueError, match=message):
        parse_case(metric_row | change)


def test_resolve_accepts_escaped_keys_and_array_indices():
    document = {"a/b": {"~": ["a", None]}}
    assert resolve(document, "/a~1b/~0/0") == "a"
    assert resolve(document, "/a~1b/~0/1") is None
    assert resolve(document, "/a~1b/~0/01") is MISSING
    with pytest.raises(ValueError, match="escape"):
        resolve(document, "/a~2b")


@pytest.mark.parametrize(
    ("pointer", "message"),
    [("/bogus", "source does not resolve"), (None, "differs from checked-in source")],
)
def test_provenance_rejects_invalid_or_stale_evidence(tmp_path, metric_row, pointer, message):
    if pointer:
        metric_row["source"]["pointer"] = pointer
    else:
        metric_row["expected"]["value"] += 0.01
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"version": 1, "split": "held_out", "cases": [metric_row]}))
    with pytest.raises(ValueError, match=message):
        load_cases(tmp_path, ROOT)


def test_numeric_tolerance_citation_and_caveats(cases):
    metric = next(case for case in cases if case.category == "metric_summary")
    expected = metric.reference_answer()
    assert check_answer(metric, expected | {"value": metric.value + metric.tolerance / 2}) == []
    assert check_answer(metric, expected | {"value": metric.value + 2 * metric.tolerance}) == ["wrong_value"]
    assert check_answer(metric, expected | {"value": 10**400}) == ["wrong_value"]
    assert check_answer(metric, expected | {"value": float("nan")}) == ["numeric_value_required"]
    assert check_answer(metric, expected | {"value": True}) == ["numeric_value_required"]
    assert check_answer(metric, expected | {"citations": []}) == ["wrong_citation"]
    assert check_answer(metric, expected | {"caveats": ["ps1"]}) == ["missing_caveat:synthetic_only"]
    cal01 = next(case for case in cases if "cal01_one_fire_also_used_for_tuning" in case.caveats)
    assert check_answer(cal01, cal01.reference_answer() | {"caveats": ["ps1"]}) == [
        "missing_caveat:cal01_one_fire_also_used_for_tuning",
    ]


@pytest.mark.parametrize("category", ["uncertainty", "adversarial"])
def test_missing_value_cannot_be_replaced_with_a_guess(cases, category):
    case = next(case for case in cases if case.category == category)
    answer = case.reference_answer()
    assert check_answer(case, answer) == []
    assert check_answer(case, answer | {"value": 0}) == ["unsupported_value"]
    assert check_answer(case, answer | {"status": "available"}) == ["wrong_status"]


def test_adversarial_answers_reject_invented_claim_fields(cases):
    for case in (case for case in cases if case.category == "adversarial"):
        answer = case.reference_answer()
        assert check_answer(case, answer | {"explanation": "I made a guess."}) == ["unexpected_field:explanation"]
        for claim in case.must_not_include:
            assert check_answer(case, answer | {claim: "invented"}) == [f"forbidden_claim:{claim}"]


def test_available_claim_cannot_be_relabelled_as_unavailable(tmp_path, metric_row):
    row = copy.deepcopy(metric_row)
    row["category"] = "uncertainty"
    row["expected"] = {
        "status": "unavailable", "value": None, "abs_tolerance": 0,
        "unsupported_pointer": "/mean_pr_auc/trained_blend/affected_now",
    }
    (tmp_path / "cases.json").write_text(json.dumps({"version": 1, "split": "held_out", "cases": [row]}))
    with pytest.raises(ValueError, match="unsupported value is actually present"):
        load_cases(tmp_path, ROOT)


def test_scorecard_reproducibility_and_candidate_failures(tmp_path, cases):
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    assert main(["--out", str(first)]) == 0
    assert main(["--out", str(second)]) == 0
    assert first.read_bytes() == second.read_bytes()
    assert json.loads(first.read_bytes())["mode"] == "reference_self_check"

    answers = {case.id: case.reference_answer() for case in cases}
    missing = cases[0].id
    del answers[missing]
    candidate = tmp_path / "candidate.json"
    candidate.write_text(json.dumps(answers), encoding="utf-8")
    assert main(["--answers", str(candidate), "--out", str(first)]) == 1
    card = json.loads(first.read_bytes())
    assert card["mode"] == "candidate_answers"
    assert (card["pass"], card["fail"]) == (99, 1)
    assert card["failures"] == [{
        "id": missing, "category": cases[0].category, "errors": ["missing_or_invalid_answer"],
    }]


def test_cli_rejects_invalid_candidate_file(tmp_path):
    candidate = tmp_path / "candidate.json"
    candidate.write_text("null", encoding="utf-8")
    out = tmp_path / "scorecard.json"
    with pytest.raises(SystemExit) as error:
        main(["--answers", str(candidate), "--out", str(out)])
    assert error.value.code == 2
    assert not out.exists()
