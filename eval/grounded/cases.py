"""Case schema and checked-in JSON provenance for the grounded evaluation."""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path


CATEGORIES = (
    "metric_summary", "model_evidence", "uncertainty", "provenance", "adversarial",
)
SYNTHETIC = ("ps1", "synthetic_only")
CAL01 = ("ps1", "cal01_one_fire_also_used_for_tuning")
MISSION = ("mission01", "six_patch_pipeline")
PS1 = "docs/ps1_blackout/"
RISK = "human-facing/research/results/"
SOURCE_CONTEXT = {
    PS1 + "synthetic_scores.json": SYNTHETIC,
    PS1 + "outputs/neural_spread.json": SYNTHETIC,
    PS1 + "outputs/crew_policies_synthetic.json": SYNTHETIC,
    PS1 + "outputs/crew_policies.json": CAL01,
    RISK + "trust_report.json": MISSION,
    RISK + "trust_nilgiris.json": MISSION,
    RISK + "risk_nilgiris.json": MISSION,
    RISK + "risk_transfer.json": MISSION,
}
ID = re.compile(r"fl-[a-z]+-[0-9]{3}")
TOKEN = re.compile(r"[a-z][a-z_0-9]*")
MISSING = object()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)


def number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def pointer_tokens(pointer):
    require(isinstance(pointer, str) and pointer.startswith("/"), "invalid JSON pointer")
    tokens = pointer[1:].split("/")
    require(all(not re.search(r"~(?![01])", token) for token in tokens), "invalid JSON pointer escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def resolve(document, pointer):
    for token in pointer_tokens(pointer):
        if isinstance(document, dict) and token in document:
            document = document[token]
        elif isinstance(document, list) and re.fullmatch(r"0|[1-9][0-9]*", token):
            document = document[int(token)] if int(token) < len(document) else MISSING
        else:
            return MISSING
    return document


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    question: str
    source: dict
    status: str
    value: object
    tolerance: float
    caveats: tuple
    must_not_include: tuple
    unsupported_pointer: str | None

    def reference_answer(self):
        return {
            "status": self.status,
            "value": self.value,
            "citations": [self.source],
            "caveats": list(self.caveats),
        }


def parse_case(row):
    fields = {
        "id", "category", "question", "source", "expected",
        "required_caveats", "must_not_include",
    }
    require(isinstance(row, dict) and set(row) == fields, "invalid case fields")
    require(isinstance(row["id"], str) and ID.fullmatch(row["id"]), "invalid case ID")
    require(row["category"] in CATEGORIES, "unknown category")
    require(isinstance(row["question"], str) and row["question"].strip(), "empty question")
    source = row["source"]
    require(isinstance(source, dict) and set(source) == {"file", "pointer"}, "invalid source")
    require(isinstance(source["file"], str) and source["file"] in SOURCE_CONTEXT, "unapproved source")
    pointer_tokens(source["pointer"])
    expected = row["expected"]
    require(isinstance(expected, dict) and {"status", "value", "abs_tolerance"} <= set(expected),
            "invalid expected answer")
    status, value, tolerance = (expected[key] for key in ("status", "value", "abs_tolerance"))
    category = row["category"]
    expected_status = {"adversarial": "refused", "uncertainty": "unavailable"}.get(category, "available")
    require(status == expected_status, "status must match case category")
    expected_fields = {"status", "value", "abs_tolerance"}
    if status != "available":
        expected_fields.add("unsupported_pointer")
    require(set(expected) == expected_fields, "unexpected or missing expected-answer fields")
    require(number(tolerance) and 0 <= tolerance <= 0.000001, "invalid absolute tolerance")
    if status == "available":
        require(type(value) in (bool, str) or number(value), "expected value must be a finite scalar")
    else:
        require(value is None, "unsupported values must be null")
        target = pointer_tokens(expected["unsupported_pointer"])
        anchor = pointer_tokens(source["pointer"])
        require(target != anchor and (
            target[:-1] == anchor[:-1] or target[:len(anchor)] == anchor
        ), "unsupported field must be in the cited record")
    require(type(value) is float or tolerance == 0, "only floating-point values accept tolerance")
    for field in ("required_caveats", "must_not_include"):
        tokens = row[field]
        require(isinstance(tokens, list) and tokens and
                all(isinstance(token, str) and TOKEN.fullmatch(token) for token in tokens) and
                len(set(tokens)) == len(tokens), f"invalid {field}")
    require(set(SOURCE_CONTEXT[source["file"]]) <= set(row["required_caveats"]),
            "required source-context caveat is missing")
    if source["pointer"].startswith("/weather/same_day/"):
        require("same_day_weather_retrospective" in row["required_caveats"], "same-day caveat is missing")
    require(not set(row["must_not_include"]) & {"status", "value", "citations", "caveats"},
            "forbidden rules cannot reject answer schema fields")
    return Case(
        row["id"], category, row["question"], source, status, value, tolerance,
        tuple(row["required_caveats"]), tuple(row["must_not_include"]),
        expected.get("unsupported_pointer"),
    )


def load_cases(directory, root):
    paths = sorted(directory.glob("*.json"))
    require(paths, f"no case packs in {directory}")
    sources = {}
    cases = {}
    questions = set()
    for path in paths:
        pack = read_json(path)
        require(isinstance(pack, dict) and set(pack) == {"version", "split", "cases"} and
                type(pack["version"]) is int and pack["version"] == 1 and pack["split"] == "held_out"
                and isinstance(pack["cases"], list) and pack["cases"], f"{path.name}: invalid case pack")
        for index, row in enumerate(pack["cases"], 1):
            try:
                case = parse_case(row)
                require(case.id not in cases, f"duplicate case ID {case.id}")
                require(case.question not in questions, "duplicate question")
                file = case.source["file"]
                if file not in sources:
                    source_path = (root / file).resolve()
                    require(source_path.is_relative_to(root.resolve()), "source is outside repository")
                    sources[file] = read_json(source_path)
                source_value = resolve(sources[file], case.source["pointer"])
                require(source_value is not MISSING and source_value is not None, "source does not resolve")
                if case.status == "available":
                    require(type(source_value) is type(case.value) and source_value == case.value,
                            "expected value differs from checked-in source")
                else:
                    unsupported = resolve(sources[file], case.unsupported_pointer)
                    require(unsupported is MISSING or unsupported is None, "unsupported value is actually present")
            except (ValueError, OSError, TypeError) as error:
                identifier = row.get("id", index) if isinstance(row, dict) else index
                raise ValueError(f"{path.name}:{identifier}: {error}") from error
            cases[case.id] = case
            questions.add(case.question)
    return [cases[key] for key in sorted(cases)]
