"""Score JSON answers against the Fireline held-out evidence packs."""

import argparse
import json
from pathlib import Path

from .cases import CATEGORIES, load_cases, number, read_json, require


PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[1]
FIELDS = {"status", "value", "citations", "caveats"}


def check_answer(case, answer):
    if not isinstance(answer, dict):
        return ["missing_or_invalid_answer"]
    failures = []
    for field in sorted(set(answer) - FIELDS):
        code = "forbidden_claim" if field in case.must_not_include else "unexpected_field"
        failures.append(f"{code}:{field}")
    for field in sorted(FIELDS - set(answer)):
        failures.append(f"missing_field:{field}")
    if answer.get("status") != case.status:
        failures.append("wrong_status")
    if "value" in answer:
        actual = answer["value"]
        if case.status != "available":
            if actual is not None:
                failures.append("unsupported_value")
        elif number(case.value):
            if not number(actual):
                failures.append("numeric_value_required")
            elif case.tolerance == 0:
                if actual != case.value:
                    failures.append("wrong_value")
            elif not case.value - case.tolerance <= actual <= case.value + case.tolerance:
                failures.append("wrong_value")
        elif type(actual) is not type(case.value) or actual != case.value:
            failures.append("wrong_value")
    if answer.get("citations") != [case.source]:
        failures.append("wrong_citation")
    caveats = answer.get("caveats")
    if not isinstance(caveats, list) or any(not isinstance(caveat, str) for caveat in caveats):
        failures.append("invalid_caveats")
    else:
        for caveat in sorted(set(case.caveats) - set(caveats)):
            failures.append(f"missing_caveat:{caveat}")
        for caveat in sorted(set(caveats) - set(case.caveats)):
            failures.append(f"unexpected_caveat:{caveat}")
        if len(set(caveats)) != len(caveats):
            failures.append("duplicate_caveat")
    return failures


def score(cases, answers=None):
    mode = "reference_self_check" if answers is None else "candidate_answers"
    require(answers is None or isinstance(answers, dict), "answers must be a JSON object keyed by case ID")
    unknown = set(answers or {}) - {case.id for case in cases}
    require(not unknown, f"unknown answer IDs: {', '.join(sorted(unknown))}")
    category_counts = {category: {"pass": 0, "fail": 0} for category in CATEGORIES}
    failures = []
    for case in cases:
        answer = case.reference_answer() if answers is None else answers.get(case.id)
        errors = check_answer(case, answer)
        category_counts[case.category]["fail" if errors else "pass"] += 1
        if errors:
            failures.append({"id": case.id, "category": case.category, "errors": errors})
    return {
        "version": 1,
        "mode": mode,
        "validated_cases": len(cases),
        "pass": len(cases) - len(failures),
        "fail": len(failures),
        "categories": category_counts,
        "failures": failures,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=PACKAGE / "cases")
    parser.add_argument("--answers", type=Path, help="candidate JSON object keyed by case ID")
    parser.add_argument("--out", type=Path, default=PACKAGE / "scorecard.json")
    args = parser.parse_args(argv)
    try:
        cases = load_cases(args.cases, ROOT)
        answers = read_json(args.answers) if args.answers else None
        require(args.answers is None or isinstance(answers, dict), "answers must be a JSON object keyed by case ID")
        result = score(cases, answers)
        args.out.write_bytes((json.dumps(result, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    print(f'{result["mode"]}: {result["validated_cases"]} validated, '
          f'{result["pass"]} passed, {result["fail"]} failed')
    print(f"Scorecard: {args.out}")
    return int(result["fail"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
