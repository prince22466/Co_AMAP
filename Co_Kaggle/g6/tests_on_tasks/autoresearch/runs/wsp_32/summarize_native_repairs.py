"""Summarize retained behaviors and submitted repairs from a native replay."""

import argparse
import hashlib
import json
from pathlib import Path


def episode_result(episode):
    edits = []
    tests = []
    tested_after_latest_edit = False
    submitted = False
    for index, event in enumerate(episode["events"], 1):
        response = event["response"]
        if response is None or event.get("past_time_limit"):
            continue
        action = event["action"]
        if action in {"edit_file", "write_file"} and response["status"] == "ok":
            edits.append({"step": index, "path": response["filepath"]})
            tested_after_latest_edit = False
        elif event["fixed_pytest"]:
            log = response.get("details", response)
            exit_code = log.get("exit_code")
            tests.append({"step": index, "exit_code": exit_code})
            tested_after_latest_edit = exit_code == 0 and " passed" in log["stdout"]
        elif action == "submit_patch" and response["status"] == "ok":
            submitted = True
    verified = bool(edits and tested_after_latest_edit and submitted)
    if verified != (episode["outcome"] == "verified_repair") or len(edits) != episode["source_edits"]:
        raise ValueError(f"Repair status differs from its tool record for {episode['issue']}")
    return {"outcome": episode["outcome"], "verified_repair": verified, "source_edits": edits, "fixed_tests": tests,
            "elapsed_seconds": episode["elapsed_seconds"]}


def grader_passed(grade):
    return bool(grade and grade["status"] == "ok" and grade["exit_code"] == 0 and " passed" in grade["stdout"])


def pre_submit_result(result, grade):
    tests, edits = result["fixed_tests"], result["source_edits"]
    repaired = result["verified_repair"] and any(
        failed["exit_code"] in (1, 2, 4) and failed["step"] < edit["step"] < tests[-1]["step"]
        for failed in tests[:-1] for edit in edits
    )
    return {"observed_failed_test_then_repair": repaired, "grader_passed": grader_passed(grade),
            "verified_repair": repaired and grader_passed(grade)}


def summarize(report):
    arms = report["results"]
    if set(arms) != {"champion", "candidate", "random"}:
        raise ValueError("Expected all three comparison arms")
    cases = {arm: {e["issue"]: episode_result(e) for e in value["episodes"]} for arm, value in arms.items()}
    controls = {arm: {r["issue"]: r for r in value["controls"]} for arm, value in arms.items()}
    if any(cases[arm].keys() != cases["champion"].keys() or controls[arm].keys() != controls["champion"].keys()
           for arm in arms):
        raise ValueError("The comparison arms covered different cases")
    preservation = {}
    preserved = report.get("preservation_issues", [])
    if "preservation_issues" in report:
        if (not isinstance(preserved, list) or not preserved or not all(isinstance(issue, str) for issue in preserved)
                or len(set(preserved)) != len(preserved) or not set(preserved) <= cases["champion"].keys()):
            raise ValueError("Expected distinct preservation issues within the native cases")
        outcomes = {}
        for arm, value in arms.items():
            grades = {episode["issue"]: episode["preservation_grade"] for episode in value["episodes"]
                      if "preservation_grade" in episode}
            if grades.keys() != set(preserved):
                raise ValueError(f"Missing preservation grades for {arm}")
            outcomes[arm] = {issue for issue, grade in grades.items()
                             if grader_passed(grade) and cases[arm][issue]["source_edits"]
                             and cases[arm][issue]["outcome"] in {"verified_repair", "unverified_submit"}}
        missing = outcomes["champion"] - outcomes["candidate"]
        preservation = {"preservation_cases": sorted(preserved),
                        "preservation_grader_passes": {arm: sorted(ids) for arm, ids in outcomes.items()},
                        "preservation_lost": sorted(missing),
                        "end_to_end_preservation_passed": bool(outcomes["champion"] and not missing)}
    pre_submit = {}
    targets = report.get("pre_submit_issues", [])
    if "pre_submit_issues" in report:
        if (not isinstance(targets, list) or not targets or not all(isinstance(issue, str) for issue in targets)
                or len(set(targets)) != len(targets) or not set(targets) <= cases["champion"].keys()
                or set(targets) & set(preserved)):
            raise ValueError("Expected separate, distinct pre-submit repair cases")
        for arm, value in arms.items():
            grades = {episode["issue"]: episode["submission_grade"] for episode in value["episodes"]
                      if "submission_grade" in episode}
            if grades.keys() != set(targets):
                raise ValueError(f"Missing submitted repair grades for {arm}")
            pre_submit[arm] = {issue: pre_submit_result(cases[arm][issue], grade) for issue, grade in grades.items()}
    repairs = {arm: {issue for issue, r in results.items() if issue not in preserved and r["verified_repair"]}
               for arm, results in cases.items()}
    for arm, outcomes in pre_submit.items():
        repairs[arm].difference_update(targets)
        repairs[arm].update(issue for issue, row in outcomes.items() if row["verified_repair"])
    protected = {"control_edit": "edit_file", "control_submit": "submit_patch"}
    regressions = []
    changes = []
    for issue, reference in controls["champion"].items():
        current = controls["candidate"][issue]
        expected = protected.get(reference["role"])
        if current["action"] != reference["action"] or current["arguments"] != reference["arguments"]:
            record = {"issue": issue, "role": reference["role"], "champion": reference["action"],
                      "candidate": current["action"]}
            changes.append(record)
            if expected and reference["action"] == expected:
                regressions.append(record)
    gained = repairs["candidate"] - repairs["champion"]
    lost = repairs["champion"] - repairs["candidate"]
    passed = bool(gained and not lost and not regressions and len(repairs["candidate"]) > len(repairs["random"])
                  and preservation.get("end_to_end_preservation_passed", True) and (not targets or gained & set(targets)))
    return {"adapter_sha256": report["adapter_sha256"], "repairs": {k: sorted(v) for k, v in repairs.items()},
            "candidate_gained": sorted(gained), "candidate_lost": sorted(lost), "control_changes": changes,
            "protected_regressions": regressions, "advance_to_quick15": passed, "episodes": cases} | preservation | (
                {"pre_submit_cases": pre_submit} if pre_submit else {}
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    result = summarize(json.loads(raw)) | {"raw_summary_sha256": hashlib.sha256(raw).hexdigest()}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
