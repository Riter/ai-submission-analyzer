"""Exercise the release using synthetic submissions and locally generated credentials."""

from __future__ import annotations

import argparse
import json
import os
import secrets
from pathlib import Path
from time import monotonic, sleep
from urllib.request import Request, urlopen
from uuid import uuid4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "verify"))
    parser.add_argument("--directory", type=Path, default=Path("out"))
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--analyzer", default="threshold:jaccard")
    args = parser.parse_args()
    auth = args.directory / "auth.json"
    state = args.directory / "demo-state.json"

    if args.action == "prepare":
        args.directory.mkdir(parents=True, exist_ok=True)
        tokens = {role: secrets.token_urlsafe(24) for role in ("student", "peer", "teacher")}
        entries = {
            tokens["student"]: {"role": "student", "id": "demo-student"},
            tokens["peer"]: {"role": "student", "id": "demo-peer"},
            tokens["teacher"]: {"role": "teacher", "id": "demo-teacher", "assignment_ids": ["lab-01-fizzbuzz"]},
        }
        with open(auth, "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as target:
            json.dump(entries, target)
        return

    credentials = json.loads(auth.read_text())
    tokens = {entry["id"]: token for token, entry in credentials.items()}

    def request(path, role, body=None, *, key=None):
        headers = {"Authorization": f"Bearer {tokens[role]}"}
        if key:
            headers["Idempotency-Key"] = key
        payload = None if body is None else json.dumps(body).encode()
        if payload is not None:
            headers["Content-Type"] = "application/json"
        with urlopen(Request(args.url + path, data=payload, headers=headers), timeout=5) as response:
            return json.load(response)

    if args.action == "run":
        with Path("datasets/lab2/submissions.jsonl").open() as source:
            sample = json.loads(next(source))
        submission_id, peer_id = str(uuid4()), str(uuid4())
        for identifier, student in ((submission_id, "demo-student"), (peer_id, "demo-peer")):
            request("/submissions", student, sample | {
                "submission_id": identifier, "student_id": student,
                "ai_declaration": {"used": False, "tools": [], "description": "Synthetic demo"},
            })
        job = request(f"/submissions/{submission_id}/analysis", "demo-student",
                      {"analyzer_id": args.analyzer}, key=submission_id)
        deadline = monotonic() + 30
        while job["status"] in ("pending", "running") and monotonic() < deadline:
            sleep(0.1)
            job = request(f"/jobs/{job['job_id']}", "demo-student")
        if job["status"] != "succeeded":
            raise RuntimeError(f"demo analysis ended with {job['status']}")
        path = f"/submissions/{submission_id}/reports"
        [report] = request(path, "demo-teacher")
        if report["analyzer_id"] != args.analyzer:
            raise RuntimeError(f"requested analyzer did not serve the demo: {report['analyzer_id']}")
        decisions = f"/reports/{report['report_id']}/decisions"
        first = request(decisions, "demo-teacher", {"outcome": "needs_clarification", "rationale": "Explain your approach."})
        last = request(decisions, "demo-teacher", {"outcome": "no_issue", "rationale": "Clarification accepted."})
        state.write_text(json.dumps({"report_path": path, "report": report, "path": decisions, "teacher": [first, last]}))

    expected = json.loads(state.read_text())
    assert request(expected["report_path"], "demo-student") == [expected["report"]]
    assert request(expected["path"], "demo-teacher") == expected["teacher"]
    last = expected["teacher"][-1]
    assert request(expected["path"], "demo-student") == [{key: last[key] for key in ("outcome", "rationale", "created_at")}]
    print(json.dumps({"report_id": expected["report"]["report_id"], "outcome": last["outcome"], "decisions": 2}))


if __name__ == "__main__":
    main()
