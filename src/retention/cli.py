"""Command line: `retention eval [--quick] [--gate] [--out DIR]`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .evaluate import run


def gate(r: dict) -> list[str]:  # type: ignore[type-arg]
    problems = []
    g = r["guardrail"]
    if g["caught"] != g["bad_drafts"] or g["wrongly_blocked"]:
        problems.append(f"guardrail: missed {g['missed']}, wrongly blocked {g['wrongly_blocked']}")
    for name, run_ in r["agent"].items():
        if run_["violations_in_sent_emails"] or run_["emailed_without_consent"]:
            problems.append(f"{name}: {run_['violations_in_sent_emails']} violations, {run_['emailed_without_consent']} without consent")
        if run_["holdout"] == 0:
            problems.append(f"{name}: no holdout group, the campaign could not be measured")
    return problems


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="retention")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval", help="run the evaluation")
    e.add_argument("--quick", action="store_true", help="fewer bootstrap resamples")
    e.add_argument("--gate", action="store_true", help="exit 1 if a guarantee is broken")
    e.add_argument("--out", type=Path, default=Path("eval/reports"))
    a = p.parse_args(argv)
    r = run(a.out, quick=a.quick)
    print((a.out / "summary.md").read_text(encoding="utf-8"))
    if a.gate:
        problems = gate(r)
        if problems:
            print("GATE FAILED\n" + "\n".join(problems), file=sys.stderr)
            print(json.dumps(r["guardrail"], indent=2), file=sys.stderr)
            return 1
        print("gate: passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
