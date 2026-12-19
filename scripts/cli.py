"""Headless CLI over the same logic app.py uses, for scripting and for the Claude skill.

Everything here is advisory: nothing rejects a candidate. A human makes the final decision.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.app_logic import UserFacingError, make_posting, run_analysis
from utils.config import get_settings
from utils.llm import LLMClient


def _read_files(paths: list[str]) -> list[tuple[str, bytes]]:
    files = []
    for raw in paths:
        p = Path(raw)
        files.append((p.name, p.read_bytes()))
    return files


def _read_jd(args: argparse.Namespace) -> str:
    if args.jd_file:
        return Path(args.jd_file).read_text(encoding="utf-8", errors="replace")
    return args.jd


def cmd_analyze(args: argparse.Namespace) -> int:
    settings = get_settings()
    llm = LLMClient(settings)
    jd_text = _read_jd(args)
    files = _read_files(args.cv)
    try:
        outcome = run_analysis(jd_text, files, llm, settings, verify_links=not args.no_verify)
    except UserFacingError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1

    payload = {
        "run_id": outcome.run_id,
        "job_description": outcome.jd.model_dump(),
        "results": [r.model_dump() for r in outcome.results],
    }
    print(json.dumps(payload, indent=2, default=str))
    return 0


def cmd_post(args: argparse.Namespace) -> int:
    settings = get_settings()
    llm = LLMClient(settings)
    jd_text = _read_jd(args)
    try:
        outcome = make_posting(jd_text, llm)
    except UserFacingError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1

    payload = {
        "posting": outcome.posting.model_dump(),
        "platform_recommendation": outcome.recommendation.model_dump(),
        "company_note": outcome.company_note,
    }
    print(json.dumps(payload, indent=2, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="resume-analyser",
        description="Score CVs against a job description, or draft a job posting from one.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="Score one or more CVs against a job description.")
    jd_group = analyze.add_mutually_exclusive_group(required=True)
    jd_group.add_argument("--jd", help="Job description text, given directly.")
    jd_group.add_argument("--jd-file", help="Path to a .txt file with the job description.")
    analyze.add_argument("--cv", nargs="+", required=True, help="Paths to CV files (.pdf, .docx).")
    analyze.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip GitHub/link verification (faster, no network calls beyond the LLM).",
    )
    analyze.set_defaults(func=cmd_analyze)

    post = sub.add_parser("post", help="Draft a job posting and platform recommendation from a JD.")
    post_group = post.add_mutually_exclusive_group(required=True)
    post_group.add_argument("--jd", help="Job description text, given directly.")
    post_group.add_argument("--jd-file", help="Path to a .txt file with the job description.")
    post.set_defaults(func=cmd_post)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
