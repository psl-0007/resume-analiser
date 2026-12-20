"""Local API + static server for docs/index.html's live demo.

This is separate from app.py (the Streamlit UI). It exists only so the plain,
static explainer page in docs/ can call the same underlying logic
(utils/app_logic.py) from two buttons — "Upload CVs for analysis" and
"Create job posting" — over a small JSON API, instead of embedding Streamlit.

Run with:  .venv/bin/python web_server.py
Then open: http://localhost:8787
"""
from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from agents.cv_analyzer import build_results_table, github_url_for, linkedin_url_for
from utils.app_logic import (
    UserFacingError,
    get_result_details,
    make_posting,
    rank_results,
    resolve_jd_text,
    run_analysis,
)
from utils.config import get_settings
from utils.llm import LLMClient
from utils.storage import get_storage

PROJECT_ROOT = Path(__file__).resolve().parent
DOCS_DIR = PROJECT_ROOT / "docs"

app = Flask(__name__, static_folder=None)

_settings = get_settings()
_llm = LLMClient(_settings)
_storage = get_storage(_settings)


def _jd_text_from_request() -> str:
    pasted = request.form.get("jd_text")
    upload = None
    jd_file = request.files.get("jd_file")
    if jd_file and jd_file.filename:
        upload = (jd_file.filename, jd_file.read())
    return resolve_jd_text(pasted, upload)


@app.get("/")
def index():
    return send_from_directory(DOCS_DIR, "index.html")


@app.get("/healthz")
def healthz():
    return jsonify({"ok": True})


@app.get("/<path:filename>")
def static_files(filename: str):
    return send_from_directory(DOCS_DIR, filename)


@app.post("/api/analyze")
def api_analyze():
    try:
        jd_text = _jd_text_from_request()
        cv_files = [
            (f.filename, f.read())
            for f in request.files.getlist("cvs")
            if f and f.filename
        ]
        if not cv_files:
            raise UserFacingError("Please attach at least one CV (PDF or DOCX).")

        outcome = run_analysis(
            jd_text,
            cv_files,
            _llm,
            _settings,
            _storage,
            verify_links=False,  # the live demo skips GitHub/link checks (needs a headless browser)
        )
        table = build_results_table(outcome.results)
        ranked = rank_results(outcome.results)
        candidates = [
            {
                **get_result_details(result),
                "rank": i + 1,
                "linkedin_url": linkedin_url_for(result),
                "github_url": github_url_for(result),
            }
            for i, (_, result) in enumerate(ranked)
        ]
        return jsonify(
            {
                "ok": True,
                "run_id": outcome.run_id,
                "role": outcome.jd.title if outcome.jd else None,
                "candidates": candidates,
                "table": table,
            }
        )
    except UserFacingError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001 - surfaced to the demo page, never silently swallowed
        return jsonify({"ok": False, "error": f"Unexpected error: {exc}"}), 500


@app.post("/api/posting")
def api_posting():
    try:
        jd_text = _jd_text_from_request()
        outcome = make_posting(jd_text, _llm, _storage)
        return jsonify(
            {
                "ok": True,
                "posting_markdown": outcome.posting.markdown,
                "platform": outcome.recommendation.platform,
                "platform_reason": outcome.recommendation.reason,
                "company_note": outcome.company_note,
            }
        )
    except UserFacingError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        return jsonify({"ok": False, "error": f"Unexpected error: {exc}"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 8787)), debug=False)
