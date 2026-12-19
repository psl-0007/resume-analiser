"""Browser-free logic behind app.py (so it can be unit-tested without Streamlit).

Everything here is advisory: nothing rejects a candidate. A human makes the final decision.
"""
from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from agents.cv_analyzer import analyze_batch, parse_jd, score_candidate
from agents.job_poster import extract_jd_fields, generate_posting, recommend_platform, search_web
from agents.verifier import compare_linkedin_text, linkedin_pdf_to_text, verify_candidate
from utils.config import Settings
from utils.llm import LLMError, LLMNotConfiguredError
from utils.parser import ParseError, extract_text_and_links
from utils.schemas import (
    CandidateResult,
    CheckStatus,
    JobDescription,
    JobPosting,
    LinkedInResult,
    PlatformRecommendation,
    VerificationReport,
)
from utils.storage import Storage, SupabaseStorage, new_run_id

try:  # provided by agents.cv_analyzer; the fallback keeps the app usable if it is absent
    from agents.cv_analyzer import result_details as _result_details
except ImportError:  # pragma: no cover - exercised only on older cv_analyzer versions
    _result_details = None

try:  # one JD extraction shared by the posting and the platform recommendation
    from agents.job_poster import make_posting as _poster_make_posting
except ImportError:  # pragma: no cover - exercised only on older job_poster versions
    _poster_make_posting = None

logger = logging.getLogger(__name__)

ADVISORY_NOTE = "Scores are advisory; a human makes the final decision."

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CVS_DIR = PROJECT_ROOT / "data" / "sample_cvs"
SAMPLE_JDS_DIR = PROJECT_ROOT / "data" / "sample_jds"


def list_sample_jds(base_dir: Path = SAMPLE_JDS_DIR) -> list[tuple[str, str]]:
    """Return sorted (human_label, text) pairs from sample JD .txt files."""
    if not base_dir.is_dir():
        return []
    out: list[tuple[str, str]] = []
    for path in sorted(base_dir.glob("*.txt")):
        label = path.stem.replace("_", " ").title()
        out.append((label, path.read_text(encoding="utf-8", errors="replace")))
    return out


def list_sample_cvs(base_dir: Path = SAMPLE_CVS_DIR) -> list[Path]:
    """Return sorted sample CV file paths (.pdf / .docx)."""
    if not base_dir.is_dir():
        return []
    return sorted(p for p in base_dir.iterdir() if p.is_file() and p.suffix.lower() in (".pdf", ".docx"))


def load_sample_cv_files(paths: list[Path]) -> list[tuple[str, bytes]]:
    """Read selected sample CV paths into (file_name, bytes) tuples."""
    return [(p.name, p.read_bytes()) for p in paths if p.is_file()]

MISSING_KEY_MESSAGE = (
    "OPENROUTER_API_KEY is not set, so the AI features are switched off. "
    "To fix it: copy `.env.example` to `.env`, put your OpenRouter API key after "
    "`OPENROUTER_API_KEY=`, save the file and restart the app. "
    "(A free key can be created at https://openrouter.ai/keys.)"
)

_UNVERIFIED = (CheckStatus.COULD_NOT_VERIFY, CheckStatus.FAILED)


class UserFacingError(Exception):
    """An error whose message is safe and useful to show to the recruiter as-is."""


# --------------------------------------------------------------------------
# Configuration / status
# --------------------------------------------------------------------------
def llm_is_configured(llm: Any) -> bool:
    return bool(getattr(llm, "configured", False))


def require_llm(llm: Any) -> None:
    if not llm_is_configured(llm):
        raise UserFacingError(MISSING_KEY_MESSAGE)


def service_status(settings: Settings, storage: Storage | None = None) -> list[tuple[str, str]]:
    """(label, value) pairs for the sidebar. Never includes any key or token value."""
    if isinstance(storage, SupabaseStorage):
        store = "Supabase"
    elif settings.supabase_url and settings.supabase_key:
        store = "local SQLite (Supabase configured but unavailable)" if storage is not None else "Supabase"
    else:
        store = "local SQLite"
    return [
        ("LLM model", settings.llm_model),
        ("OpenRouter API key", "set" if settings.openrouter_api_key else "MISSING (required)"),
        ("GitHub token", "yes" if settings.github_token else "no (lower rate limits)"),
        ("Storage", store),
    ]


# --------------------------------------------------------------------------
# JD input
# --------------------------------------------------------------------------
def read_jd_file(file_name: str, data: bytes) -> str:
    """Text of an uploaded JD (.txt, .pdf or .docx)."""
    suffix = Path(file_name).suffix.lower()
    try:
        if suffix == ".txt":
            text = data.decode("utf-8", errors="replace")
        elif suffix in (".pdf", ".docx"):
            text = extract_text_and_links(file_name, data)[0]
        else:
            raise UserFacingError(f"Unsupported job description file '{file_name}'. Use .txt, .pdf or .docx.")
    except ParseError as exc:
        raise UserFacingError(f"Could not read the job description file '{file_name}': {exc}") from exc
    if not text.strip():
        raise UserFacingError(f"The job description file '{file_name}' contains no readable text.")
    return text


def resolve_jd_text(pasted: str | None, upload: tuple[str, bytes] | None) -> str:
    """Pasted text wins; otherwise the uploaded file; otherwise an error."""
    if pasted and pasted.strip():
        return pasted
    if upload is not None:
        return read_jd_file(upload[0], upload[1])
    raise UserFacingError("Please paste the job description or upload a JD file.")


# --------------------------------------------------------------------------
# Feature 1: CV analysis
# --------------------------------------------------------------------------
class _JDCachingLLM:
    """Proxy that answers the JobDescription request from a cache.

    run_analysis parses the JD first (for a friendly error and to keep it for re-scoring);
    analyze_batch would parse it again, so this avoids a second LLM call and guarantees the
    same JD is used throughout.
    """

    def __init__(self, llm: Any, jd: JobDescription) -> None:
        self._llm = llm
        self._jd = jd

    def complete_json(self, system: str, user: str, schema: type, **kwargs: Any):
        if schema is JobDescription:
            return self._jd
        return self._llm.complete_json(system, user, schema, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._llm, name)


@dataclass
class AnalysisOutcome:
    results: list[CandidateResult]
    jd: JobDescription
    run_id: str
    notes: list[str] = field(default_factory=list)


def run_analysis(
    jd_text: str,
    files: list[tuple[str, bytes]],
    llm: Any,
    settings: Settings,
    storage: Storage | None = None,
    *,
    verify_fn: Callable[..., VerificationReport] | None = None,
    verify_links: bool = True,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> AnalysisOutcome:
    """Parse the JD, analyse every CV, verify links, score. Raises UserFacingError for JD problems.

    verify_fn defaults to the real verifier (GitHub API + headless browser) when verify_links is
    True. Setting verify_links=False skips external link checks for faster CV-only test runs.
    Per-CV problems never raise; they end up in CandidateResult.errors.
    """
    require_llm(llm)
    if not files:
        raise UserFacingError("Please upload at least one CV (PDF or DOCX).")
    try:
        jd = parse_jd(jd_text, llm)
    except ValueError as exc:
        raise UserFacingError(f"The job description could not be used: {exc}") from exc
    except LLMNotConfiguredError as exc:
        raise UserFacingError(MISSING_KEY_MESSAGE) from exc
    except LLMError as exc:
        raise UserFacingError(
            f"The AI model could not read the job description: {exc} "
            "Try again in a minute, or change the model (LLM_MODEL in .env or config.toml)."
        ) from exc

    active_verify_fn: Callable[..., VerificationReport] | None = verify_fn
    if active_verify_fn is None and verify_links:
        def active_verify_fn(profile):  # noqa: E306 - real verifier, one browser per candidate
            return verify_candidate(profile, settings, llm=llm)

    run_id = new_run_id()
    results = analyze_batch(
        jd_text,
        files,
        _JDCachingLLM(llm, jd),
        verify_fn=active_verify_fn,
        storage=storage,
        run_id=run_id,
        progress_cb=progress_cb,
    )
    return AnalysisOutcome(results=results, jd=jd, run_id=run_id)


def rank_results(results: list[CandidateResult]) -> list[tuple[int, CandidateResult]]:
    """(original index, result) in the same order as build_results_table (best score first)."""
    indexed = list(enumerate(results))
    indexed.sort(key=lambda t: (t[1].score is None, -(t[1].score.score if t[1].score else 0.0)))
    return indexed


def unreadable_results(results: list[CandidateResult]) -> list[CandidateResult]:
    """Results with no score (the CV could not be read or scored): the recruiter must look manually."""
    return [r for r in results if r.score is None]


def linkedin_failure_message(result: CandidateResult) -> str | None:
    """'LinkedIn check failed: <reason> — <url>' when the LinkedIn check could not be completed."""
    li = result.verification.linkedin if result.verification else None
    if li is None or li.status not in _UNVERIFIED:
        return None
    reason = li.failure_reason or "unknown reason"
    url = li.url or result.profile.links.linkedin
    return f"LinkedIn check failed: {reason}" + (f" — {url}" if url else "")


def needs_linkedin_fallback(result: CandidateResult) -> bool:
    """Offer the paste / PDF fallback when a LinkedIn check was attempted but could not be completed."""
    return linkedin_failure_message(result) is not None


def _fallback_result_details(result: CandidateResult) -> dict:
    score = result.score
    checks = result.verification.all_checks() if result.verification else []
    return {
        "name": result.profile.name or result.profile.source_file or "Unknown",
        "source_file": result.profile.source_file,
        "score": score.score if score else None,
        "confidence": score.confidence if score else None,
        "reasons": list(score.reasons) if score else [],
        "verification_notes": list(score.verification_notes) if score else [],
        "matched_skills": list(score.matched_skills) if score else [],
        "missing_skills": list(score.missing_skills) if score else [],
        "errors": list(result.errors),
        "link_checks": [
            {
                "kind": c.kind,
                "url": c.url,
                "status": c.status.value,
                "summary": c.summary,
                "screenshot_path": c.screenshot_path,
                "error": c.error,
            }
            for c in checks
        ],
    }


def get_result_details(result: CandidateResult) -> dict:
    if _result_details is not None:
        return _result_details(result)
    return _fallback_result_details(result)


def apply_linkedin_fallback(
    result: CandidateResult,
    text: str | None,
    source: str,
    llm: Any,
    storage: Storage | None,
    jd: JobDescription,
    *,
    pdf_bytes: bytes | None = None,
    candidate_id: str | None = None,
) -> CandidateResult:
    """Compare pasted LinkedIn text (or a LinkedIn PDF export) with the CV and re-score.

    `source` is "pasted_text" or "pdf_export". With pdf_bytes the PDF is converted to text first.
    Returns a new CandidateResult: verification.linkedin is replaced, every new link check is
    logged via storage.log_link_check, and the score is recomputed. The input is not modified.
    """
    if source not in ("pasted_text", "pdf_export"):
        raise ValueError(f"unknown LinkedIn fallback source: {source!r}")
    if pdf_bytes is not None:
        try:
            text = linkedin_pdf_to_text(pdf_bytes)
        except Exception as exc:  # noqa: BLE001 - bad/corrupt PDF
            raise UserFacingError(f"Could not read the LinkedIn PDF: {exc}") from exc
    if not text or len(text.strip()) < 20:
        raise UserFacingError(
            "There is no LinkedIn text to compare. Paste the profile text or upload the LinkedIn PDF export."
        )

    li: LinkedInResult = compare_linkedin_text(
        result.profile, text, source=source, llm=llm, url=result.profile.links.linkedin  # type: ignore[arg-type]
    )
    if storage is not None:
        for check in li.checks:
            try:
                storage.log_link_check(candidate_id, check)
            except Exception as exc:  # noqa: BLE001 - logging must not lose the comparison
                logger.warning("Could not log LinkedIn check: %s", exc)

    verification = (result.verification or VerificationReport()).model_copy(update={"linkedin": li})
    new = result.model_copy(update={"verification": verification}, deep=True)
    try:
        new.score = score_candidate(new.profile, jd, verification, llm)
    except Exception as exc:  # noqa: BLE001 - keep the old score, say so
        logger.warning("Re-scoring failed: %s", exc)
        new.errors.append(f"Re-scoring after the LinkedIn comparison failed: {type(exc).__name__}: {exc}")
    return new


# --------------------------------------------------------------------------
# Feature 2: job posting
# --------------------------------------------------------------------------
@dataclass
class PostingOutcome:
    posting: JobPosting
    recommendation: PlatformRecommendation
    company_note: str | None
    posting_id: str | None = None


def company_research_note(posting: JobPosting) -> str | None:
    """Explain a missing 'About the Company' section (nothing found vs the LLM failing)."""
    if posting.about_company:
        return None
    if not posting.company:
        return "No company name was found in the JD, so no company research was done."
    if posting.about_company_sources:
        return (
            "Web results were found for the company, but the AI model could not write a summary "
            "(the model call failed or returned nothing). Add the 'About the Company' section by hand. "
            "Sources found: " + ", ".join(posting.about_company_sources)
        )
    return f"No reliable information about '{posting.company}' was found online; add the 'About the Company' section by hand."


def _generate_posting_and_platform(
    jd_text: str, llm: Any, search_fn: Callable[..., list[dict]]
) -> tuple[JobPosting, PlatformRecommendation]:
    if _poster_make_posting is not None:
        return _poster_make_posting(jd_text, llm, search_fn=search_fn)
    # Fallback for job_poster versions without make_posting.
    jd = extract_jd_fields(jd_text, llm)
    posting = generate_posting(jd_text, llm, search_fn=search_fn)
    return posting, recommend_platform(jd, llm)


def make_posting(
    jd_text: str,
    llm: Any,
    storage: Storage | None = None,
    *,
    search_fn: Callable[..., list[dict]] = search_web,
) -> PostingOutcome:
    """JD text -> posting + platform recommendation, saved via storage.save_job_posting."""
    require_llm(llm)
    try:
        posting, recommendation = _generate_posting_and_platform(jd_text, llm, search_fn)
    except ValueError as exc:
        raise UserFacingError(f"The job description could not be used: {exc}") from exc
    except LLMNotConfiguredError as exc:
        raise UserFacingError(MISSING_KEY_MESSAGE) from exc
    except LLMError as exc:
        raise UserFacingError(
            f"The AI model could not read the job description: {exc} "
            "Try again in a minute, or change the model (LLM_MODEL in .env or config.toml)."
        ) from exc

    posting_id = None
    if storage is not None:
        try:
            posting_id = storage.save_job_posting(posting, recommendation)
        except Exception as exc:  # noqa: BLE001 - never lose the posting because of storage
            logger.warning("Saving the job posting failed: %s", exc)
    return PostingOutcome(
        posting=posting,
        recommendation=recommendation,
        company_note=company_research_note(posting),
        posting_id=posting_id,
    )


def results_csv(table: list[dict]) -> bytes:
    """CSV (UTF-8 with BOM so Excel shows non-ASCII names correctly) of the results table."""
    import csv

    buf = io.StringIO()
    if table:
        writer = csv.DictWriter(buf, fieldnames=list(table[0].keys()))
        writer.writeheader()
        writer.writerows(table)
    return ("﻿" + buf.getvalue()).encode("utf-8")
