"""AI HR Recruiter Agent: Streamlit entry point.

Run with:  .venv/bin/streamlit run app.py

All logic lives in utils/app_logic.py; this file only draws the screens.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from agents.cv_analyzer import build_results_table
from utils.app_logic import (
    ADVISORY_NOTE,
    MISSING_KEY_MESSAGE,
    UserFacingError,
    apply_linkedin_fallback,
    get_result_details,
    linkedin_failure_message,
    list_sample_cvs,
    list_sample_jds,
    llm_is_configured,
    load_sample_cv_files,
    make_posting,
    needs_linkedin_fallback,
    rank_results,
    resolve_jd_text,
    results_csv,
    run_analysis,
    service_status,
    unreadable_results,
)
from utils.config import get_settings
from utils.llm import LLMClient
from utils.schemas import RESULTS_COLUMNS
from utils.storage import get_storage

CHOICE_CVS = "Upload CVs for analysis"
CHOICE_POSTING = "Create Job Posting"


# --------------------------------------------------------------------------
# Cached resources (one LLMClient for the whole process: it remembers whether the
# model rejected JSON mode, so it must not be re-created on every rerun).
# --------------------------------------------------------------------------
@st.cache_resource
def cached_settings():
    return get_settings()


@st.cache_resource
def cached_llm():
    return LLMClient(cached_settings())


@st.cache_resource
def cached_storage():
    return get_storage(cached_settings())


# --------------------------------------------------------------------------
# Shared widgets
# --------------------------------------------------------------------------
def render_sidebar(settings, storage) -> None:
    with st.sidebar:
        st.header("Services")
        for label, value in service_status(settings, storage):
            st.markdown(f"**{label}:** {value}")
        st.caption("API keys are never shown here. Set them in `.env` (see `.env.example`).")


def _set_state(key: str, value) -> None:
    st.session_state[key] = value


def jd_inputs(prefix: str) -> tuple[str, tuple[str, bytes] | None]:
    sample_jds = list_sample_jds()
    if sample_jds:
        cols = st.columns([1.4, *[1.5 for _ in sample_jds]])
        cols[0].caption("Load a sample JD:")
        for col, (label, text) in zip(cols[1:], sample_jds):
            col.button(
                label,
                key=f"{prefix}_sample_jd_{label}",
                on_click=_set_state,
                args=(f"{prefix}_jd_text", text),
                width="stretch",
            )
    pasted = st.text_area(
        "Job description",
        key=f"{prefix}_jd_text",
        height=220,
        placeholder="Paste the job description here, or click a sample JD button above...",
    )
    upload = st.file_uploader(
        "...or upload the JD file (.txt, .pdf, .docx)",
        type=["txt", "pdf", "docx"],
        key=f"{prefix}_jd_file",
    )
    return pasted, ((upload.name, upload.getvalue()) if upload is not None else None)


# --------------------------------------------------------------------------
# Feature 1: CV analysis
# --------------------------------------------------------------------------
def render_cv_analysis(settings, llm, storage) -> None:
    st.subheader("Upload CVs for analysis")
    jd_pasted, jd_upload = jd_inputs("cv")
    cv_files = st.file_uploader(
        "CVs (PDF or DOCX, several allowed)",
        type=["pdf", "docx"],
        accept_multiple_files=True,
        key="cv_files",
    )

    sample_paths = list_sample_cvs()
    sample_by_name = {p.name: p for p in sample_paths}
    selected_sample_names: list[str] = []
    if sample_paths:
        with st.expander(f"Or pick built-in sample CVs ({len(sample_paths)} available in data/sample_cvs/)"):
            b1, b2, b3, _ = st.columns([1.3, 1.1, 0.8, 2.0])
            b1.button(
                "Quick test (3 CVs)",
                key="sample_quick_3",
                on_click=_set_state,
                args=("selected_sample_cvs", [p.name for p in sample_paths[:3]]),
                width="stretch",
            )
            b2.button(
                f"Select all ({len(sample_paths)})",
                key="sample_all",
                on_click=_set_state,
                args=("selected_sample_cvs", [p.name for p in sample_paths]),
                width="stretch",
            )
            b3.button(
                "Clear",
                key="sample_clear",
                on_click=_set_state,
                args=("selected_sample_cvs", []),
                width="stretch",
            )
            selected_sample_names = st.multiselect(
                "Built-in sample CVs to include",
                options=[p.name for p in sample_paths],
                key="selected_sample_cvs",
            )

    uploaded_count = len(cv_files or [])
    sample_count = len(selected_sample_names)
    total_queued = uploaded_count + sample_count
    if total_queued:
        st.caption(
            f"Ready to analyse **{total_queued}** CV(s)"
            + (f" ({uploaded_count} uploaded, {sample_count} built-in sample)." if sample_count else ".")
        )

    verify_links = st.checkbox(
        "Verify links (GitHub API, live project URLs in headless browser, LinkedIn)",
        value=True,
        key="verify_links",
        help="Turn off only if you want a fast CV-scoring-only test run.",
    )

    if st.button("Analyse", type="primary", disabled=not llm_is_configured(llm), key="analyse_btn"):
        try:
            jd_text = resolve_jd_text(jd_pasted, jd_upload)
            files = [(f.name, f.getvalue()) for f in cv_files or []]
            files.extend(load_sample_cv_files([sample_by_name[n] for n in selected_sample_names if n in sample_by_name]))
            bar = st.progress(0.0, text="Starting...")

            def on_progress(done: int, total: int, file_name: str) -> None:
                bar.progress(done / max(total, 1), text=f"Analysed {done} of {total}: {file_name}")

            outcome = run_analysis(
                jd_text,
                files,
                llm,
                settings,
                storage,
                verify_links=verify_links,
                progress_cb=on_progress,
            )
            bar.empty()
            st.session_state["analysis"] = {
                "results": outcome.results,
                "jd": outcome.jd,
                "run_id": outcome.run_id,
            }
            st.session_state.pop("last_updated", None)
        except UserFacingError as exc:
            st.error(str(exc))

    analysis = st.session_state.get("analysis")
    if analysis:
        render_results(analysis, llm, storage)


def render_results(analysis: dict, llm, storage) -> None:
    results = analysis["results"]
    table = build_results_table(results)

    # --- MAIN OUTPUT: one simple table, score last --------------------
    df = pd.DataFrame(table, columns=RESULTS_COLUMNS)
    df["Graduation Year"] = pd.to_numeric(df["Graduation Year"], errors="coerce").astype("Int64")
    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        column_config={
            "Graduation Year": st.column_config.NumberColumn("Graduation Year", format="%d"),
            "Score /10": st.column_config.NumberColumn("Score /10", format="%.1f"),
        },
    )
    st.caption(ADVISORY_NOTE)
    st.download_button(
        "Download table as CSV",
        data=results_csv(table),
        file_name="candidates.csv",
        mime="text/csv",
        key="csv_download",
    )

    flash = st.session_state.pop("flash", None)
    if flash:
        st.success(flash)

    unscored = unreadable_results(results)
    if unscored:
        names = ", ".join(r.profile.source_file or r.profile.name or "unknown file" for r in unscored)
        st.warning(
            f"{len(unscored)} CV(s) could not be read or scored and have no score: {names}. "
            "See their details below and review them manually."
        )

    # --- SECONDARY: why each candidate got their score ----------------
    for idx, result in rank_results(results):
        details = get_result_details(result)
        expanded = st.session_state.get("last_updated") == idx
        with st.expander(f"Details & evidence: {details['name']}", expanded=expanded):
            render_details(idx, result, details, analysis, llm, storage)


def render_details(idx: int, result, details: dict, analysis: dict, llm, storage) -> None:
    if details["score"] is not None:
        st.markdown(f"**Score:** {details['score']:.1f} / 10 &nbsp; **Confidence:** {details['confidence']}")
    else:
        st.markdown("**Score:** none (see errors below)")
    if details["source_file"]:
        st.caption(f"File: {details['source_file']}")

    if details["reasons"]:
        st.markdown("**Why this score**")
        st.markdown("\n".join(f"- {r}" for r in details["reasons"]))
    if details["matched_skills"]:
        st.markdown("**Matched skills:** " + ", ".join(details["matched_skills"]))
    if details["missing_skills"]:
        st.markdown("**Missing skills:** " + ", ".join(details["missing_skills"]))
    if details["verification_notes"]:
        st.markdown("**Verification notes**")
        st.markdown("\n".join(f"- {n}" for n in details["verification_notes"]))

    if details["link_checks"]:
        st.markdown("**Link checks**")
        for check in details["link_checks"]:
            line = f"- `{check['kind']}` {check['url'] or ''} — **{check['status']}**: {check['summary']}"
            if check.get("error"):
                line += f" (error: {check['error']})"
            st.markdown(line)
            shot = check.get("screenshot_path")
            if shot and Path(shot).exists():
                st.image(shot, caption=f"Screenshot: {check['url'] or check['kind']}", width=480)

    li = result.verification.linkedin if result.verification else None
    if li is not None and (li.mismatches or li.missing_on_linkedin):
        st.markdown(f"**LinkedIn comparison** (source: {li.source or 'unknown'})")
        for m in li.mismatches:
            st.markdown(f"- Mismatch: {m}")
        for m in li.missing_on_linkedin:
            st.markdown(f"- On the CV but not on LinkedIn: {m}")

    if details["errors"]:
        st.markdown("**Errors**")
        for e in details["errors"]:
            st.error(e)

    failure = linkedin_failure_message(result)
    if failure:
        st.warning(failure)
    if needs_linkedin_fallback(result):
        render_linkedin_fallback(idx, result, analysis, llm, storage)


def render_linkedin_fallback(idx: int, result, analysis: dict, llm, storage) -> None:
    st.markdown("**Fallback: compare LinkedIn text with the CV**")
    st.caption(
        "Open the profile yourself, then paste its text below or upload the LinkedIn PDF export "
        "(Profile > More > Save to PDF). Nothing is guessed: only the text you provide is compared."
    )
    with st.form(key=f"li_form_{idx}"):
        pasted = st.text_area("LinkedIn profile text", key=f"li_text_{idx}", height=160)
        pdf = st.file_uploader("...or LinkedIn PDF export", type=["pdf"], key=f"li_pdf_{idx}")
        submitted = st.form_submit_button("Compare with CV")
    if not submitted:
        return
    try:
        if pasted and pasted.strip():
            new = apply_linkedin_fallback(result, pasted, "pasted_text", llm, storage, analysis["jd"])
        elif pdf is not None:
            new = apply_linkedin_fallback(
                result, None, "pdf_export", llm, storage, analysis["jd"], pdf_bytes=pdf.getvalue()
            )
        else:
            st.error("Paste the LinkedIn profile text or upload the LinkedIn PDF export first.")
            return
    except UserFacingError as exc:
        st.error(str(exc))
        return
    analysis["results"][idx] = new
    st.session_state["last_updated"] = idx
    st.session_state["flash"] = "LinkedIn comparison done; the score and table were refreshed."
    st.rerun()


# --------------------------------------------------------------------------
# Feature 2: job posting
# --------------------------------------------------------------------------
def render_job_posting(llm, storage) -> None:
    st.subheader("Create Job Posting")
    jd_pasted, jd_upload = jd_inputs("post")

    if st.button("Generate posting", type="primary", disabled=not llm_is_configured(llm), key="post_btn"):
        try:
            jd_text = resolve_jd_text(jd_pasted, jd_upload)
            with st.spinner("Writing the posting and researching the company..."):
                st.session_state["posting"] = make_posting(jd_text, llm, storage)
        except UserFacingError as exc:
            st.error(str(exc))

    outcome = st.session_state.get("posting")
    if not outcome:
        return
    posting, rec = outcome.posting, outcome.recommendation

    st.markdown("### Recommended platform")
    st.success(f"**{rec.platform}**: {rec.reason}")
    if rec.alternatives:
        st.caption("Alternatives: " + ", ".join(rec.alternatives))
    if outcome.company_note:
        st.info(outcome.company_note)

    st.markdown("### Job posting")
    st.markdown(posting.markdown)
    st.markdown("**Raw markdown (copy from the box)**")
    st.code(posting.markdown, language="markdown")
    st.download_button(
        "Download posting (.md)",
        data=posting.markdown.encode("utf-8"),
        file_name="job_posting.md",
        mime="text/markdown",
        key="post_download",
    )
    if outcome.posting_id:
        st.caption(f"Saved (id {outcome.posting_id}).")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="AI HR Recruiter Agent", layout="wide")
    st.title("AI HR Recruiter Agent")

    settings = cached_settings()
    llm = cached_llm()
    storage = cached_storage()
    render_sidebar(settings, storage)

    if not llm_is_configured(llm):
        st.error(MISSING_KEY_MESSAGE)

    choice = st.radio(
        "What would you like to do?",
        [CHOICE_CVS, CHOICE_POSTING],
        index=None,
        key="entry_choice",
    )
    if choice == CHOICE_CVS:
        render_cv_analysis(settings, llm, storage)
    elif choice == CHOICE_POSTING:
        render_job_posting(llm, storage)
    else:
        st.info("Choose an option above to begin.")


if __name__ == "__main__":
    main()
