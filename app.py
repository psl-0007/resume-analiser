"""AI Recruiter Agent: Streamlit entry point.

Run with:  .venv/bin/streamlit run app.py

All logic lives in utils/app_logic.py; this file only draws the screens.
"""
from __future__ import annotations

import re

import pandas as pd
import streamlit as st

from agents.cv_analyzer import build_results_table
from utils.app_logic import (
    ADVISORY_NOTE,
    MISSING_KEY_MESSAGE,
    UserFacingError,
    get_result_details,
    list_sample_cvs,
    list_sample_jds,
    llm_is_configured,
    load_sample_cv_files,
    make_posting,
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
# Look & feel: indigo/violet brand (#4F46E5 / #7C3AED) on a cool slate canvas,
# Sora (headings) + Inter (body). Palette and pairing verified via the
# ui-ux-pro-max design-system and color/typography searches for an accessible,
# modern "AI product" look. Pure CSS on Streamlit's own widgets — nothing here
# changes behaviour, and no emoji are used as functional icons (Streamlit's
# built-in Material Symbols via `icon=":material/..."` are used instead);
# focus rings and reduced-motion are preserved explicitly.
# --------------------------------------------------------------------------
_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@600;700;800&family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
h1, h2, h3, .hero h1, .choice-card h3 { font-family: 'Sora', sans-serif; }

.block-container { padding-top: 1.5rem; max-width: 1120px; }

#MainMenu, footer[class*="viewerBadge"] { visibility: hidden; }

/* Keep a visible focus ring on every interactive element — custom styling
   below must never remove it. */
:focus-visible {
    outline: 3px solid #818CF8 !important;
    outline-offset: 2px !important;
}

/* ---- Hero ------------------------------------------------------------ */
.hero {
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(1.5px 1.5px at 8% 22%, rgba(255,255,255,.9), transparent 60%),
        radial-gradient(1px 1px at 22% 68%, rgba(255,255,255,.7), transparent 60%),
        radial-gradient(1.5px 1.5px at 38% 14%, rgba(255,255,255,.8), transparent 60%),
        radial-gradient(1px 1px at 54% 48%, rgba(255,255,255,.55), transparent 60%),
        radial-gradient(1.5px 1.5px at 68% 28%, rgba(255,255,255,.8), transparent 60%),
        radial-gradient(1px 1px at 80% 72%, rgba(255,255,255,.6), transparent 60%),
        radial-gradient(1.5px 1.5px at 92% 18%, rgba(255,255,255,.75), transparent 60%),
        radial-gradient(1px 1px at 12% 85%, rgba(255,255,255,.5), transparent 60%),
        radial-gradient(60% 85% at 12% 125%, rgba(255,150,60,.45) 0%, transparent 65%),
        radial-gradient(60% 85% at 88% 125%, rgba(70,130,255,.4) 0%, transparent 65%),
        linear-gradient(180deg, #05060c 0%, #090a14 60%, #0c0e1a 100%);
    border-radius: 22px;
    padding: 2.6rem 2.8rem;
    color: #EEF2FF;
    margin-bottom: 1.8rem;
    box-shadow: 0 20px 40px -20px rgba(0,0,0,0.65);
}
.hero::after {
    content: "";
    position: absolute;
    left: 50%;
    bottom: -72%;
    transform: translateX(-50%);
    width: 150%;
    padding-top: 150%;
    border-radius: 50%;
    background: radial-gradient(circle at 50% 0%, rgba(255,255,255,.55) 0%, rgba(255,170,90,.28) 3%, rgba(90,140,255,.2) 8%, transparent 20%);
    pointer-events: none;
}
.hero .eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(255,255,255,0.14);
    border: 1px solid rgba(255,255,255,0.28);
    color: #E0E7FF;
    font-family: 'Inter', sans-serif;
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 0.32rem 0.85rem;
    border-radius: 999px;
    margin-bottom: 1rem;
}
.hero h1 {
    color: #FFFFFF;
    font-size: 2.25rem;
    font-weight: 800;
    margin: 0 0 0.6rem 0;
    line-height: 1.18;
    position: relative;
}
.hero p {
    color: #DDD6FE;
    font-size: 1.04rem;
    max-width: 640px;
    margin: 0;
    position: relative;
    line-height: 1.55;
}

/* ---- Choice cards ------------------------------------------------------ */
div[data-testid="stVerticalBlockBorderWrapper"]:has(.choice-card) {
    border-radius: 18px !important;
    border-color: #E2E8F0 !important;
    transition: border-color 150ms ease, box-shadow 150ms ease, transform 150ms ease;
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.choice-card):hover {
    border-color: #A5B4FC !important;
    box-shadow: 0 10px 24px -16px rgba(79,70,229,0.35);
    transform: translateY(-2px);
}
.choice-card {
    padding: 0.2rem 0.1rem 0.4rem 0.1rem;
}
.choice-card .choice-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 44px;
    height: 44px;
    border-radius: 12px;
    background: linear-gradient(135deg, #EEF2FF, #EDE9FE);
    color: #4F46E5;
    font-size: 1.3rem;
    margin-bottom: 0.7rem;
}
.choice-card h3 { margin: 0 0 0.3rem 0; font-size: 1.1rem; color: #1E1B4B; }
.choice-card p { color: #64748B; font-size: 0.89rem; margin: 0 0 0.8rem 0; min-height: 2.6em; line-height: 1.5; }

/* ---- Stat tiles / metrics ---------------------------------------------- */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 0.9rem 1rem;
}
div[data-testid="stMetric"] label { color: #64748B; }

/* ---- Fit-tier pills: color is always paired with a text label --------- */
.fit-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    border: 1px solid transparent;
}
.fit-strong { background: #ECFDF5; color: #047857; border-color: #A7F3D0; }
.fit-review { background: #FFF7ED; color: #C2410C; border-color: #FED7AA; }
.fit-weak   { background: #FEF2F2; color: #B91C1C; border-color: #FECACA; }
.fit-none   { background: #F1F5F9; color: #475569; border-color: #E2E8F0; }

/* ---- Buttons ------------------------------------------------------------ */
div.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    transition: background-color 150ms ease, border-color 150ms ease, box-shadow 150ms ease;
}
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #4F46E5, #7C3AED);
    border-color: #4F46E5;
    box-shadow: 0 6px 16px -8px rgba(79,70,229,0.6);
}
div.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #4338CA, #6D28D9);
    border-color: #4338CA;
}
@media (prefers-reduced-motion: reduce) {
    div.stButton > button,
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.choice-card) { transition: none; }
}

/* ---- Sidebar -------------------------------------------------------------*/
section[data-testid="stSidebar"] { background: #F8FAFC; }
section[data-testid="stSidebar"] h2 { font-size: 1rem; color: #1E1B4B; }

/* ---- Footer ---------------------------------------------------------- */
.brand-footer {
    text-align: center;
    color: #94A3B8;
    font-size: 0.82rem;
    margin-top: 2.4rem;
    padding-top: 1.1rem;
    border-top: 1px solid #E2E8F0;
}
</style>
"""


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


def fit_tier(score: float | None) -> tuple[str, str]:
    """(css class, label) for a score — color is always paired with a text label."""
    if score is None:
        return "fit-none", "Not scored"
    if score >= 7.5:
        return "fit-strong", "Strong fit"
    if score >= 5:
        return "fit-review", "Needs review"
    return "fit-weak", "Weak fit"


def fit_pill_html(score: float | None) -> str:
    css_class, label = fit_tier(score)
    return f'<span class="fit-pill {css_class}">{label}</span>'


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
        "Verify links (GitHub API, live project URLs in headless browser)",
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
        render_results(analysis)


_LINK_ANNOTATION_RE = re.compile(r"\s*\((?:not found|not verified)\)$")


def _clickable_url(cell: str | None) -> str | None:
    """Strip the cv_analyzer "(not found)"/"(not verified)" annotation so the dataframe's
    LinkColumn gets a bare URL it can actually link to; the full annotated text still goes
    out in the CSV download and the per-candidate verification notes below the table."""
    if not cell or cell == "Not provided":
        return None
    return _LINK_ANNOTATION_RE.sub("", cell)


def render_results(analysis: dict) -> None:
    results = analysis["results"]
    table = build_results_table(results)

    # --- At-a-glance stat tiles ----------------------------------------
    scores = [row["Score /10"] for row in table if row["Score /10"] is not None]
    strong_count = sum(1 for s in scores if fit_tier(s)[1] == "Strong fit")
    tiles = st.columns(3)
    tiles[0].metric("Candidates analysed", len(table))
    tiles[1].metric("Average score", f"{sum(scores) / len(scores):.1f} / 10" if scores else "—")
    tiles[2].metric("Strong fits", strong_count)

    # --- MAIN OUTPUT: one simple table, fit label + score last --------
    df = pd.DataFrame(table, columns=RESULTS_COLUMNS)
    df["Graduation Year"] = pd.to_numeric(df["Graduation Year"], errors="coerce").astype("Int64")
    df.insert(len(df.columns) - 1, "Fit", [fit_tier(s)[1] for s in df["Score /10"]])
    df["LinkedIn"] = [_clickable_url(v) for v in df["LinkedIn"]]
    df["GitHub"] = [_clickable_url(v) for v in df["GitHub"]]
    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        column_config={
            "LinkedIn": st.column_config.LinkColumn("LinkedIn", display_text="https?://(?:www\\.)?(.*)"),
            "GitHub": st.column_config.LinkColumn("GitHub", display_text="https?://(?:www\\.)?(.*)"),
            "Graduation Year": st.column_config.NumberColumn("Graduation Year", format="%d"),
            "Fit": st.column_config.TextColumn("Fit"),
            "Score /10": st.column_config.ProgressColumn("Score /10", format="%.1f", min_value=0, max_value=10),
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
    _TIER_ICON = {
        "fit-strong": ":material/check_circle:",
        "fit-review": ":material/error:",
        "fit-weak": ":material/cancel:",
        "fit-none": ":material/help:",
    }
    for idx, result in rank_results(results):
        details = get_result_details(result)
        expanded = st.session_state.get("last_updated") == idx
        css_class, label = fit_tier(details["score"])
        score_text = f"{details['score']:.1f}/10 — " if details["score"] is not None else ""
        title = f"{score_text}{label} — {details['name']}"
        with st.expander(title, expanded=expanded, icon=_TIER_ICON[css_class]):
            render_details(details)


def render_details(details: dict) -> None:
    st.markdown(fit_pill_html(details["score"]), unsafe_allow_html=True)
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

    if details["errors"]:
        st.markdown("**Errors**")
        for e in details["errors"]:
            st.error(e)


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
def render_hero() -> None:
    st.markdown(
        """
        <div class="hero">
            <span class="eyebrow">✦ AI-powered hiring</span>
            <h1>AI Recruiter Agent</h1>
            <p>Score candidates against a job description, verify their claims against
            GitHub and LinkedIn, and generate ready-to-post job listings — in minutes,
            not days. Every result is advisory: a human always makes the final call.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_entry_chooser() -> str | None:
    choice = st.session_state.get("entry_choice")
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.markdown(
                '<div class="choice-card"><span class="choice-icon">📄</span>'
                "<h3>Upload CVs for analysis</h3>"
                "<p>Score and rank candidates against a job description, with "
                "verified GitHub/LinkedIn evidence.</p></div>",
                unsafe_allow_html=True,
            )
            if st.button(
                "Start analysis",
                key="choose_cv",
                type="primary" if choice != CHOICE_CVS else "secondary",
                icon=":material/upload_file:",
                width="stretch",
            ):
                st.session_state["entry_choice"] = CHOICE_CVS
                st.rerun()
    with col2:
        with st.container(border=True):
            st.markdown(
                '<div class="choice-card"><span class="choice-icon">📝</span>'
                "<h3>Create job posting</h3>"
                "<p>Turn a job description into a polished, platform-recommended "
                "posting you can publish right away.</p></div>",
                unsafe_allow_html=True,
            )
            if st.button(
                "Create posting",
                key="choose_posting",
                type="primary" if choice != CHOICE_POSTING else "secondary",
                icon=":material/post_add:",
                width="stretch",
            ):
                st.session_state["entry_choice"] = CHOICE_POSTING
                st.rerun()
    return choice


def render_footer() -> None:
    st.markdown(
        '<div class="brand-footer">AI Recruiter Agent · '
        "Advisory tool only — a human always makes the final hiring decision.</div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="AI Recruiter Agent", layout="wide", page_icon="✦")
    st.markdown(_CSS, unsafe_allow_html=True)
    render_hero()

    settings = cached_settings()
    llm = cached_llm()
    storage = cached_storage()
    render_sidebar(settings, storage)

    if not llm_is_configured(llm):
        st.error(MISSING_KEY_MESSAGE)

    choice = render_entry_chooser()
    st.divider()
    if choice == CHOICE_CVS:
        render_cv_analysis(settings, llm, storage)
    elif choice == CHOICE_POSTING:
        render_job_posting(llm, storage)
    else:
        st.info("Choose an option above to begin.")

    render_footer()


if __name__ == "__main__":
    main()
