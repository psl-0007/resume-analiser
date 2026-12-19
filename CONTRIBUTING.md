# Contributing

Thanks for considering a contribution to Resume Analyser.

## Getting set up

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
cp .env.example .env   # fill in GROQ_API_KEY to run anything that calls the LLM
```

## Running tests

```bash
pytest
```

Most of the test suite does not need a real `GROQ_API_KEY` — LLM calls are mocked. Tests
that would otherwise read your real `.env` set `HR_AGENT_SKIP_DOTENV=1` (see
`utils/config.py`); keep that in mind if you add tests that touch `get_settings()`.

## Code layout

- `agents/` — one module per agent: `cv_analyzer.py` (parsing + scoring),
  `verifier*.py` (GitHub/safety/browser link checks), `job_poster.py` (posting +
  platform recommendation).
- `utils/` — shared building blocks: `llm.py` (Groq client), `config.py` (settings),
  `parser.py` (CV text/link extraction), `schemas.py` (pydantic models), `storage.py`,
  and `app_logic.py` (the browser-free glue that `app.py` and `scripts/cli.py` both
  call into — keep new app-level logic here, not inside `app.py`, so it stays testable
  and CLI/skill-usable).
- `scripts/cli.py` — headless CLI; also what the Claude skill shells out to.

## Guidelines

- Keep new scoring/verification logic advisory: it should produce reasons, notes and
  penalties, never a hard reject.
- Add or update tests under `tests/` for any behavior change — see existing tests for
  the mocking pattern (fake LLM responses, fixtures under `tests/fixtures`).
- If you add a new agent-level function that the UI or CLI should expose, wire it
  through `utils/app_logic.py` so both `app.py` and `scripts/cli.py` can use it.
- Keep secrets out of commits. `.env`, `data/app.db` and `data/evidence/` are
  gitignored — don't force-add them.
- Run `pytest` before opening a PR.

## Reporting issues

Open a GitHub issue with steps to reproduce. For scoring/verification quality issues,
include the JD and CV (redacted of real personal data if it's a real CV) and the
output you got.

## Pull requests

- Keep PRs focused on one change.
- Describe what changed and why, not just what.
- Link the issue it addresses, if any.
