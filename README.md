# Resume Analyser

An AI recruiting assistant that scores CVs against a job description, verifies a
candidate's claimed GitHub projects and links, and can draft a job posting plus a
platform recommendation from a JD.

**Everything here is advisory.** Nothing in this project rejects a candidate — scores,
flags and verification notes are inputs for a human to weigh, never a decision.

## Features

- **CV scoring** — parses a job description and one or more CVs (PDF/DOCX), extracts a
  structured candidate profile, and scores fit on a 0–10 scale with reasons, matched
  skills and missing skills.
- **Link verification** — checks GitHub profiles/projects (own work vs. forks, dead
  links) and other project URLs a candidate lists, applying small penalties for
  unverifiable or dead links.
- **Job posting generator** — turns a JD into a polished posting with light company
  research, and recommends which platform to post it on.
- **Streamlit UI** (`app.py`) for interactive use, plus a **CLI** (`scripts/cli.py`) for
  scripting and automation.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium   # needed for link verification

cp .env.example .env
# then fill in GROQ_API_KEY (required) and optionally GITHUB_TOKEN, SUPABASE_URL/KEY
```

The LLM provider is [Groq](https://console.groq.com/) (OpenAI-compatible API). Model
and other defaults live in `config.toml`; secrets live in `.env` (never commit this
file — it's gitignored).

## Running the app

```bash
streamlit run app.py
```

## Running the CLI

```bash
# Score CVs against a job description
python scripts/cli.py analyze --jd-file data/sample_jds/backend_python_engineer.txt \
  --cv data/sample_cvs/cv01_priya_sharma.pdf --no-verify

# Draft a job posting from a JD
python scripts/cli.py post --jd-file data/sample_jds/backend_python_engineer.txt
```

Drop `--no-verify` to run GitHub/link verification too (slower, needs network access
and a headless browser via Playwright). Output is JSON on stdout.

## Using it as a Claude Code skill / plugin

This repo ships a Claude Code plugin ([`.claude-plugin/plugin.json`](.claude-plugin/plugin.json))
with a skill at [`skills/resume-analyzer/`](skills/resume-analyzer/SKILL.md) that
wraps the same CLI, so Claude can score CVs or draft postings for you directly in a
session.

- From a local clone: `claude --plugin-dir .` (or install at user scope with
  `/plugin install psl-0007/resume-analiser` once published).
- The `SKILL.md` itself follows the open [agentskills.io](https://agentskills.io)
  format, so other tools that support that standard may be able to read it too — only
  the `/plugin` install flow and `.claude-plugin/plugin.json` manifest are Claude
  Code–specific.

## Tests

```bash
pytest
```

## Project layout

- `agents/` — the analysis/scoring, GitHub/link verification, and job-posting agents.
- `utils/` — LLM client, settings, CV/link parsing, schemas, storage, and the
  browser-free `app_logic.py` that both `app.py` and `scripts/cli.py` call into.
- `scripts/cli.py` — headless entrypoint used by scripting and by the Claude skill.
- `data/sample_cvs/`, `data/sample_jds/` — synthetic sample data for trying things out.
- `tests/` — pytest suite.

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
