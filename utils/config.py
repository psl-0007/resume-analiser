"""Settings loader: config.toml + .env + environment variables."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.toml"


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str | None
    llm_model: str
    llm_base_url: str
    llm_max_retries: int
    llm_timeout_s: float
    llm_temperature: float
    github_token: str | None
    supabase_url: str | None
    supabase_key: str | None
    sqlite_path: str
    page_timeout_ms: int
    screenshot_dir: str
    headless: bool
    json_mode: bool = True


def _env(env: dict[str, str | None], name: str) -> str | None:
    value = env.get(name)
    if value is None:
        return None
    value = value.strip()
    return value or None


def _resolve(path: str) -> str:
    """Resolve a path relative to the project root (":memory:" is left alone)."""
    if path == ":memory:":
        return path
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return str(p)


def get_settings(
    config_path: str | Path | None = None, *, env_file: str | Path | None = None
) -> Settings:
    """Load settings from config.toml, an optional .env file and os.environ.

    The .env file is read into a local dict and merged *under* os.environ (real
    environment wins); os.environ is never modified. `env_file` overrides the
    default `<project root>/.env`. The default project .env is skipped when the
    environment variable HR_AGENT_SKIP_DOTENV=1 (set by the test suite).
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "rb") as f:
        cfg = tomllib.load(f)

    file_values: dict[str, str | None] = {}
    if env_file is not None:
        file_values = dict(dotenv_values(env_file))
    elif os.environ.get("HR_AGENT_SKIP_DOTENV") != "1":
        file_values = dict(dotenv_values(PROJECT_ROOT / ".env"))
    env: dict[str, str | None] = {**file_values, **os.environ}

    llm = cfg.get("llm", {})
    browser = cfg.get("browser", {})
    storage = cfg.get("storage", {})

    return Settings(
        openrouter_api_key=_env(env, "OPENROUTER_API_KEY"),
        llm_model=_env(env, "LLM_MODEL") or llm.get("model", "meta-llama/llama-3.3-70b-instruct:free"),
        llm_base_url=llm.get("base_url", "https://openrouter.ai/api/v1"),
        llm_max_retries=int(llm.get("max_retries", 3)),
        llm_timeout_s=float(llm.get("timeout_s", 60)),
        llm_temperature=float(llm.get("temperature", 0)),
        github_token=_env(env, "GITHUB_TOKEN"),
        supabase_url=_env(env, "SUPABASE_URL"),
        supabase_key=_env(env, "SUPABASE_KEY"),
        sqlite_path=_resolve(storage.get("sqlite_path", "data/app.db")),
        page_timeout_ms=int(browser.get("page_timeout_ms", 15000)),
        screenshot_dir=_resolve(browser.get("screenshot_dir", "data/evidence")),
        headless=bool(browser.get("headless", True)),
        json_mode=bool(llm.get("json_mode", True)),
    )
