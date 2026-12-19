"""Shared fixtures for all workers."""
from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from utils.config import Settings
from utils.llm import LLMError
from utils.schemas import (
    CandidateLinks,
    CandidateProfile,
    CVProject,
    EducationEntry,
    ExperienceEntry,
    JobDescription,
)
from utils.storage import SQLiteStorage


class FakeLLM:
    """Same interface as LLMClient (configured, complete_json, complete_text).

    - .queue(model_instance | dict | Exception): next complete_json result. Dicts are validated
      into the requested schema; an invalid dict raises LLMError, like the real client does
      after exhausting retries. An Exception instance is raised as-is.
    - .queue_text(str): next complete_text result.
    - .calls: list of dicts (method, system, user, [schema]) for every call.
    """

    configured = True

    def __init__(self) -> None:
        self._queue: list[Any] = []
        self._text_queue: list[str] = []
        self.calls: list[dict[str, Any]] = []

    def queue(self, obj: BaseModel | dict | Exception) -> "FakeLLM":
        self._queue.append(obj)
        return self

    def queue_text(self, text: str) -> "FakeLLM":
        self._text_queue.append(text)
        return self

    def complete_json(self, system: str, user: str, schema: type, *, max_retries: int | None = None):
        self.calls.append({"method": "complete_json", "system": system, "user": user, "schema": schema})
        if not self._queue:
            raise LLMError("FakeLLM: no queued response")
        item = self._queue.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, schema):
            return item
        try:
            if isinstance(item, BaseModel):
                return schema.model_validate(item.model_dump())
            return schema.model_validate(item)
        except ValidationError as exc:
            raise LLMError(f"FakeLLM: queued response invalid for {schema.__name__}: {exc}") from exc

    def complete_text(self, system: str, user: str) -> str:
        self.calls.append({"method": "complete_text", "system": system, "user": user})
        if not self._text_queue:
            raise LLMError("FakeLLM: no queued text response")
        return self._text_queue.pop(0)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    """Keep the developer's real keys/.env out of every test."""
    for name in ("OPENROUTER_API_KEY", "GITHUB_TOKEN", "SUPABASE_URL", "SUPABASE_KEY", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HR_AGENT_SKIP_DOTENV", "1")


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        openrouter_api_key=None,
        llm_model="test-model",
        llm_base_url="https://openrouter.test/api/v1",
        llm_max_retries=3,
        llm_timeout_s=5.0,
        llm_temperature=0.0,
        github_token=None,
        supabase_url=None,
        supabase_key=None,
        sqlite_path=str(tmp_path / "app.db"),
        page_timeout_ms=5000,
        screenshot_dir=str(tmp_path / "evidence"),
        headless=True,
    )


@pytest.fixture
def storage(tmp_path) -> SQLiteStorage:
    return SQLiteStorage(tmp_path / "test.db")


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def sample_profile() -> CandidateProfile:
    return CandidateProfile(
        name="Asha Verma",
        email="asha.verma@example.com",
        phone="+91 98765 43210",
        skills=["Python", "FastAPI", "PostgreSQL", "Docker", "AWS"],
        experience=[
            ExperienceEntry(
                title="Backend Engineer",
                company="Acme Corp",
                start="2021-06",
                end="2024-08",
                description="Built REST APIs serving 2M requests/day.",
            ),
            ExperienceEntry(
                title="Junior Developer",
                company="Globex",
                start="2019-07",
                end="2021-05",
                description="Maintained internal tools in Python.",
            ),
        ],
        total_experience_years=5.0,
        education=[
            EducationEntry(
                qualification="B.Tech Computer Science",
                institution="NIT Trichy",
                graduation_year=2019,
            )
        ],
        projects=[
            CVProject(
                name="invoice-parser",
                description="OCR-based invoice extraction service.",
                url="https://invoice-parser.example.com",
                technologies=["Python", "FastAPI"],
            ),
            CVProject(name="task-tracker", description="Kanban app.", technologies=["React"]),
        ],
        links=CandidateLinks(
            github="https://github.com/ashaverma",
            linkedin="https://www.linkedin.com/in/ashaverma",
            project_urls=["https://invoice-parser.example.com"],
        ),
        source_file="asha_verma.pdf",
        raw_text="Asha Verma\nBackend Engineer\nPython FastAPI PostgreSQL Docker AWS",
    )


@pytest.fixture
def sample_jd() -> JobDescription:
    return JobDescription(
        title="Senior Backend Engineer",
        company="Initech",
        employment_type="Full-time",
        experience_required="4+ years",
        salary_range="INR 25-35 LPA",
        location="Bengaluru (hybrid)",
        required_skills=["Python", "FastAPI", "PostgreSQL", "Docker"],
        nice_to_have_skills=["Kubernetes", "AWS"],
        qualifications=["Bachelor's degree in Computer Science or related field"],
        responsibilities=["Design and build backend services", "Mentor junior engineers"],
        other_details=["Health insurance", "Remote Fridays"],
        raw_text="Senior Backend Engineer at Initech. 4+ years. Python, FastAPI, PostgreSQL, Docker.",
    )
