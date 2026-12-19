"""Shared data models (pydantic v2)."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class CheckStatus(str, Enum):
    VERIFIED = "verified"
    FAILED = "failed"
    MISMATCH = "mismatch"
    NOT_PROVIDED = "not_provided"
    COULD_NOT_VERIFY = "could_not_verify"


class ExperienceEntry(BaseModel):
    title: str | None = None
    company: str | None = None
    start: str | None = None
    end: str | None = None
    description: str | None = None


class EducationEntry(BaseModel):
    qualification: str | None = None
    institution: str | None = None
    graduation_year: int | None = None


class CVProject(BaseModel):
    name: str
    description: str | None = None
    url: str | None = None
    technologies: list[str] = Field(default_factory=list)


class CandidateLinks(BaseModel):
    github: str | None = None
    linkedin: str | None = None
    project_urls: list[str] = Field(default_factory=list)


class CandidateProfile(BaseModel):
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    skills: list[str] = Field(default_factory=list)
    experience: list[ExperienceEntry] = Field(default_factory=list)
    total_experience_years: float | None = None
    education: list[EducationEntry] = Field(default_factory=list)
    projects: list[CVProject] = Field(default_factory=list)
    links: CandidateLinks = Field(default_factory=CandidateLinks)
    source_file: str | None = None
    raw_text: str = ""


class JobDescription(BaseModel):
    title: str | None = None
    company: str | None = None
    employment_type: str | None = None
    experience_required: str | None = None
    salary_range: str | None = None
    location: str | None = None
    required_skills: list[str] = Field(default_factory=list)
    nice_to_have_skills: list[str] = Field(default_factory=list)
    qualifications: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    other_details: list[str] = Field(default_factory=list)
    raw_text: str = ""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class LinkCheck(BaseModel):
    kind: Literal["github_profile", "github_repo", "project_url", "linkedin"]
    url: str | None = None
    status: CheckStatus
    summary: str
    evidence: dict[str, Any] = Field(default_factory=dict)
    screenshot_path: str | None = None
    error: str | None = None
    checked_at: datetime = Field(default_factory=_utcnow)


class ProjectRepoMatch(BaseModel):
    project_name: str
    matched: bool
    repo_name: str | None = None
    repo_url: str | None = None
    is_fork: bool | None = None
    note: str | None = None


class GitHubResult(BaseModel):
    profile_url: str | None = None
    username: str | None = None
    status: CheckStatus
    project_matches: list[ProjectRepoMatch] = Field(default_factory=list)
    repo_count: int | None = None
    checks: list[LinkCheck] = Field(default_factory=list)


class LinkedInResult(BaseModel):
    url: str | None = None
    status: CheckStatus
    # e.g. "login wall", "page blocked", "profile not found", "timed out"
    failure_reason: str | None = None
    # Only data actually read from the page/text; never invented.
    extracted: dict[str, Any] | None = None
    mismatches: list[str] = Field(default_factory=list)
    missing_on_linkedin: list[str] = Field(default_factory=list)
    source: Literal["browser", "pasted_text", "pdf_export"] | None = None
    checks: list[LinkCheck] = Field(default_factory=list)


class VerificationReport(BaseModel):
    github: GitHubResult | None = None
    project_urls: list[LinkCheck] = Field(default_factory=list)
    linkedin: LinkedInResult | None = None

    def all_checks(self) -> list[LinkCheck]:
        checks: list[LinkCheck] = []
        if self.github is not None:
            checks.extend(self.github.checks)
        checks.extend(self.project_urls)
        if self.linkedin is not None:
            checks.extend(self.linkedin.checks)
        return checks


class ScoreResult(BaseModel):
    score: float
    confidence: Literal["high", "medium", "low"]
    reasons: list[str] = Field(default_factory=list)
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    verification_notes: list[str] = Field(default_factory=list)

    @field_validator("score")
    @classmethod
    def _check_score(cls, v: float) -> float:
        if v != v or v < 0 or v > 10:  # NaN or out of range
            raise ValueError("score must be between 0 and 10")
        return round(float(v), 1)


class CandidateResult(BaseModel):
    profile: CandidateProfile
    verification: VerificationReport | None = None
    score: ScoreResult | None = None
    errors: list[str] = Field(default_factory=list)


RESULTS_COLUMNS: list[str] = [
    "Name",
    "Email",
    "LinkedIn",
    "GitHub",
    "Skills",
    "Qualification",
    "Graduation Year",
    "Experience",
    "Score /10",
]


class JobPosting(BaseModel):
    title: str | None = None
    company: str | None = None
    employment_type: str | None = None
    experience_required: str | None = None
    salary_range: str | None = None
    location: str | None = None
    about_company: str | None = None
    about_company_sources: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    required_skills: list[str] = Field(default_factory=list)
    qualification: list[str] = Field(default_factory=list)
    application_process: str | None = None
    other_details: list[str] = Field(default_factory=list)
    markdown: str = ""


class PlatformRecommendation(BaseModel):
    platform: str
    reason: str
    alternatives: list[str] = Field(default_factory=list)
