"""Persistence: SQLite (default) and Supabase (when configured)."""
from __future__ import annotations

import logging
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from utils.config import Settings
from utils.schemas import (
    CandidateResult,
    JobPosting,
    LinkCheck,
    PlatformRecommendation,
)

logger = logging.getLogger(__name__)


def new_run_id() -> str:
    return uuid.uuid4().hex[:12]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Storage(Protocol):
    def save_candidate(self, run_id: str, result: CandidateResult) -> str: ...

    def log_link_check(self, candidate_id: str | None, check: LinkCheck) -> None: ...

    def list_link_checks(self, candidate_id: str | None = None) -> list[LinkCheck]: ...

    def save_job_posting(
        self, posting: JobPosting, recommendation: PlatformRecommendation | None
    ) -> str: ...

    def list_candidates(self, run_id: str | None = None) -> list[CandidateResult]: ...


_SQLITE_DDL = """
create table if not exists candidates (
    id text primary key,
    run_id text not null,
    name text,
    email text,
    score real,
    data text not null,
    created_at text not null
);
create index if not exists candidates_run_id_idx on candidates (run_id);
create table if not exists link_checks (
    id integer primary key autoincrement,
    candidate_id text,
    kind text not null,
    url text,
    status text not null,
    error text,
    data text not null,
    checked_at text not null
);
create index if not exists link_checks_candidate_idx on link_checks (candidate_id);
create table if not exists job_postings (
    id text primary key,
    title text,
    company text,
    data text not null,
    recommendation text,
    created_at text not null
);
"""


class SQLiteStorage(Storage):
    def __init__(self, path: str | Path = "data/app.db") -> None:
        path = str(path)
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.executescript(_SQLITE_DDL)
        self._conn.commit()

    def save_candidate(self, run_id: str, result: CandidateResult) -> str:
        cid = uuid.uuid4().hex
        with self._lock:
            self._conn.execute(
                "insert into candidates (id, run_id, name, email, score, data, created_at) "
                "values (?,?,?,?,?,?,?)",
                (
                    cid,
                    run_id,
                    result.profile.name,
                    result.profile.email,
                    result.score.score if result.score else None,
                    result.model_dump_json(),
                    _now(),
                ),
            )
            self._conn.commit()
        return cid

    def log_link_check(self, candidate_id: str | None, check: LinkCheck) -> None:
        with self._lock:
            self._conn.execute(
                "insert into link_checks (candidate_id, kind, url, status, error, data, checked_at) "
                "values (?,?,?,?,?,?,?)",
                (
                    candidate_id,
                    check.kind,
                    check.url,
                    check.status.value,
                    check.error,
                    check.model_dump_json(),
                    check.checked_at.isoformat(),
                ),
            )
            self._conn.commit()

    def list_link_checks(self, candidate_id: str | None = None) -> list[LinkCheck]:
        with self._lock:
            if candidate_id is None:
                rows = self._conn.execute("select data from link_checks order by id").fetchall()
            else:
                rows = self._conn.execute(
                    "select data from link_checks where candidate_id = ? order by id",
                    (candidate_id,),
                ).fetchall()
        return [LinkCheck.model_validate_json(r[0]) for r in rows]

    def save_job_posting(
        self, posting: JobPosting, recommendation: PlatformRecommendation | None
    ) -> str:
        pid = uuid.uuid4().hex
        with self._lock:
            self._conn.execute(
                "insert into job_postings (id, title, company, data, recommendation, created_at) "
                "values (?,?,?,?,?,?)",
                (
                    pid,
                    posting.title,
                    posting.company,
                    posting.model_dump_json(),
                    recommendation.model_dump_json() if recommendation else None,
                    _now(),
                ),
            )
            self._conn.commit()
        return pid

    def list_candidates(self, run_id: str | None = None) -> list[CandidateResult]:
        with self._lock:
            if run_id is None:
                rows = self._conn.execute(
                    "select data from candidates order by created_at, rowid"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "select data from candidates where run_id = ? order by created_at, rowid",
                    (run_id,),
                ).fetchall()
        return [CandidateResult.model_validate_json(r[0]) for r in rows]


def _strip_nul(value: Any) -> Any:
    """Recursively remove NUL characters (Postgres text/jsonb reject them)."""
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, dict):
        return {_strip_nul(k): _strip_nul(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_strip_nul(v) for v in value]
    return value


class SupabaseStorage(Storage):
    """Supabase-backed storage. Tables are created by running db/schema.sql.

    Use the service-role key (RLS is enabled with no anon policies). Storage must never
    crash the pipeline: if a Supabase call fails mid-run, a warning is logged and the
    operation is served by `fallback` (a SQLite store; in-memory if none is given).
    Reads merge Supabase rows with anything that had to be written to the fallback.
    """

    def __init__(self, url: str, key: str, client=None, fallback: Storage | None = None) -> None:
        if client is None:
            from supabase import create_client

            client = create_client(url, key)
        self._client = client
        self._fallback: Storage = fallback if fallback is not None else SQLiteStorage(":memory:")
        # Probe so a missing table / bad key fails here (and get_storage can fall back).
        self._client.table("candidates").select("id").limit(1).execute()

    def _insert(self, table: str, row: dict[str, Any]) -> None:
        self._client.table(table).insert(_strip_nul(row)).execute()

    def save_candidate(self, run_id: str, result: CandidateResult) -> str:
        cid = uuid.uuid4().hex
        try:
            self._insert(
                "candidates",
                {
                    "id": cid,
                    "run_id": run_id,
                    "name": result.profile.name,
                    "email": result.profile.email,
                    "score": result.score.score if result.score else None,
                    "data": result.model_dump(mode="json"),
                },
            )
            return cid
        except Exception as exc:  # noqa: BLE001
            logger.warning("Supabase save_candidate failed (%s); using SQLite fallback.", exc)
            return self._fallback.save_candidate(run_id, result)

    def log_link_check(self, candidate_id: str | None, check: LinkCheck) -> None:
        try:
            self._insert(
                "link_checks",
                {
                    "candidate_id": candidate_id,
                    "kind": check.kind,
                    "url": check.url,
                    "status": check.status.value,
                    "error": check.error,
                    "data": check.model_dump(mode="json"),
                    "checked_at": check.checked_at.isoformat(),
                },
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Supabase log_link_check failed (%s); using SQLite fallback.", exc)
            self._fallback.log_link_check(candidate_id, check)

    def list_link_checks(self, candidate_id: str | None = None) -> list[LinkCheck]:
        remote: list[LinkCheck] = []
        try:
            q = self._client.table("link_checks").select("data")
            if candidate_id is not None:
                q = q.eq("candidate_id", candidate_id)
            rows = q.order("id").execute().data or []
            remote = [LinkCheck.model_validate(r["data"]) for r in rows]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Supabase list_link_checks failed (%s); using SQLite fallback.", exc)
        return remote + self._fallback.list_link_checks(candidate_id)

    def save_job_posting(
        self, posting: JobPosting, recommendation: PlatformRecommendation | None
    ) -> str:
        pid = uuid.uuid4().hex
        try:
            self._insert(
                "job_postings",
                {
                    "id": pid,
                    "title": posting.title,
                    "company": posting.company,
                    "data": posting.model_dump(mode="json"),
                    "recommendation": recommendation.model_dump(mode="json") if recommendation else None,
                },
            )
            return pid
        except Exception as exc:  # noqa: BLE001
            logger.warning("Supabase save_job_posting failed (%s); using SQLite fallback.", exc)
            return self._fallback.save_job_posting(posting, recommendation)

    def list_candidates(self, run_id: str | None = None) -> list[CandidateResult]:
        remote: list[CandidateResult] = []
        try:
            q = self._client.table("candidates").select("data")
            if run_id is not None:
                q = q.eq("run_id", run_id)
            rows = q.order("created_at").execute().data or []
            remote = [CandidateResult.model_validate(r["data"]) for r in rows]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Supabase list_candidates failed (%s); using SQLite fallback.", exc)
        return remote + self._fallback.list_candidates(run_id)


def get_storage(settings: Settings) -> Storage:
    sqlite = SQLiteStorage(settings.sqlite_path)
    if settings.supabase_url and settings.supabase_key:
        try:
            return SupabaseStorage(
                settings.supabase_url, settings.supabase_key, fallback=sqlite
            )
        except Exception as exc:  # noqa: BLE001 - any init failure falls back
            logger.warning("Supabase unavailable (%s); falling back to SQLite.", exc)
    return sqlite
