from __future__ import annotations

import json
from dataclasses import replace

import httpx
import pytest
import respx
from pydantic import BaseModel, ValidationError

from utils.config import Settings, get_settings
from utils.llm import LLMClient, LLMError, LLMNotConfiguredError
from utils.schemas import (
    RESULTS_COLUMNS,
    CandidateResult,
    CheckStatus,
    GitHubResult,
    JobPosting,
    LinkCheck,
    LinkedInResult,
    PlatformRecommendation,
    ScoreResult,
    VerificationReport,
)
from utils.storage import SQLiteStorage, get_storage, new_run_id

URL = "https://openrouter.test/api/v1/chat/completions"


class Out(BaseModel):
    answer: str
    n: int = 0


def chat(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def make_client(settings: Settings, key: str | None = "sk-test") -> LLMClient:
    return LLMClient(replace(settings, openrouter_api_key=key), backoff_base_s=0, sleep=lambda s: None)


# ---- config ---------------------------------------------------------------
def test_config_loads_with_no_keys(monkeypatch):
    for k in ("OPENROUTER_API_KEY", "GITHUB_TOKEN", "SUPABASE_URL", "SUPABASE_KEY", "LLM_MODEL"):
        monkeypatch.setenv(k, "")
    s = get_settings()
    assert s.openrouter_api_key is None and s.github_token is None
    assert s.supabase_url is None and s.supabase_key is None
    assert s.llm_model == "meta-llama/llama-3.3-70b-instruct:free"
    assert s.llm_base_url == "https://openrouter.ai/api/v1"
    assert s.llm_max_retries == 3 and s.llm_timeout_s == 60 and s.llm_temperature == 0
    assert s.page_timeout_ms == 15000 and s.headless is True
    assert s.sqlite_path.endswith("data/app.db") and s.sqlite_path.startswith("/")
    assert s.screenshot_dir.endswith("data/evidence")


def test_config_env_overrides(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "some/model")
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    s = get_settings()
    assert s.llm_model == "some/model" and s.openrouter_api_key == "k"


# ---- schemas --------------------------------------------------------------
def test_results_columns_exact():
    assert RESULTS_COLUMNS == [
        "Name", "Email", "LinkedIn", "GitHub", "Skills",
        "Qualification", "Graduation Year", "Experience", "Score /10",
    ]


def test_candidate_round_trip(sample_profile):
    check = LinkCheck(kind="github_profile", url="https://github.com/x", status=CheckStatus.VERIFIED, summary="ok")
    result = CandidateResult(
        profile=sample_profile,
        verification=VerificationReport(
            github=GitHubResult(status=CheckStatus.VERIFIED, checks=[check]),
            linkedin=LinkedInResult(status=CheckStatus.COULD_NOT_VERIFY, failure_reason="login wall"),
        ),
        score=ScoreResult(score=7.46, confidence="medium"),
    )
    again = CandidateResult.model_validate_json(result.model_dump_json())
    assert again == result
    assert again.score.score == 7.5
    assert len(again.verification.all_checks()) == 1


def test_defaults_are_independent():
    a, b = VerificationReport(), VerificationReport()
    a.project_urls.append(LinkCheck(kind="project_url", status=CheckStatus.FAILED, summary="x"))
    assert b.project_urls == [] and b.all_checks() == []


def test_all_checks_collects_everything():
    mk = lambda k: LinkCheck(kind=k, status=CheckStatus.VERIFIED, summary="s")
    r = VerificationReport(
        github=GitHubResult(status=CheckStatus.VERIFIED, checks=[mk("github_profile"), mk("github_repo")]),
        project_urls=[mk("project_url")],
        linkedin=LinkedInResult(status=CheckStatus.VERIFIED, checks=[mk("linkedin")]),
    )
    assert [c.kind for c in r.all_checks()] == ["github_profile", "github_repo", "project_url", "linkedin"]


def test_score_validated_and_rounded():
    assert ScoreResult(score=0, confidence="low").score == 0
    assert ScoreResult(score=10, confidence="high").score == 10
    assert ScoreResult(score=6.349, confidence="high").score == 6.3
    for bad in (-0.1, 10.1, 42):
        with pytest.raises(ValidationError):
            ScoreResult(score=bad, confidence="high")
    with pytest.raises(ValidationError):
        ScoreResult(score=5, confidence="certain")


def test_link_check_defaults():
    c = LinkCheck(kind="linkedin", status=CheckStatus.NOT_PROVIDED, summary="none")
    assert c.checked_at.tzinfo is not None and c.evidence == {}


# ---- LLM ------------------------------------------------------------------
def test_llm_not_configured(settings):
    client = LLMClient(settings)
    assert client.configured is False
    with pytest.raises(LLMNotConfiguredError, match="OPENROUTER_API_KEY"):
        client.complete_json("s", "u", Out)
    with pytest.raises(LLMNotConfiguredError):
        client.complete_text("s", "u")


@respx.mock
def test_llm_fenced_json(settings):
    route = respx.post(URL).mock(return_value=chat('Sure!\n```json\n{"answer": "hi", "n": 2}\n```'))
    out = make_client(settings).complete_json("sys", "usr", Out)
    assert out == Out(answer="hi", n=2)
    body = json.loads(route.calls[0].request.content)
    assert body["model"] == "test-model"
    assert body["response_format"] == {"type": "json_object"}
    assert "answer" in body["messages"][0]["content"]  # schema embedded
    assert route.calls[0].request.headers["authorization"] == "Bearer sk-test"


@respx.mock
def test_llm_malformed_then_valid(settings):
    route = respx.post(URL).mock(
        side_effect=[chat("not json at all"), chat('{"answer": 5}'), chat('{"answer": "ok"}')]
    )
    out = make_client(settings).complete_json("sys", "usr", Out)
    assert out.answer == "ok"
    assert route.call_count == 3
    # validation error was fed back to the model
    last_body = json.loads(route.calls[2].request.content)
    assert "invalid" in last_body["messages"][-1]["content"]


@respx.mock
def test_llm_429_retry(settings):
    route = respx.post(URL).mock(
        side_effect=[httpx.Response(429, text="slow down"), httpx.Response(503), chat('{"answer": "ok"}')]
    )
    assert make_client(settings).complete_json("s", "u", Out).answer == "ok"
    assert route.call_count == 3


@respx.mock
def test_llm_gives_up(settings):
    route = respx.post(URL).mock(return_value=httpx.Response(429, text="nope"))
    with pytest.raises(LLMError, match="429"):
        make_client(settings).complete_json("s", "u", Out, max_retries=2)
    assert route.call_count == 3


@respx.mock
def test_llm_gives_up_on_bad_json(settings):
    respx.post(URL).mock(return_value=chat("garbage"))
    with pytest.raises(LLMError):
        make_client(settings).complete_json("s", "u", Out, max_retries=1)


@respx.mock
def test_llm_auth_error_not_retried(settings):
    route = respx.post(URL).mock(return_value=httpx.Response(401, text="bad key"))
    with pytest.raises(LLMError, match="401"):
        make_client(settings).complete_json("s", "u", Out)
    assert route.call_count == 1


@respx.mock
def test_llm_complete_text(settings):
    respx.post(URL).mock(return_value=chat("hello"))
    assert make_client(settings).complete_text("s", "u") == "hello"


def test_fake_llm(fake_llm):
    fake_llm.queue({"answer": "a"}).queue(Out(answer="b"))
    assert fake_llm.configured
    assert fake_llm.complete_json("s", "u", Out).answer == "a"
    assert fake_llm.complete_json("s", "u", Out).answer == "b"
    assert len(fake_llm.calls) == 2 and fake_llm.calls[0]["user"] == "u"


# ---- storage --------------------------------------------------------------
def test_sqlite_candidate_round_trip(storage, sample_profile):
    run = new_run_id()
    res = CandidateResult(profile=sample_profile, score=ScoreResult(score=8, confidence="high"))
    cid = storage.save_candidate(run, res)
    assert isinstance(cid, str) and cid
    storage.save_candidate(new_run_id(), CandidateResult(profile=sample_profile))
    assert storage.list_candidates(run) == [res]
    assert len(storage.list_candidates()) == 2


def test_sqlite_link_checks(storage):
    a = LinkCheck(kind="project_url", url="https://a.test", status=CheckStatus.FAILED, summary="404", error="404")
    b = LinkCheck(kind="linkedin", url="https://l.test", status=CheckStatus.COULD_NOT_VERIFY, summary="login wall")
    storage.log_link_check("c1", a)
    storage.log_link_check(None, b)
    assert storage.list_link_checks("c1") == [a]
    assert storage.list_link_checks() == [a, b]


def test_sqlite_job_posting(storage):
    p = JobPosting(title="Dev", company="Initech", required_skills=["Python"], markdown="# Dev")
    rec = PlatformRecommendation(platform="LinkedIn", reason="Best reach", alternatives=["Indeed"])
    assert storage.save_job_posting(p, rec)
    assert storage.save_job_posting(p, None)


def test_sqlite_memory():
    s = SQLiteStorage(":memory:")
    assert s.list_candidates() == []


def test_get_storage_defaults_to_sqlite(settings):
    s = get_storage(settings)
    assert isinstance(s, SQLiteStorage)


def test_get_storage_falls_back_on_supabase_failure(settings):
    bad = replace(settings, supabase_url="http://127.0.0.1:9", supabase_key="x")
    assert isinstance(get_storage(bad), SQLiteStorage)


# ---- review round 1 additions ----------------------------------------------
import os
import re
from pathlib import Path

from tests.conftest import FakeLLM
from utils import config as config_mod
from utils.llm import extract_json_text
from utils.storage import SupabaseStorage


def test_dotenv_never_mutates_os_environ(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("OPENROUTER_API_KEY=from-dotenv\nGITHUB_TOKEN=gh\nSUPABASE_URL=u\nSUPABASE_KEY=k\n")
    s = get_settings(env_file=env_file)
    assert s.openrouter_api_key == "from-dotenv" and s.github_token == "gh"
    for name in ("OPENROUTER_API_KEY", "GITHUB_TOKEN", "SUPABASE_URL", "SUPABASE_KEY"):
        assert name not in os.environ
    # real environment wins over the file
    monkeypatch.setenv("OPENROUTER_API_KEY", "from-env")
    assert get_settings(env_file=env_file).openrouter_api_key == "from-env"


def test_project_dotenv_skipped_in_tests(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=leak\n")
    monkeypatch.setattr(config_mod, "PROJECT_ROOT", tmp_path)
    assert os.environ["HR_AGENT_SKIP_DOTENV"] == "1"
    assert get_settings().openrouter_api_key is None
    monkeypatch.delenv("HR_AGENT_SKIP_DOTENV")
    assert get_settings().openrouter_api_key == "leak"
    assert "OPENROUTER_API_KEY" not in os.environ


@respx.mock
def test_llm_json_mode_rejected_retries_without_response_format(settings):
    route = respx.post(URL).mock(
        side_effect=[httpx.Response(400, text="response_format not supported"), chat('{"answer": "ok"}'), chat('{"answer": "two"}')]
    )
    client = make_client(settings)
    assert client.complete_json("s", "u", Out).answer == "ok"
    assert "response_format" in json.loads(route.calls[0].request.content)
    assert "response_format" not in json.loads(route.calls[1].request.content)
    # remembered: next call does not send it again
    assert client.complete_json("s", "u", Out).answer == "two"
    assert "response_format" not in json.loads(route.calls[2].request.content)
    assert route.call_count == 3


@respx.mock
def test_llm_json_mode_toggle_off(settings):
    route = respx.post(URL).mock(return_value=chat('{"answer": "ok"}'))
    client = make_client(replace(settings, json_mode=False))
    client.complete_json("s", "u", Out)
    assert "response_format" not in json.loads(route.calls[0].request.content)


@respx.mock
def test_llm_plain_400_still_fails(settings):
    route = respx.post(URL).mock(return_value=httpx.Response(400, text="bad model"))
    with pytest.raises(LLMError, match="400"):
        make_client(settings).complete_json("s", "u", Out)
    assert route.call_count == 2  # original + one retry without response_format
    assert json.loads(route.calls[1].request.content).get("response_format") is None


@respx.mock
def test_llm_retry_after_honoured_and_capped(settings):
    sleeps: list[float] = []
    respx.post(URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(429, headers={"Retry-After": "999"}),
            chat('{"answer": "ok"}'),
        ]
    )
    client = LLMClient(replace(settings, openrouter_api_key="k"), backoff_base_s=0, sleep=sleeps.append)
    assert client.complete_json("s", "u", Out).answer == "ok"
    assert sleeps == [7.0, 30.0]


def test_llm_invalid_url_wrapped(settings):
    client = LLMClient(replace(settings, openrouter_api_key="k", llm_base_url="http://[bad"), backoff_base_s=0, sleep=lambda s: None)
    with pytest.raises(LLMError):
        client.complete_text("s", "u")


def test_extract_json_prose_braces():
    assert json.loads(extract_json_text('Use {answer} like: {"answer":"z"}')) == {"answer": "z"}


def test_extract_json_backticks_inside_string():
    text = '```json\n{"answer": "has ``` inside", "n": 1}\n```'
    assert json.loads(extract_json_text(text)) == {"answer": "has ``` inside", "n": 1}
    unfenced = 'Here: {"answer": "a ``` b"}'
    assert json.loads(extract_json_text(unfenced))["answer"] == "a ``` b"


def test_extract_json_fenced_preferred_over_prose_object():
    text = 'Example {"answer": "no"}\n```json\n{"answer": "yes"}\n```'
    assert json.loads(extract_json_text(text))["answer"] == "yes"


def test_extract_json_rejects_top_level_array():
    for text in ('[{"answer": "x"}]', 'Result:\n```json\n[{"answer": "x"}]\n```'):
        with pytest.raises(ValueError):
            extract_json_text(text)


@respx.mock
def test_llm_array_triggers_retry(settings):
    route = respx.post(URL).mock(side_effect=[chat('[{"answer": "x"}]'), chat('{"answer": "ok"}')])
    assert make_client(settings).complete_json("s", "u", Out).answer == "ok"
    assert route.call_count == 2


def test_fake_llm_invalid_dict_raises_llm_error(fake_llm):
    fake_llm.queue({"n": 1})
    with pytest.raises(LLMError):
        fake_llm.complete_json("s", "u", Out)
    fake_llm.queue_text("t")
    assert fake_llm.complete_text("s", "u") == "t"


# -- Supabase stub ----------------------------------------------------------
class _Result:
    def __init__(self, data):
        self.data = data


class _Query:
    def __init__(self, client, name):
        self.client, self.name, self.row = client, name, None

    def select(self, *_):
        return self

    def limit(self, *_):
        return self

    def eq(self, *_):
        return self

    def order(self, *_):
        return self

    def insert(self, row):
        self.row = row
        return self

    def execute(self):
        if self.client.fail:
            raise RuntimeError("supabase down")
        if self.row is not None:
            self.client.inserted.append((self.name, self.row))
            return _Result([self.row])
        return _Result([])


class StubSupabase:
    def __init__(self):
        self.inserted: list[tuple[str, dict]] = []
        self.fail = False

    def table(self, name):
        return _Query(self, name)


def _schema_columns():
    sql = (Path(__file__).resolve().parent.parent / "db" / "schema.sql").read_text()
    tables = {}
    for m in re.finditer(r"create table if not exists (\w+) \((.*?)\n\);", sql, re.DOTALL):
        allcols, required = set(), set()
        for line in m.group(2).splitlines():
            line = line.strip().rstrip(",")
            if not line:
                continue
            col = line.split()[0]
            allcols.add(col)
            low = line.lower()
            if "generated" in low:
                continue
            if "primary key" in low or ("not null" in low and "default" not in low):
                required.add(col)
        tables[m.group(1)] = (allcols, required)
    return tables


def test_supabase_inserted_columns_match_schema_sql(sample_profile):
    stub = StubSupabase()
    st = SupabaseStorage("u", "k", client=stub)
    cid = st.save_candidate("run1", CandidateResult(profile=sample_profile))
    st.log_link_check(cid, LinkCheck(kind="linkedin", status=CheckStatus.FAILED, summary="s"))
    st.save_job_posting(JobPosting(title="t"), None)
    schema = _schema_columns()
    assert set(schema) == {"candidates", "link_checks", "job_postings"}
    assert {t for t, _ in stub.inserted} == set(schema)
    for table, row in stub.inserted:
        allcols, required = schema[table]
        assert required <= set(row) <= allcols, table


def test_supabase_schema_keeps_rls_enabled():
    sql = (Path(__file__).resolve().parent.parent / "db" / "schema.sql").read_text().lower()
    assert sql.count("enable row level security") == 3
    assert "disable row level security" not in sql and "create policy" not in sql


def test_supabase_strips_nul(sample_profile):
    stub = StubSupabase()
    st = SupabaseStorage("u", "k", client=stub)
    prof = sample_profile.model_copy(update={"raw_text": "a\x00b", "name": "N\x00ame"})
    st.save_candidate("r", CandidateResult(profile=prof))
    _, row = stub.inserted[0]
    assert row["name"] == "Name" and row["data"]["profile"]["raw_text"] == "ab"
    assert "\\u0000" not in json.dumps(row) and "\x00" not in json.dumps(row)


def test_supabase_mid_run_failure_falls_back(sample_profile, tmp_path):
    stub = StubSupabase()
    st = SupabaseStorage("u", "k", client=stub, fallback=SQLiteStorage(tmp_path / "fb.db"))
    res = CandidateResult(profile=sample_profile)
    st.save_candidate("r1", res)
    stub.fail = True
    cid = st.save_candidate("r1", res)  # must not raise
    chk = LinkCheck(kind="project_url", status=CheckStatus.FAILED, summary="s")
    st.log_link_check(cid, chk)
    assert st.save_job_posting(JobPosting(title="t"), None)
    assert st.list_candidates("r1") == [res]  # served from fallback while remote is down
    assert st.list_link_checks(cid) == [chk]
    stub.fail = False
    assert len(st.list_candidates("r1")) == 1  # fallback rows (remote stub returns no rows)
