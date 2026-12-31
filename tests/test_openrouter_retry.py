"""Offline tests for OpenRouter retry / free-model pacing."""

from __future__ import annotations

from typing import Any

import pytest
import requests

from llm_cleaner.clients.openrouter import OpenRouterCleaner


class _FakeResponse:
    def __init__(
        self,
        status_code: int,
        payload: Any = None,
        text: str = "",
        headers: dict[str, str] | None = None,
    ):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.text = text or str(self._payload)
        self.headers = headers or {}

    def json(self) -> Any:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


class _FakeSession:
    def __init__(self, responses: list[_FakeResponse]):
        self.responses = list(responses)
        self.calls = 0

    def post(self, *args: Any, **kwargs: Any) -> _FakeResponse:
        self.calls += 1
        return self.responses.pop(0)


def test_429_records_status_instead_of_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("llm_cleaner.clients.openrouter.time.sleep", lambda _s: None)
    session = _FakeSession(
        [
            _FakeResponse(429, text='{"error":{"message":"Rate limit exceeded"}}'),
            _FakeResponse(429, text='{"error":{"message":"Rate limit exceeded"}}'),
            _FakeResponse(429, text='{"error":{"message":"Rate limit exceeded"}}'),
        ]
    )
    cleaner = OpenRouterCleaner(
        "openai/gpt-4.1-mini",
        api_key="test-key",
        session=session,  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError, match="HTTP 429"):
        cleaner._post({"model": "openai/gpt-4.1-mini", "messages": []})
    assert session.calls == 3


def test_429_then_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("llm_cleaner.clients.openrouter.time.sleep", lambda _s: None)
    session = _FakeSession(
        [
            _FakeResponse(429, text="slow down", headers={"Retry-After": "1"}),
            _FakeResponse(200, payload={"choices": [{"message": {"content": "{}"}}]}),
        ]
    )
    cleaner = OpenRouterCleaner(
        "google/gemma-4-31b-it:free",
        api_key="test-key",
        session=session,  # type: ignore[arg-type]
    )
    data, _latency = cleaner._post({"model": cleaner.model_id, "messages": []})
    assert data["choices"][0]["message"]["content"] == "{}"
    assert session.calls == 2
    assert cleaner.timeout == 180
    assert cleaner.max_retries == 8


def test_daily_quota_wait_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("llm_cleaner.clients.openrouter.time.sleep", lambda _s: None)
    session = _FakeSession(
        [
            _FakeResponse(
                429,
                text='{"error":{"message":"free-model daily limit"}}',
                headers={"Retry-After": "3600"},
            )
        ]
    )
    cleaner = OpenRouterCleaner(
        "google/gemma-4-31b-it:free",
        api_key="test-key",
        session=session,  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError, match="daily free-model quota"):
        cleaner._post({"model": cleaner.model_id, "messages": []})


UPSTREAM_429 = (
    '{"error":{"message":"Provider returned error","code":429,'
    '"metadata":{"raw":"google/gemma-4-31b-it:free is temporarily '
    'rate-limited upstream. Please retry shortly"}}}'
)


def test_upstream_429_waits_past_90s(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(
        "llm_cleaner.clients.openrouter.time.sleep", lambda s: sleeps.append(s)
    )
    session = _FakeSession(
        [
            _FakeResponse(429, text=UPSTREAM_429, headers={"Retry-After": "160"}),
            _FakeResponse(200, payload={"choices": [{"message": {"content": "{}"}}]}),
        ]
    )
    cleaner = OpenRouterCleaner(
        "google/gemma-4-31b-it:free",
        api_key="test-key",
        session=session,  # type: ignore[arg-type]
    )
    data, _latency = cleaner._post({"model": cleaner.model_id, "messages": []})
    assert data["choices"][0]["message"]["content"] == "{}"
    assert session.calls == 2
    assert 160 in sleeps


def test_upstream_429_wait_is_not_labeled_daily_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("llm_cleaner.clients.openrouter.time.sleep", lambda _s: None)
    session = _FakeSession(
        [
            _FakeResponse(429, text=UPSTREAM_429, headers={"Retry-After": "400"}),
        ]
    )
    cleaner = OpenRouterCleaner(
        "google/gemma-4-31b-it:free",
        api_key="test-key",
        session=session,  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError, match="rate limit") as exc:
        cleaner._post({"model": cleaner.model_id, "messages": []})
    assert "daily free-model quota" not in str(exc.value)


def test_retry_after_seconds_from_error_body(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(
        "llm_cleaner.clients.openrouter.time.sleep", lambda s: sleeps.append(s)
    )
    body = {
        "error": {
            "message": "Provider returned error",
            "code": 429,
            "metadata": {
                "raw": "temporarily rate-limited upstream. Please retry shortly",
                "limit_source": "upstream_provider_shared_pool",
                "retry_after_seconds": 60,
            },
        }
    }
    session = _FakeSession(
        [
            _FakeResponse(429, payload=body, text=str(body)),
            _FakeResponse(200, payload={"choices": [{"message": {"content": "{}"}}]}),
        ]
    )
    cleaner = OpenRouterCleaner(
        "openrouter/free",
        api_key="test-key",
        session=session,  # type: ignore[arg-type]
    )
    data, _latency = cleaner._post({"model": cleaner.model_id, "messages": []})
    assert data["choices"][0]["message"]["content"] == "{}"
    assert cleaner.is_free is True
    assert cleaner.timeout == 180
    assert cleaner.max_retries == 8
    assert 60 in sleeps
