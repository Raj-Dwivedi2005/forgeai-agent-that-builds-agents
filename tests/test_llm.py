"""Tests for LLMClient: caching, JSON repair, deterministic fallback, cross-family selection, budget."""

from pathlib import Path

import pytest
from pydantic import BaseModel

from forgeai.config import ForgeConfig
from forgeai.llm import (
    BudgetExceededError,
    LLMClient,
    StubBackend,
    extract_json_payload,
    extract_model_family,
)


class _DummySchema(BaseModel):
    topic: str
    count: int


def test_extract_model_family() -> None:
    assert extract_model_family("qwen2.5:3b") == "qwen"
    assert extract_model_family("llama3.2:3b") == "llama"
    assert extract_model_family("gemma2-9b-it") == "gemma"


def test_pick_cross_family_ollama_models() -> None:
    gen, judge = LLMClient._pick_ollama_models(
        ["qwen2.5:3b", "qwen2.5:7b", "llama3.2:3b"],
        "qwen2.5:3b",
        "qwen2.5:7b",  # same family preferred -> should override to llama3.2:3b
    )
    assert gen == "qwen2.5:3b"
    assert extract_model_family(judge) != extract_model_family(gen)
    assert judge == "llama3.2:3b"


def test_json_repair_succeeds_within_two_retries(tmp_path: Path) -> None:
    calls = {"n": 0}

    def _handler(_model: str, _prompt: str, _json_mode: bool) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return "Here is the output: {bad json"
        return '```json\n{"topic": "leave", "count": 24}\n```'

    cfg = ForgeConfig(provider="stub", cache_dir=tmp_path / "cache")
    client = LLMClient(cfg, StubBackend(_handler), "qwen2.5:3b", "llama3.2:3b", use_cache=False)
    res, used_fallback = client.complete_structured(
        "extract",
        _DummySchema,
        fallback_fn=lambda: _DummySchema(topic="fallback", count=0),
    )
    assert used_fallback is False
    assert res.topic == "leave"
    assert res.count == 24
    assert client.telemetry.json_repairs == 1


def test_json_repair_falls_back_after_two_failures(tmp_path: Path) -> None:
    def _always_bad(_model: str, _prompt: str, _json_mode: bool) -> str:
        return "not json at all"

    cfg = ForgeConfig(provider="stub", cache_dir=tmp_path / "cache")
    client = LLMClient(cfg, StubBackend(_always_bad), "qwen2.5:3b", "llama3.2:3b", use_cache=False)
    res, used_fallback = client.complete_structured(
        "extract",
        _DummySchema,
        max_repairs=2,
        fallback_fn=lambda: _DummySchema(topic="safe_fallback", count=1),
    )
    assert used_fallback is True
    assert res.topic == "safe_fallback"
    assert client.telemetry.json_repairs == 2
    assert client.telemetry.deterministic_fallbacks == 1


def test_disk_cache_prevents_duplicate_backend_calls(tmp_path: Path) -> None:
    calls = {"n": 0}

    def _handler(_model: str, _prompt: str, _json_mode: bool) -> str:
        calls["n"] += 1
        return '{"topic": "cached", "count": 7}'

    cfg = ForgeConfig(provider="stub", cache_dir=tmp_path / "cache")
    client = LLMClient(cfg, StubBackend(_handler), "qwen2.5:3b", "llama3.2:3b", use_cache=True)
    r1 = client.complete_text("hello world", json_mode=True)
    r2 = client.complete_text("hello world", json_mode=True)
    assert calls["n"] == 1
    assert r1.cached is False
    assert r2.cached is True
    assert client.telemetry.cache_hits == 1


def test_token_budget_enforcement(tmp_path: Path) -> None:
    cfg = ForgeConfig(provider="stub", cache_dir=tmp_path / "cache", token_budget=5)
    client = LLMClient(cfg, StubBackend(), "qwen2.5:3b", "llama3.2:3b", use_cache=False)
    client.complete_text("this prompt has plenty of tokens to exceed budget 5")
    with pytest.raises(BudgetExceededError):
        client.complete_text("second call should fail budget")


def test_extract_json_payload_handles_fences() -> None:
    raw = 'Sure!\n```json\n{"a": 1}\n```\nHope that helps.'
    assert extract_json_payload(raw) == '{"a": 1}'
