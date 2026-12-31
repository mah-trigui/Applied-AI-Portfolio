from types import SimpleNamespace as NS

import pytest
from pydantic import BaseModel

from telconova.config import Settings
from telconova.llm import Gateway, LLMError


def reply(text):
    return NS(choices=[NS(message=NS(content=text, tool_calls=None))], usage=NS(prompt_tokens=3, completion_tokens=2))


def make(tmp_path, tracer, behaviour, monkeypatch, fallback="ollama:b"):
    calls = []

    def create(**kwargs):
        calls.append(kwargs["model"])
        return behaviour(kwargs)

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    settings = Settings(TELCONOVA_VAR_DIR=tmp_path, gen_model="groq:a", fallback_models=fallback)
    client = NS(chat=NS(completions=NS(create=create)))
    return Gateway(settings, tracer, client_factory=lambda base, key: client), calls


def test_falls_back_to_the_next_model(tmp_path, tracer, monkeypatch):
    def behaviour(kwargs):
        if kwargs["model"] == "a":
            raise TimeoutError("slow free tier")
        return reply("from fallback")

    gateway, calls = make(tmp_path, tracer, behaviour, monkeypatch)
    assert gateway.chat([{"role": "user", "content": "hi"}]).text == "from fallback"
    assert calls == ["a", "b"]
    statuses = [s["status"] for s in tracer.spans()]
    assert sorted(statuses) == ["error", "ok"]


def test_cache_and_structured_repair(tmp_path, tracer, monkeypatch):
    class Out(BaseModel):
        n: int

    answers = iter(['{"n": "many"}', 'Sure: ```{"n": 4}```'])
    gateway, calls = make(tmp_path, tracer, lambda kw: reply(next(answers)), monkeypatch, fallback="")
    assert gateway.structured([{"role": "user", "content": "count"}], Out).n == 4
    assert len(calls) == 2
    assert gateway.structured([{"role": "user", "content": "count"}], Out).n == 4
    assert len(calls) == 2  # both rounds served from cache


def test_missing_key_means_unavailable(tmp_path, tracer, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    gateway = Gateway(Settings(TELCONOVA_VAR_DIR=tmp_path, gen_model="groq:a", fallback_models=""), tracer)
    assert not gateway.available
    with pytest.raises(LLMError):
        gateway.chat([{"role": "user", "content": "hi"}])
