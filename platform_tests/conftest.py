"""Fast tests use a small fresh warehouse; model-dependent tests reuse a full build."""
import pytest

from telconova.config import Settings
from telconova.llm import LLMResponse, Tracer
from telconova.world import Warehouse


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    var = tmp_path_factory.mktemp("var")
    return Settings(TELCONOVA_VAR_DIR=var, gen_model="", fallback_models="")


@pytest.fixture(scope="session")
def built_platform(settings):
    """Full pipeline without embedding models (BM25 only) so tests run offline."""
    from telconova.build import build
    from telconova.platform import Platform

    platform = Platform(settings, models=None)
    build(platform, log=lambda *_: None)
    return platform


@pytest.fixture(scope="session")
def warehouse(built_platform) -> Warehouse:
    return built_platform.warehouse


@pytest.fixture
def tracer(tmp_path):
    return Tracer(tmp_path / "t.sqlite")


class ScriptedLLM:
    """Stands in for the gateway: returns prepared replies and records requests."""

    def __init__(self, *replies: LLMResponse):
        self.replies = list(replies)
        self.requests = []

    def chat(self, messages, tools=None, **_):
        self.requests.append(messages)
        return self.replies.pop(0)


@pytest.fixture
def scripted():
    return ScriptedLLM
