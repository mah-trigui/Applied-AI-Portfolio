"""Provider-agnostic LLM gateway: timeouts, fallback chain, tool calling,
structured output, streaming, response cache and tracing.

Any OpenAI-compatible endpoint works. Built-in providers are groq, openrouter
and ollama; others need <NAME>_BASE_URL and <NAME>_API_KEY.
"""
import hashlib
import json
import os
import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field

from openai import BadRequestError, OpenAI
from pydantic import BaseModel, ValidationError

BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
}
_THINK = re.compile(r"<think>.*?</think>", re.S)


class LLMError(RuntimeError):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached: bool = False


def parse_json(text: str) -> dict:
    """Extract the first JSON object from a model reply (tolerates code fences)."""
    text = _THINK.sub("", text)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in reply")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


def resolve(spec: str) -> tuple[str, str, str]:
    """provider:model -> (model, base_url, api_key)."""
    provider, _, model = spec.partition(":")
    if not model:
        raise LLMError(f"Model spec must be provider:model, got {spec!r}")
    base = os.getenv(f"{provider.upper()}_BASE_URL") or BASE_URLS.get(provider)
    if not base:
        raise LLMError(f"Unknown provider {provider!r}: set {provider.upper()}_BASE_URL")
    key = os.getenv(f"{provider.upper()}_API_KEY") or ("ollama" if provider == "ollama" else "")
    return model, base, key


class Gateway:
    def __init__(self, settings, tracer, client_factory=None):
        self.settings = settings
        self.tracer = tracer
        self._factory = client_factory or (lambda base, key: OpenAI(
            base_url=base, api_key=key, timeout=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries))
        self._clients = {}
        self._cache_path = settings.var_dir / "llm_cache.sqlite"
        self._sql("CREATE TABLE IF NOT EXISTS cache(key TEXT PRIMARY KEY, value TEXT)")

    def _sql(self, sql, params=()):
        con = sqlite3.connect(self._cache_path, timeout=10)
        try:
            with con:
                return con.execute(sql, params).fetchall()
        finally:
            con.close()

    @property
    def chain(self) -> list[str]:
        specs = [self.settings.gen_model, *self.settings.fallback_models.split(",")]
        usable = []
        for spec in (s.strip() for s in specs):
            if not spec:
                continue
            try:
                if resolve(spec)[2]:
                    usable.append(spec)
            except LLMError:
                continue
        return usable

    @property
    def available(self) -> bool:
        return bool(self.chain)

    def _client(self, spec):
        model, base, key = resolve(spec)
        if (base, key) not in self._clients:
            self._clients[(base, key)] = self._factory(base, key)
        return self._clients[(base, key)], model

    def _extra(self):
        return {"max_tokens": self.settings.llm_max_tokens} if self.settings.llm_max_tokens else {}

    def chat(self, messages, tools=None, temperature=0.0, json_mode=False) -> LLMResponse:
        if not self.chain:
            raise LLMError("No model configured. Set GEN_MODEL and the provider API key.")
        errors = []
        for spec in self.chain:
            key = hashlib.sha256(json.dumps(
                [spec, messages, tools, temperature, json_mode], sort_keys=True, default=str
            ).encode()).hexdigest()
            if self.settings.llm_cache and (row := self._sql("SELECT value FROM cache WHERE key=?", (key,))):
                data = json.loads(row[0][0])
                data["tool_calls"] = [ToolCall(**c) for c in data["tool_calls"]]
                data["cached"] = True
                self.tracer.log("llm", "cache_hit", 0.0, model=spec)
                return LLMResponse(**data)
            try:
                with self.tracer.span("llm", "chat", model=spec) as span:
                    response = self._call(spec, messages, tools, temperature, json_mode)
                    span.update(prompt_tokens=response.prompt_tokens,
                                completion_tokens=response.completion_tokens)
                    if not response.text and not response.tool_calls:
                        raise LLMError("empty reply")
                if self.settings.llm_cache:
                    self._sql("INSERT OR REPLACE INTO cache VALUES (?,?)",
                              (key, json.dumps(asdict(response))))
                return response
            except Exception as exc:  # try the next model in the chain
                errors.append(f"{spec}: {type(exc).__name__}")
        raise LLMError("All models failed -> " + "; ".join(errors))

    def _call(self, spec, messages, tools, temperature, json_mode) -> LLMResponse:
        client, model = self._client(spec)
        kwargs = dict(model=model, temperature=temperature, **self._extra())
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if tools:
            try:
                return self._parse(client.chat.completions.create(
                    messages=messages, tools=tools, **kwargs), spec)
            except BadRequestError:
                return self._json_protocol(spec, messages, tools, kwargs)
        return self._parse(client.chat.completions.create(messages=messages, **kwargs), spec)

    @staticmethod
    def _parse(raw, spec) -> LLMResponse:
        message = raw.choices[0].message
        calls = []
        for call in getattr(message, "tool_calls", None) or []:
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {"_invalid_json": call.function.arguments}
            calls.append(ToolCall(call.id, call.function.name, arguments))
        usage = getattr(raw, "usage", None)
        return LLMResponse(
            text=_THINK.sub("", message.content or "").strip(), tool_calls=calls, model=spec,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None))

    def _json_protocol(self, spec, messages, tools, kwargs) -> LLMResponse:
        """Tool calling for models without native support."""
        client, _ = self._client(spec)
        catalog = json.dumps([t["function"] for t in tools])
        converted = [{"role": "system", "content":
                      'To use a tool reply ONLY with {"tool": name, "arguments": {...}}. '
                      'When done reply ONLY with {"answer": text}. Tools: ' + catalog}]
        for m in messages:
            if m["role"] == "tool":
                converted.append({"role": "user", "content": f"Tool result: {m['content']}"})
            elif m.get("tool_calls"):
                fn = m["tool_calls"][0]["function"]
                converted.append({"role": "assistant",
                                  "content": f'{{"tool": "{fn["name"]}", "arguments": {fn["arguments"]}}}'})
            else:
                converted.append(m)
        response = self._parse(client.chat.completions.create(messages=converted, **kwargs), spec)
        try:
            data = parse_json(response.text)
        except ValueError:
            return response
        if "tool" in data:
            response.tool_calls = [ToolCall(f"call_{time.time_ns()}", data["tool"],
                                            data.get("arguments") or {})]
            response.text = ""
        elif "answer" in data:
            response.text = str(data["answer"])
        return response

    def structured(self, messages, schema: type[BaseModel]) -> BaseModel:
        """Validated JSON output with one repair round."""
        history = [{"role": "system", "content":
                    "Reply with one JSON object matching this JSON schema, nothing else:\n"
                    + json.dumps(schema.model_json_schema())}, *messages]
        for attempt in range(2):
            reply = self.chat(history, json_mode=True)
            try:
                return schema.model_validate(parse_json(reply.text))
            except (ValueError, ValidationError) as exc:
                if attempt:
                    raise LLMError(f"Model did not return valid {schema.__name__}") from exc
                history += [{"role": "assistant", "content": reply.text},
                            {"role": "user", "content": f"Invalid: {str(exc)[:600]}. Return corrected JSON only."}]

    def stream(self, messages, temperature=0.0):
        """Yield text chunks; falls back to the next model until the first token."""
        if not self.chain:
            raise LLMError("No model configured.")
        errors = []
        for spec in self.chain:
            client, model = self._client(spec)
            started = False
            start = time.perf_counter()
            try:
                events = client.chat.completions.create(
                    model=model, messages=messages, temperature=temperature, stream=True, **self._extra())
                for event in events:
                    piece = event.choices[0].delta.content if event.choices else None
                    if piece:
                        started = True
                        yield piece
                self.tracer.log("llm", "stream", (time.perf_counter() - start) * 1000, model=spec)
                return
            except Exception as exc:
                self.tracer.log("llm", "stream", (time.perf_counter() - start) * 1000, model=spec,
                                status="error", detail=type(exc).__name__)
                if started:
                    raise LLMError(f"Stream interrupted: {type(exc).__name__}") from exc
                errors.append(f"{spec}: {type(exc).__name__}")
        raise LLMError("All models failed -> " + "; ".join(errors))
