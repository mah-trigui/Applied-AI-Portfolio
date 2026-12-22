# Portfolio: applied AI project module
import hashlib
import json
import os
import pathlib
import time
from functools import lru_cache

from dotenv import load_dotenv
from openai import APIConnectionError, OpenAI, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

ROOT = pathlib.Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

CACHE_DIR = ROOT / ".cache" / "llm"
LOG_FILE = ROOT / "logs" / "llm_calls.jsonl"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE.parent.mkdir(exist_ok=True)

# Simple spacing guard to stay within free-tier request limits.
MIN_INTERVAL_S = float(os.getenv("MIN_INTERVAL_S", "2.5"))
PROVIDER_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
}
_last_call_ts = 0.0


def _client(provider: str) -> OpenAI:
    api_key = os.getenv(f"{provider.upper()}_API_KEY") or "ollama"
    return OpenAI(base_url=PROVIDER_URLS[provider], api_key=api_key)


@lru_cache(maxsize=2)
def _local_model(model_name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    return tokenizer, model


def _call_local(model_name, messages, max_new_tokens=256):
    """Run a local Hugging Face model. Prompts stay on this machine."""
    import torch

    tokenizer, model = _local_model(model_name)
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    started = time.time()
    with torch.no_grad():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    prompt_len = inputs["input_ids"].shape[1]
    new_tokens = generated[0][prompt_len:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return text, time.time() - started, prompt_len, len(new_tokens)


@retry(
    retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
    stop=stop_after_attempt(6),
    wait=wait_exponential(multiplier=2, min=4, max=60),
    reraise=True,
)
def _call_remote(provider, model_name, messages, temperature, json_mode):
    global _last_call_ts
    wait_for = MIN_INTERVAL_S - (time.time() - _last_call_ts)
    if wait_for > 0:
        time.sleep(wait_for)

    request_kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    started = time.time()
    response = _client(provider).chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=temperature,
        **request_kwargs,
    )
    _last_call_ts = time.time()
    return response, time.time() - started


def chat(messages, model=None, temperature=0.0, json_mode=False, use_cache=True) -> dict:
    """Send a chat request and return a normalized response payload.

    The result includes: text, model, latency_s, prompt_tokens, completion_tokens, cached.
    """
    spec = model or os.environ["GEN_MODEL"]
    provider, model_name = spec.split(":", 1)

    cache_key = hashlib.sha256(
        json.dumps([spec, messages, temperature, json_mode], sort_keys=True).encode()
    ).hexdigest()
    cache_path = CACHE_DIR / f"{cache_key}.json"
    if use_cache and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return {**cached, "cached": True}

    if provider == "local":
        text, latency, prompt_tokens, completion_tokens = _call_local(model_name, messages)
        payload = {
            "text": text,
            "model": spec,
            "latency_s": round(latency, 3),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached": False,
        }
    else:
        response, latency = _call_remote(provider, model_name, messages, temperature, json_mode)
        usage = response.usage
        payload = {
            "text": response.choices[0].message.content or "",
            "model": spec,
            "latency_s": round(latency, 3),
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "cached": False,
        }

    cache_path.write_text(json.dumps(payload), encoding="utf-8")
    with LOG_FILE.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps({**payload, "ts": time.time()}) + "\n")
    return payload
