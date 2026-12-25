import hashlib, json, os, pathlib, time
from functools import lru_cache
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, APIConnectionError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

ROOT = pathlib.Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
CACHE_DIR = ROOT / ".cache" / "llm"
LOG_FILE = ROOT / "logs" / "llm_calls.jsonl"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE.parent.mkdir(exist_ok=True)

MIN_INTERVAL = float(os.getenv("MIN_INTERVAL_S", "2.5"))  # free-tier rate limit guard
URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
}
_last_call = 0.0


def base_url(provider: str) -> str:
    """Endpoint for a provider. Built-ins are listed in URLS; any other
    OpenAI-compatible server is configured without touching this file:

        MYPROVIDER_BASE_URL=https://api.example.com/v1
        MYPROVIDER_API_KEY=...
        GEN_MODEL=myprovider:some-model-id
    """
    if provider in URLS:
        return URLS[provider]
    url = os.getenv(f"{provider.upper()}_BASE_URL")
    if not url:
        raise ValueError(
            f"Unknown provider {provider!r}. Known: {', '.join(URLS)}, or set "
            f"{provider.upper()}_BASE_URL=https://... in your .env"
        )
    return url


def _client(provider: str) -> OpenAI:
    key = os.getenv(f"{provider.upper()}_API_KEY") or "ollama"
    return OpenAI(base_url=base_url(provider), api_key=key)


@lru_cache(maxsize=2)
def _local_model(model_name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    return tok, AutoModelForCausalLM.from_pretrained(model_name)


def _call_local(model_name, messages, max_new_tokens=256):
    """Run a Hugging Face model on this machine; the prompt never leaves the PC."""
    import torch
    tok, model = _local_model(model_name)
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
    new = out[0][ids["input_ids"].shape[1]:]
    text = tok.decode(new, skip_special_tokens=True)
    return text, time.time() - t0, ids["input_ids"].shape[1], len(new)


@retry(
    retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
    stop=stop_after_attempt(6),
    wait=wait_exponential(multiplier=2, min=4, max=60),
    reraise=True,
)
def _call(provider, model_name, messages, temperature, json_mode):
    global _last_call
    gap = MIN_INTERVAL - (time.time() - _last_call)
    if gap > 0:
        time.sleep(gap)
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    t0 = time.time()
    resp = _client(provider).chat.completions.create(
        model=model_name, messages=messages, temperature=temperature, **kwargs
    )
    _last_call = time.time()
    return resp, time.time() - t0


def chat(messages, model=None, temperature=0.0, json_mode=False, use_cache=True) -> dict:
    """Return {text, model, latency_s, prompt_tokens, completion_tokens, cached}."""
    spec = model or os.environ["GEN_MODEL"]
    provider, model_name = spec.split(":", 1)
    key = hashlib.sha256(
        json.dumps([spec, messages, temperature, json_mode], sort_keys=True).encode()
    ).hexdigest()
    path = CACHE_DIR / f"{key}.json"
    if use_cache and path.exists():
        return {**json.loads(path.read_text(encoding="utf-8")), "cached": True}
    if provider == "local":
        text, latency, p_tok, c_tok = _call_local(model_name, messages)
        out = {"text": text, "model": spec, "latency_s": round(latency, 3),
               "prompt_tokens": p_tok, "completion_tokens": c_tok, "cached": False}
        path.write_text(json.dumps(out), encoding="utf-8")
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**out, "ts": time.time()}) + "\n")
        return out
    resp, latency = _call(provider, model_name, messages, temperature, json_mode)
    usage = resp.usage
    out = {
        "text": resp.choices[0].message.content or "",
        "model": spec,
        "latency_s": round(latency, 3),
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "cached": False,
    }
    path.write_text(json.dumps(out), encoding="utf-8")
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({**out, "ts": time.time()}) + "\n")
    return out
