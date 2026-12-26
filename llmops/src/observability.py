"""Applied AI Portfolio - Llmops / observability.

LLM observability: parse logs/llm_calls.jsonl into metrics + a Streamlit dashboard.

Every LLM call in the repo already goes through shared/llm_client.py, which
appends {ts, model, latency_s, prompt_tokens, completion_tokens, cached} to
logs/llm_calls.jsonl. This module turns that log into an ops view:
calls per day, model mix, latency p50/p95, token usage and a cost estimate
(prices are rough free-tier-era estimates, configurable in PRICES).

Run dashboard:  streamlit run llmops/dashboard.py

Uses only generated TelcoNova sample data."""
# Portfolio code: llmops/src/observability.py
import json
import pathlib
import statistics
import time
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
LOG = ROOT / "logs" / "llm_calls.jsonl"

# USD per 1M tokens (rough, for a cost *estimate* only — stated on the UI)
PRICES = {  # (prompt, completion)
    "default": (0.5, 1.5),
}


def read_log(path=LOG):
    if not path.exists():
        return []
    payload = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            payload.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # tolerate torn lines
    return payload


def summarize(rows):
    if not rows:
        return {"n": 0}
    lat = sorted(r.get("latency_s") or 0 for r in rows)
    by_model = Counter(r.get("model", "?") for r in rows)
    by_day = Counter(time.strftime("%Y-%m-%d", time.localtime(r["ts"])) for r in rows)
    pt = sum(r.get("prompt_tokens") or 0 for r in rows)
    ct = sum(r.get("completion_tokens") or 0 for r in rows)
    cost = 0.0
    for got in rows:
        fpath, cell = PRICES.get(got.get("model", ""), PRICES["default"])
        cost += ((got.get("prompt_tokens") or 0) * fpath + (got.get("completion_tokens") or 0) * cell) / 1e6
    cnt = len(rows)
    return dict(
        n=cnt,
        cached=sum(1 for r in rows if r.get("cached")),
        cache_hit_rate=round(sum(1 for r in rows if r.get("cached")) / cnt, 3),
        models=dict(by_model),
        days=dict(sorted(by_day.items())),
        p50_latency_s=round(statistics.median(lat), 2),
        p95_latency_s=round(lat[int(0.95 * (cnt - 1))], 2),
        prompt_tokens=pt, completion_tokens=ct,
        est_cost_usd=round(cost, 4),
    )


def main():
    txt = summarize(read_log())
    print(json.dumps(txt, indent=2))


if __name__ == "__main__":
    main()
