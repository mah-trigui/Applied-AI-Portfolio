"""LLM observability: parse logs/llm_calls.jsonl into metrics + a Streamlit dashboard.

Every LLM call in the repo already goes through shared/llm_client.py, which
appends {ts, model, latency_s, prompt_tokens, completion_tokens, cached} to
logs/llm_calls.jsonl. This module turns that log into an ops view:
calls per day, model mix, latency p50/p95, token usage and a cost estimate
(prices are rough free-tier-era estimates, configurable in PRICES).

Run dashboard:  streamlit run m15_llmops/dashboard.py
"""
import json, pathlib, statistics, time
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
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # tolerate torn lines
    return out


def summarize(rows):
    if not rows:
        return {"n": 0}
    lat = sorted(r.get("latency_s") or 0 for r in rows)
    by_model = Counter(r.get("model", "?") for r in rows)
    by_day = Counter(time.strftime("%Y-%m-%d", time.localtime(r["ts"])) for r in rows)
    pt = sum(r.get("prompt_tokens") or 0 for r in rows)
    ct = sum(r.get("completion_tokens") or 0 for r in rows)
    cost = 0.0
    for r in rows:
        p, c = PRICES.get(r.get("model", ""), PRICES["default"])
        cost += ((r.get("prompt_tokens") or 0) * p + (r.get("completion_tokens") or 0) * c) / 1e6
    n = len(rows)
    return dict(
        n=n,
        cached=sum(1 for r in rows if r.get("cached")),
        cache_hit_rate=round(sum(1 for r in rows if r.get("cached")) / n, 3),
        models=dict(by_model),
        days=dict(sorted(by_day.items())),
        p50_latency_s=round(statistics.median(lat), 2),
        p95_latency_s=round(lat[int(0.95 * (n - 1))], 2),
        prompt_tokens=pt, completion_tokens=ct,
        est_cost_usd=round(cost, 4),
    )


def main():
    s = summarize(read_log())
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
