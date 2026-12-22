# Portfolio: applied AI project module
"""Tool-calling agent loop for the planning/forecast copilot.

Protocol: each model turn must return one JSON object, either
{"tool": name, "args": {...}} to invoke a tool, or {"answer": "..."} to finish.

Guardrails:
- Unknown tools or bad arguments are fed back as errors and retried (up to max turns).
- Final answers may only include numbers that appeared in tool outputs
  (checked by _numbers_grounded). If not grounded, the answer is rejected once
  with feedback listing unsupported numbers.
"""
import json, re
from shared.llm_client import chat
from m5_forecast_copilot.src.tools import TOOLS, TOOL_DOCS

SYSTEM = f"""You are a telecom construction planning copilot.
You answer ONLY with tool-grounded numbers. Rules:
1. Reply with ONE JSON object per turn, nothing else.
2. To use a tool: {{"tool": "<name>", "args": {{...}}}}
3. When you have everything, answer: {{"answer": "<max 3 sentences, numbers only from tool results>"}}
4. Never invent a number you did not receive from a tool.
{TOOL_DOCS}"""


def _parse(text):
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _numbers_in(obj):
    """All numbers appearing in a tool result, as strings for citation check."""
    return set(re.findall(r"-?\d+(?:\.\d+)?", json.dumps(obj)))


def _numbers_grounded(answer, seen_numbers):
    """Every number in the answer must appear in some tool result."""
    for n in re.findall(r"-?\d+(?:\.\d+)?", answer):
        if n not in seen_numbers and n.rstrip("0").rstrip(".") not in {
                x.rstrip("0").rstrip(".") for x in seen_numbers}:
            return False, n
    return True, None


def run(question, model=None, max_turns=6):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    seen_numbers, trace = set(), []
    rejected_once = False
    for _ in range(max_turns):
        r = chat(msgs, model=model, temperature=0.0, json_mode=True)
        obj = _parse(r["text"])
        if obj is None:
            msgs.append({"role": "assistant", "content": r["text"]})
            msgs.append({"role": "user", "content": "Invalid reply. One JSON object only."})
            continue
        if "answer" in obj:
            ok, bad = _numbers_grounded(obj["answer"], seen_numbers)
            if not ok and not rejected_once:
                rejected_once = True
                msgs.append({"role": "assistant", "content": r["text"]})
                msgs.append({"role": "user", "content":
                             f"Number {bad} is not in any tool result. Call a tool or remove it."})
                continue
            return dict(answer=obj["answer"], grounded=ok, trace=trace, turns=len(trace))
        name = obj.get("tool")
        if name not in TOOLS:
            out = {"error": f"unknown tool {name!r}"}
        else:
            try:
                out = TOOLS[name](**(obj.get("args") or {}))
            except TypeError as e:
                out = {"error": f"bad args: {e}"}
        trace.append(dict(tool=name, args=obj.get("args"), result=out))
        seen_numbers |= _numbers_in(out)
        msgs.append({"role": "assistant", "content": r["text"]})
        msgs.append({"role": "user", "content": f"Tool result: {json.dumps(out)}"})
    return dict(answer=None, grounded=False, trace=trace, turns=len(trace),
                error="max turns exceeded")
