"""Applied AI Portfolio - Forecast Copilot / agent.

Tool-calling agent loop for the planning copilot.

Protocol: the model must reply with a single JSON object per turn, either
{"tool": name, "args": {...}} to call a tool, or {"answer": "..."} to finish.
Guardrails:
- unknown tool / bad args => the error text is fed back, model retries (max turns)
- the final answer may only cite numbers that appeared in a tool result
  (verified by _numbers_grounded); an unevidence-backed answer is rejected once and
  the model is told which numbers are not in any tool output.

All data in this workspace is fictitious TelcoNova data."""
# Applied AI Portfolio | forecast_copilot | agent (synthetic TelcoNova data)
import json
import re
from shared.llm_client import chat
from forecast_copilot.src.tools import TOOLS, TOOL_DOCS

SYSTEM = f"""You are a telecom construction planning copilot.
You answer ONLY with tool-grounded numbers. Rules:
1. Reply with ONE JSON object per turn, nothing else.
2. To use a tool: {{"tool": "<name>", "args": {{...}}}}
3. When you have everything, answer: {{"answer": "<max 3 sentences, numbers only from tool results>"}}
4. Never invent a number you did not receive from a tool.
{TOOL_DOCS}"""


def _parse(text):
    match_obj = re.search(r"\{.*\}", text, re.DOTALL)
    if not match_obj:
        return None
    try:
        return json.loads(match_obj.group(0))
    except json.JSONDecodeError:
        return None


def _pull_numbers_from(obj):
    """All numbers appearing in a tool result, as strings for citation check."""
    return set(re.findall(r"-?\d+(?:\.\d+)?", json.dumps(obj)))


def _numbers_grounded(answer, seen_numbers):
    """Every number in the answer must appear in some tool result."""
    for cnt in re.findall(r"-?\d+(?:\.\d+)?", answer):
        if cnt not in seen_numbers and cnt.rstrip("0").rstrip(".") not in {
                x.rstrip("0").rstrip(".") for x in seen_numbers}:
            return False, cnt
    return True, None


def _invoke_tool(label, args):
    """Run a registered planning tool, converting bad calls into error payloads."""
    if label not in TOOLS:
        return {"error": f"unknown tool {label!r}"}
    try:
        return TOOLS[label](**(args or {}))
    except TypeError as e:
        return {"error": f"bad args: {e}"}


def run(question, model=None, max_turns=6):
    prompt_msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    seen_numbers, trace = set(), []
    rejected_once = False
    for _ in range(max_turns):
        got = chat(prompt_msgs, model=model, temperature=0.0, json_mode=True)
        item_obj = _parse(got["text"])
        if item_obj is None:
            prompt_msgs.append({"role": "assistant", "content": got["text"]})
            prompt_msgs.append({"role": "user", "content": "Invalid reply. One JSON object only."})
            continue
        if "answer" in item_obj:
            passed, bad = _numbers_grounded(item_obj["answer"], seen_numbers)
            if not passed and not rejected_once:
                rejected_once = True
                prompt_msgs.append({"role": "assistant", "content": got["text"]})
                prompt_msgs.append({"role": "user", "content":
                             f"Number {bad} is not in any tool result. Call a tool or remove it."})
                continue
            return dict(answer=item_obj["answer"], grounded=passed, trace=trace, turns=len(trace))
        label = item_obj.get("tool")
        payload = _invoke_tool(label, item_obj.get("args"))
        trace.append(dict(tool=label, args=item_obj.get("args"), result=payload))
        seen_numbers |= _pull_numbers_from(payload)
        prompt_msgs.append({"role": "assistant", "content": got["text"]})
        prompt_msgs.append({"role": "user", "content": f"Tool result: {json.dumps(payload)}"})
    return dict(answer=None, grounded=False, trace=trace, turns=len(trace),
                error="max turns exceeded")
