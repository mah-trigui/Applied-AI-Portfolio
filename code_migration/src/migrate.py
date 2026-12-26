"""TelcoNova sample-data code for code migration (migrate).

LLM code-migration flow: translate legacy snippet, accept only on equivalence.

The model receives the legacy function + the pandas version + a rule list
(no behaviour change, no new deps). Its output is executed in a sandbox
namespace and must pass the SAME equivalence property tests as the
hand-written migration. A translation that fails is rejected with the test
error fed back for one repair round.

Uses only generated TelcoNova sample data."""
# Applied AI Portfolio | code_migration | migrate (synthetic TelcoNova data)
import re
from shared.llm_client import chat
from code_migration.src.equivalence import check_pair, ENTRY
from code_migration.src.legacy_snippets import LEGACY

SYSTEM = """You migrate legacy pandas code to modern pandas (2.x).
Rules: keep behaviour identical, no new dependencies, keep the function name
and signature. Return ONLY the full replacement code in one ```python block."""


def _pull_code_fence(text):
    match_obj = re.search(r"```python\s*(.+?)```", text, re.DOTALL)
    return match_obj.group(1) if match_obj else text


def migrate(key, model=None, max_repair=1):
    legacy = LEGACY[key]
    prompt_msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Migrate to pandas 2.x:\n{legacy}"}]
    for attempt in range(max_repair + 1):
        got = chat(prompt_msgs, model=model, temperature=0.0)
        code = _pull_code_fence(got["text"])
        try:
            result = check_pair(key, modern_code=code)
            return dict(key=key, code=code, accepted=True, note=str(result),
                        attempts=attempt + 1)
        except (AssertionError, Exception) as e:  # noqa: BLE001
            prompt_msgs += [{"role": "assistant", "content": got["text"]},
                     {"role": "user", "content": f"Equivalence test failed: {e}. "
                                                 "Return corrected code only."}]
    return dict(key=key, code=code, accepted=False, note="failed equivalence after repair",
                attempts=max_repair + 1)


if __name__ == "__main__":
    import sys
    for k in (sys.argv[1:] or list(LEGACY)):
        out = migrate(k)
        print(f"{k}: accepted={out['accepted']} attempts={out['attempts']}")
