"""Live smoke test against your configured model. Prints no secrets.

    python -m telconova.smoke
"""
import sys
import time

from .agent.copilot import Copilot
from .agent.intake import extract_ticket
from .platform import Platform


def main() -> int:
    platform = Platform()
    if not platform.gateway.available:
        print("No model configured. Set GEN_MODEL and the provider API key (see settings_template.txt).")
        return 1
    print("model chain:", platform.gateway.chain)
    copilot = Copilot(platform)
    failures = []

    def timed(label, fn):
        start = time.time()
        value = fn()
        print(f"\n=== {label} ({time.time() - start:.1f}s)")
        return value

    answer = timed("knowledge", lambda: platform.answerer.ask(
        "What discount can an account manager grant without approval?"))
    print(answer.mode, "| verified:", answer.verified, "|", answer.text[:300])
    if answer.mode != "llm":
        failures.append("knowledge answer did not come from the model")
    for thread, question in (("s1", "Why did North customers complain in summer 2026?"),
                             ("s2", "Compare monthly logo churn of SME accounts in August and October 2026.")):
        turn = timed(f"copilot: {question}", lambda: copilot.ask(question, thread))
        print("tools:", [e["tool"] for e in turn.events], "| mode:", turn.mode)
        print(turn.answer[:600], "| unsupported numbers:", turn.unsupported_numbers)
        if turn.mode != "llm" or not turn.events:
            failures.append(f"copilot did not use a tool for: {question}")
    ticket, info = timed("inbox", lambda: extract_ticket(platform, "Line down again, Blueline is cheaper."))
    print(info["mode"], ticket.model_dump())
    print("\nRESULT:", "OK" if not failures else failures)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
