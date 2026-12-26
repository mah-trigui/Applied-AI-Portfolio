"""Applied AI Portfolio - Multiagent / make_screenshot.

portfolio screenshot for the multi-agent demo: runs the graph live and

captures the question, route trace and final answer as a PNG card.

Usage (repo root, needs LLM quota):
    python -X utf8 -m multiagent.make_screenshot

Uses only generated TelcoNova sample data."""
# Portfolio code: multiagent/make_screenshot.py
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from multiagent.src.graph import ask  # noqa: E402

QUESTIONS = [
    ("What is the capacity gap for next month in the North region, "
     "and how does it compare to the planned hours?", "both"),
    ("Estimate the labour hours needed for 120 new spans in the South.", "forecast"),
    ("Which technician has the most completed work orders?", "sql"),
]


def wrap(text, width=95):
    words, text_lines, cur = text.split(), [], ""
    for width_v in words:
        if len(cur) + len(width_v) + 1 > width:
            text_lines.append(cur); cur = width_v
        else:
            cur = (cur + " " + width_v).strip()
    if cur:
        text_lines.append(cur)
    return text_lines


def main():
    cards = []
    for query_txt, _ in QUESTIONS:
        print("running:", query_txt[:60])
        cards.append(ask(query_txt))

    # build text blocks first, then size the figure to the total line count
    blocks = []
    for (query_txt, exp), reply in zip(QUESTIONS, cards):
        trace = " -> ".join(t.get("node", "?") for t in reply["trace"])
        out_lines = wrap("Q: " + query_txt)
        out_lines += [f"route: {reply['route']} (expected {exp})   trace: {trace}", ""]
        out_lines += wrap(reply.get("answer", "(no answer)"))
        blocks.append(out_lines)

    n_lines = sum(len(b) for b in blocks) + len(blocks) + 3  # gaps + title
    line_in = 0.175          # inches per text line (9.5pt + leading)
    height = 0.45 + line_in * n_lines
    fig = plt.figure(figsize=(11, height))
    # draw in axes coords where 1 unit == 1 inch, so line spacing is absolute
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 11)
    ax.set_ylim(height, 0)   # top-down, in inches
    ax.text(0.15, 0.3, "TelcoNova multi-agent analyst (LangGraph) — synthetic data POC",
            fontsize=13, fontweight="bold", va="top")
    y_val = 0.3 + line_in * 2
    for out_lines in blocks:
        ax.text(0.15, y_val, "\n".join(out_lines), va="top", fontsize=9.5, family="monospace")
        y_val += line_in * (len(out_lines) + 1)
    payload = ROOT / "screenshots" / "01_multiagent_run.png"
    payload.parent.mkdir(exist_ok=True)
    fig.savefig(payload, dpi=130)
    print("saved ->", payload)


if __name__ == "__main__":
    main()
