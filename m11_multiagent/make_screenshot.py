"""M10-style screenshot for the multi-agent demo: runs the graph live and
captures the question, route trace and final answer as a PNG card.

Usage (repo root, needs LLM quota):
    python -X utf8 -m m11_multiagent.make_screenshot
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from m11_multiagent.src.graph import ask  # noqa: E402

QUESTIONS = [
    ("What is the capacity gap for next month in the North region, "
     "and how does it compare to the planned hours?", "both"),
    ("Estimate the labour hours needed for 120 new spans in the South.", "forecast"),
    ("Which technician has the most completed work orders?", "sql"),
]


def wrap(text, width=95):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        lines.append(cur)
    return lines


def main():
    cards = []
    for q, _ in QUESTIONS:
        print("running:", q[:60])
        cards.append(ask(q))

    # build text blocks first, then size the figure to the total line count
    blocks = []
    for (q, exp), res in zip(QUESTIONS, cards):
        trace = " -> ".join(t.get("node", "?") for t in res["trace"])
        lines = wrap("Q: " + q)
        lines += [f"route: {res['route']} (expected {exp})   trace: {trace}", ""]
        lines += wrap(res.get("answer", "(no answer)"))
        blocks.append(lines)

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
    y = 0.3 + line_in * 2
    for lines in blocks:
        ax.text(0.15, y, "\n".join(lines), va="top", fontsize=9.5, family="monospace")
        y += line_in * (len(lines) + 1)
    out = ROOT / "screenshots" / "01_multiagent_run.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130)
    print("saved ->", out)


if __name__ == "__main__":
    main()
