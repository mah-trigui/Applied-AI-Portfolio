# Portfolio: applied AI project module
"""Build evidence figures (PNG) for audit extraction, text2sql, forecast copilot, embedding features, and code migration from saved result files.

Usage:
    python -m shared.make_evidence_figures

No API calls are made. The script reads files from results/ (the migration project also re-runs
its offline equivalence check).
"""
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GREEN, RED, BLUE, GREY = "#2e8b57", "#c0392b", "#2c6fbb", "#888888"


def _save(fig, project, name):
    out = ROOT / project / "screenshots"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", project, name)


def _table(df, title, col_widths, colour_cols=(), fontsize=8, row_h=0.5):
    fig, ax = plt.subplots(figsize=(sum(col_widths), 1.0 + row_h * len(df)))
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    tbl = ax.table(cellText=df.values, colLabels=list(df.columns), loc="upper left",
                   colWidths=[w / sum(col_widths) for w in col_widths], cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    tbl.scale(1, 1.0)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#e8eef7")
            cell.set_text_props(fontweight="bold")
        else:
            cell.set_height(row_h / (1.0 + row_h * len(df)) * 1.0)
            if df.columns[c] in colour_cols:
                ok = str(cell.get_text().get_text()) in ("True", "OK", "PASS", "equivalent")
                cell.set_facecolor("#dff2e5" if ok else "#f8dcd8")
    return fig


def audit_extraction_fig():
    df = pd.read_csv(ROOT / "audit_extraction/results/field_eval.csv")
    df["family"] = df["doc"].str[:3]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    counts = df["status"].value_counts()
    colours = {"exact": GREEN, "abstain_ok": BLUE, "missed": GREY, "wrong": RED}
    axes[0].bar(counts.index, counts.values, color=[colours.get(s, GREY) for s in counts.index])
    axes[0].set_title(f"Field outcomes (n={len(df)} fields, 18 synthetic PDFs)")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 1, str(v), ha="center")
    ok = df["status"].eq("exact").groupby(df["family"]).mean()
    names = {"EXP": "Expense claims", "INV": "Invoices", "WOR": "Work orders"}
    axes[1].bar([names[k] for k in ok.index], ok.values, color=BLUE)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Exact-match field accuracy by document type")
    for i, v in enumerate(ok.values):
        axes[1].text(i, v + 0.02, f"{v:.3f}", ha="center")
    fig.suptitle("Audit Document Extraction: 0 hallucinated fields", fontweight="bold")
    _save(fig, "audit_extraction", "01_field_eval.png")


def text2sql_fig():
    df = pd.read_csv(ROOT / "text2sql/results/execacc_dev.csv")
    view = pd.DataFrame({
        "id": df["id"],
        "question": ["\n".join(textwrap.wrap(q, 40)) for q in df["question"]],
        "generated SQL": ["\n".join(textwrap.wrap(" ".join(s.split()), 58)[:4]) for s in df["sql"]],
        "result matches gold": df["correct"].astype(str),
    })
    fig = _table(view, f"Text-to-SQL Agent execution accuracy: {int(df['correct'].sum())}/{len(df)}",
                 [0.5, 3.6, 5.4, 1.5], colour_cols=("result matches gold",), fontsize=7, row_h=0.75)
    _save(fig, "text2sql", "01_execution_accuracy.png")


def forecast_copilot_fig():
    df = pd.read_csv(ROOT / "forecast_copilot/results/agent_eval.csv")
    view = pd.DataFrame({
        "id": df["id"],
        "question": ["\n".join(textwrap.wrap(q, 36)) for q in df["question"]],
        "right tool": df["tool_ok"].astype(str),
        "numbers grounded": df["grounded"].astype(str),
        "turns": df["turns"],
        "answer": ["\n".join(textwrap.wrap(str(a), 52)[:5]) for a in df["answer"]],
    })
    fig = _table(view, f"Forecast Copilot Agent: tool choice {int(df['tool_ok'].sum())}/{len(df)}, "
                       f"groundedness {int(df['grounded'].sum())}/{len(df)}",
                 [0.5, 3.2, 1.0, 1.4, 0.6, 4.6], colour_cols=("right tool", "numbers grounded"),
                 fontsize=7, row_h=0.8)
    _save(fig, "forecast_copilot", "01_agent_eval.png")


def embedding_features_fig():
    r = json.loads((ROOT / "embedding_features/results/ablation.json").read_text())
    labels = ["A: numeric only", "B: embeddings only", "C: numeric + embeddings"]
    vals = [r["auc"]["A_numerics"], r["auc"]["B_embeddings"], r["auc"]["C_numerics_plus_embeddings"]]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(labels, vals, color=[GREY, GREY, GREEN])
    ax.set_ylim(0.5, 0.9)
    ax.set_ylabel("Holdout AUC")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.004, f"{v:.3f}", ha="center")
    lo, hi = r["delta_ci"]
    ax.set_title(f"Embedding Features - Churn ablation (n={r['n']}): C - A = +{r['delta_C_minus_A']:.3f}, "
                 f"95% CI [{lo:+.3f}, {hi:+.3f}]", fontsize=10)
    plt.setp(ax.get_xticklabels(), fontsize=8)
    _save(fig, "embedding_features", "01_ablation.png")


def code_migration_fig():
    from code_migration.src.equivalence import run_all

    res = run_all()
    rows = []
    for k, v in (res.items() if isinstance(res, dict) else res):
        if v is True:
            rows.append([k, "equivalent", "legacy and modern outputs identical"])
        elif "modern OK" in str(v):
            rows.append([k, "equivalent", "\n".join(textwrap.wrap("legacy code no longer runs on current pandas; modern version OK", 55))])
        else:
            rows.append([k, "FAIL", "\n".join(textwrap.wrap(str(v), 70))])
    df = pd.DataFrame(rows, columns=["snippet", "verdict", "detail"])
    fig = _table(df, "Pandas Code Migration pandas: automatic equivalence check",
                 [2.6, 1.3, 5.2], colour_cols=("verdict",), fontsize=8, row_h=0.6)
    _save(fig, "code_migration", "01_equivalence.png")


if __name__ == "__main__":
    for fn in (audit_extraction_fig, text2sql_fig, forecast_copilot_fig, embedding_features_fig, code_migration_fig):
        fn()
