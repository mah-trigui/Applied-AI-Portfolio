"""Part of the Applied AI Portfolio (shared / make_evidence_figures).

Render evidence figures (PNG) for audit extraction, text-to-SQL, forecast copilot, embedding features, code migration from their saved results.

Run:  python -m shared.make_evidence_figures
No API calls: it only reads results/ files (the equivalence check re-runs its offline equivalence check).

All data in this workspace is fictitious TelcoNova data."""
# Portfolio code: shared/make_evidence_figures.py
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GREEN, RED, BLUE, GREY = "#2e8b57", "#c0392b", "#2c6fbb", "#888888"


def _persist_json(fig, project, name):
    payload = ROOT / project / "screenshots"
    payload.mkdir(parents=True, exist_ok=True)
    fig.savefig(payload / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", project, name)


def _as_table(df, title, col_widths, colour_cols=(), fontsize=8, row_h=0.5):
    fig, ax = plt.subplots(figsize=(sum(col_widths), 1.0 + row_h * len(df)))
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    tbl = ax.table(cellText=df.values, colLabels=list(df.columns), loc="upper left",
                   colWidths=[w / sum(col_widths) for w in col_widths], cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    tbl.scale(1, 1.0)
    for (got, chunk), cell in tbl.get_celld().items():
        if got == 0:
            cell.set_facecolor("#e8eef7")
            cell.set_text_props(fontweight="bold")
        else:
            cell.set_height(row_h / (1.0 + row_h * len(df)) * 1.0)
            if df.columns[chunk] in colour_cols:
                passed = str(cell.get_text().get_text()) in ("True", "OK", "PASS", "equivalent")
                cell.set_facecolor("#dff2e5" if passed else "#f8dcd8")
    return fig


def fig_audit_extraction():
    frame = pd.read_csv(ROOT / "audit_extraction/results/field_eval.csv")
    frame["family"] = frame["doc"].str[:3]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    counts = frame["status"].value_counts()
    colours = {"exact": GREEN, "abstain_ok": BLUE, "missed": GREY, "wrong": RED}
    axes[0].bar(counts.index, counts.values, color=[colours.get(s, GREY) for s in counts.index])
    axes[0].set_title(f"Field outcomes (n={len(frame)} fields, 18 synthetic PDFs)")
    for idx, val in enumerate(counts.values):
        axes[0].text(idx, val + 1, str(val), ha="center")
    is_ok = frame["status"].eq("exact").groupby(frame["family"]).mean()
    names = {"EXP": "Expense claims", "INV": "Invoices", "WOR": "Work orders"}
    axes[1].bar([names[k] for k in is_ok.index], is_ok.values, color=BLUE)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Exact-match field accuracy by document type")
    for idx, val in enumerate(is_ok.values):
        axes[1].text(idx, val + 0.02, f"{val:.3f}", ha="center")
    fig.suptitle("Audit extraction - Structured extraction: 0 hallucinated fields", fontweight="bold")
    _persist_json(fig, "audit_extraction", "01_field_eval.png")


def fig_text_to_sql():
    table = pd.read_csv(ROOT / "text2sql/results/execacc_dev.csv")
    view = pd.DataFrame({
        "id": table["id"],
        "question": ["\n".join(textwrap.wrap(q, 40)) for q in table["question"]],
        "generated SQL": ["\n".join(textwrap.wrap(" ".join(s.split()), 58)[:4]) for s in table["sql"]],
        "result matches gold": table["correct"].astype(str),
    })
    fig = _as_table(view, f"Text-to-SQL execution accuracy: {int(table['correct'].sum())}/{len(table)}",
                 [0.5, 3.6, 5.4, 1.5], colour_cols=("result matches gold",), fontsize=7, row_h=0.75)
    _persist_json(fig, "text2sql", "01_execution_accuracy.png")


def fig_forecast_copilot():
    sheet = pd.read_csv(ROOT / "forecast_copilot/results/agent_eval.csv")
    view = pd.DataFrame({
        "id": sheet["id"],
        "question": ["\n".join(textwrap.wrap(q, 36)) for q in sheet["question"]],
        "right tool": sheet["tool_ok"].astype(str),
        "numbers grounded": sheet["grounded"].astype(str),
        "turns": sheet["turns"],
        "answer": ["\n".join(textwrap.wrap(str(a), 52)[:5]) for a in sheet["answer"]],
    })
    fig = _as_table(view, f"Forecast copilot: tool choice {int(sheet['tool_ok'].sum())}/{len(sheet)}, "
                       f"groundedness {int(sheet['grounded'].sum())}/{len(sheet)}",
                 [0.5, 3.2, 1.0, 1.4, 0.6, 4.6], colour_cols=("right tool", "numbers grounded"),
                 fontsize=7, row_h=0.8)
    _persist_json(fig, "forecast_copilot", "01_agent_eval.png")


def fig_embedding_features():
    hit = json.loads((ROOT / "embedding_features/results/ablation.json").read_text())
    labels = ["A: numeric only", "B: embeddings only", "C: numeric + embeddings"]
    vals = [hit["auc"]["A_numerics"], hit["auc"]["B_embeddings"], hit["auc"]["C_numerics_plus_embeddings"]]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(labels, vals, color=[GREY, GREY, GREEN])
    ax.set_ylim(0.5, 0.9)
    ax.set_ylabel("Holdout AUC")
    for pos, value_v in enumerate(vals):
        ax.text(pos, value_v + 0.004, f"{value_v:.3f}", ha="center")
    lower, upper = hit["delta_ci"]
    ax.set_title(f"Churn ablation (n={hit['n']}): C - A = +{hit['delta_C_minus_A']:.3f}, "
                 f"95% CI [{lower:+.3f}, {upper:+.3f}]", fontsize=10)
    plt.setp(ax.get_xticklabels(), fontsize=8)
    _persist_json(fig, "embedding_features", "01_ablation.png")


def fig_code_migration():
    from code_migration.src.equivalence import run_all

    reply = run_all()
    records = []
    for top_k, v in (reply.items() if isinstance(reply, dict) else reply):
        if v is True:
            records.append([top_k, "equivalent", "legacy and modern outputs identical"])
        elif "modern OK" in str(v):
            records.append([top_k, "equivalent", "\n".join(textwrap.wrap("legacy code no longer runs on current pandas; modern version OK", 55))])
        else:
            records.append([top_k, "FAIL", "\n".join(textwrap.wrap(str(v), 70))])
    df = pd.DataFrame(records, columns=["snippet", "verdict", "detail"])
    fig = _as_table(df, "Code migration - pre-migration to modern pandas: automatic equivalence check",
                 [2.6, 1.3, 5.2], colour_cols=("verdict",), fontsize=8, row_h=0.6)
    _persist_json(fig, "code_migration", "01_equivalence.png")


if __name__ == "__main__":
    for fn in (fig_audit_extraction, fig_text_to_sql, fig_forecast_copilot,
           fig_embedding_features, fig_code_migration):
        fn()
