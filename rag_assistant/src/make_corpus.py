# Applied AI Portfolio | rag_assistant | make_corpus (synthetic TelcoNova data)

import pandas as pd
import pathlib
from rag_assistant.src.world import SEGMENTS, FACT_DOCS

RAG_ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = RAG_ROOT / "data" / "corpus"
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def month_name(ym: str) -> str:
    y_val, match_obj = ym.split("-")
    return f"{MONTHS[int(match_obj) - 1]} {y_val}"


def write(doc_id, title, date, typ, body):
    (OUT / f"{doc_id}.md").write_text(
        f"doc_id: {doc_id}\ntitle: {title}\ndate: {date}\ntype: {typ}\n\n{body}\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.md"):
        old.unlink()
    for doc in FACT_DOCS:
        write(doc["id"], doc["title"], doc["date"], doc["type"], doc["text"])

    monthly = pd.read_csv(RAG_ROOT / "data" / "facts_monthly.csv")
    for ym, graph_obj in monthly.groupby("month"):
        body = [f"## Summary\nMonthly B2B retention report for {month_name(ym)}. "
                f"Total accounts at start of month: {int(graph_obj.accounts_start.sum())}.\n"]
        for _, got in graph_obj.iterrows():
            body.append(
                f"## {SEGMENTS[got.segment]['label']}\n"
                f"- Accounts at start of month: {got.accounts_start}\n"
                f"- Logo churn rate: {got.logo_churn_pct}%\n"
                f"- Revenue churn rate: {got.revenue_churn_pct}%\n"
                f"- Service availability: {got.sla_availability_pct}%\n"
                f"- Mean time to repair (MTTR): {got.mttr_hours} hours\n"
                f"- Top churn reason: {got.top_churn_reason}\n")
        write(f"RPT-{ym}", f"Monthly B2B Retention Report - {month_name(ym)}", f"{ym}-28",
              "monthly_report", "\n".join(body))

    camps = pd.read_csv(RAG_ROOT / "data" / "facts_campaigns.csv")
    for _, cell in camps.iterrows():
        seg = SEGMENTS[cell.segment]["label"]
        body = (
            f"## Objective\nReduce churn in the {seg} segment starting {month_name(cell.start_month)}. "
            f"Target: {cell.target_accounts} accounts flagged at risk.\n\n"
            f"## Offer\nOffer: {cell.offer}. Discount: {cell.discount_pct}%.\n\n"
            f"## Results\nSave rate in the treated group: {cell.save_rate_treated * 100:.1f}%. "
            f"Save rate in the control group: {cell.save_rate_control * 100:.1f}%. "
            f"Uplift: {cell.uplift_pp} percentage points. Total cost: {cell.cost_keur} kEUR.\n\n"
            f"## Lessons\nCampaigns work best when the first contact happens inside the renewal window "
            f"and respects the contact frequency policy.")
        write(cell.campaign_id, f"Retention Campaign Post-mortem {cell.campaign_id}: {cell.offer}",
              f"{cell.start_month}-01", "campaign_postmortem", body)


if __name__ == "__main__":
    main()
