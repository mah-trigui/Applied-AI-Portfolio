# Portfolio: applied AI project module
import pandas as pd, pathlib
from p1_rag_assistant.src.world import SEGMENTS, FACT_DOCS

P1 = pathlib.Path(__file__).resolve().parents[1]
OUT = P1 / "data" / "corpus"
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def month_name(ym: str) -> str:
    y, m = ym.split("-")
    return f"{MONTHS[int(m) - 1]} {y}"


def write(doc_id, title, date, typ, body):
    (OUT / f"{doc_id}.md").write_text(
        f"doc_id: {doc_id}\ntitle: {title}\ndate: {date}\ntype: {typ}\n\n{body}\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.md"):
        old.unlink()
    for d in FACT_DOCS:
        write(d["id"], d["title"], d["date"], d["type"], d["text"])

    monthly = pd.read_csv(P1 / "data" / "facts_monthly.csv")
    for ym, g in monthly.groupby("month"):
        body = [f"## Summary\nMonthly B2B retention report for {month_name(ym)}. "
                f"Total accounts at start of month: {int(g.accounts_start.sum())}.\n"]
        for _, r in g.iterrows():
            body.append(
                f"## {SEGMENTS[r.segment]['label']}\n"
                f"- Accounts at start of month: {r.accounts_start}\n"
                f"- Logo churn rate: {r.logo_churn_pct}%\n"
                f"- Revenue churn rate: {r.revenue_churn_pct}%\n"
                f"- Service availability: {r.sla_availability_pct}%\n"
                f"- Mean time to repair (MTTR): {r.mttr_hours} hours\n"
                f"- Top churn reason: {r.top_churn_reason}\n")
        write(f"RPT-{ym}", f"Monthly B2B Retention Report - {month_name(ym)}", f"{ym}-28",
              "monthly_report", "\n".join(body))

    camps = pd.read_csv(P1 / "data" / "facts_campaigns.csv")
    for _, c in camps.iterrows():
        seg = SEGMENTS[c.segment]["label"]
        body = (
            f"## Objective\nReduce churn in the {seg} segment starting {month_name(c.start_month)}. "
            f"Target: {c.target_accounts} accounts flagged at risk.\n\n"
            f"## Offer\nOffer: {c.offer}. Discount: {c.discount_pct}%.\n\n"
            f"## Results\nSave rate in the treated group: {c.save_rate_treated * 100:.1f}%. "
            f"Save rate in the control group: {c.save_rate_control * 100:.1f}%. "
            f"Uplift: {c.uplift_pp} percentage points. Total cost: {c.cost_keur} kEUR.\n\n"
            f"## Lessons\nCampaigns work best when the first contact happens inside the renewal window "
            f"and respects the contact frequency policy.")
        write(c.campaign_id, f"Retention Campaign Post-mortem {c.campaign_id}: {c.offer}",
              f"{c.start_month}-01", "campaign_postmortem", body)


if __name__ == "__main__":
    main()
