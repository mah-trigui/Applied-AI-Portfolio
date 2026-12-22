# Portfolio: applied AI project module
import json, random, pathlib
import pandas as pd
from p1_rag_assistant.src.world import SEGMENTS, METRICS, FACT_DOCS, UNANSWERABLE
from p1_rag_assistant.src.make_corpus import month_name

P1 = pathlib.Path(__file__).resolve().parents[1]


def main():
    rnd = random.Random(42)
    monthly = pd.read_csv(P1 / "data" / "facts_monthly.csv")
    camps = pd.read_csv(P1 / "data" / "facts_campaigns.csv")
    qs, seen = [], set()

    def add(q):
        if q["question"] not in seen:
            seen.add(q["question"])
            qs.append(q)

    # 1) numeric from monthly reports (25 attempts, duplicates skipped)
    for _ in range(25):
        r = monthly.iloc[rnd.randrange(len(monthly))]
        metric = rnd.choice(list(METRICS))
        add(dict(type="numeric",
                 question=f"What was the {METRICS[metric]} for {SEGMENTS[r.segment]['label']} accounts in {month_name(r.month)}?",
                 expected_number=float(r[metric]), source_doc_ids=[f"RPT-{r.month}"]))

    # 2) definitions, policies, segments, products
    for d in FACT_DOCS:
        for q, kws in d["qa"]:
            add(dict(type="factual", question=q, expected_keywords=kws, source_doc_ids=[d["id"]]))

    # 3) campaign facts (10)
    for i in range(10):
        c = camps.iloc[i]
        if i % 2 == 0:
            add(dict(type="campaign", question=f"What offer was used in campaign {c.campaign_id}?",
                     expected_keywords=[c.offer], source_doc_ids=[c.campaign_id]))
        else:
            add(dict(type="campaign",
                     question=f"What uplift in percentage points did campaign {c.campaign_id} achieve?",
                     expected_number=float(c.uplift_pp), source_doc_ids=[c.campaign_id]))

    # 4) multi-document: campaign start month -> monthly report (8)
    for i in range(8):
        c = camps.iloc[i + 2]
        r = monthly[(monthly.month == c.start_month) & (monthly.segment == c.segment)].iloc[0]
        add(dict(type="multi_doc",
                 question=f"What was the logo churn rate for {SEGMENTS[c.segment]['label']} accounts in the month campaign {c.campaign_id} started?",
                 expected_number=float(r.logo_churn_pct), source_doc_ids=[c.campaign_id, f"RPT-{c.start_month}"]))

    # 5) unanswerable (7)
    for q in UNANSWERABLE:
        add(dict(type="unanswerable", question=q, source_doc_ids=[]))

    # ids and dev/test split (about 1/3 dev, stratified by type)
    counters = {}
    for n, q in enumerate(qs, 1):
        q["id"] = f"Q{n:03d}"
        k = counters.get(q["type"], 0)
        q["split"] = "dev" if k % 3 == 0 else "test"
        counters[q["type"]] = k + 1
    (P1 / "data" / "golden_qa.jsonl").write_text(
        "\n".join(json.dumps(q) for q in qs) + "\n", encoding="utf-8")
    print(len(qs), counters)


if __name__ == "__main__":
    main()
