# Applied AI Portfolio | rag_assistant | make_golden (synthetic TelcoNova data)

import json
import pathlib
import random
import pandas as pd
from rag_assistant.src.world import SEGMENTS, METRICS, FACT_DOCS, UNANSWERABLE
from rag_assistant.src.make_corpus import month_name

RAG_ROOT = pathlib.Path(__file__).resolve().parents[1]


def main():
    rnd = random.Random(42)
    monthly = pd.read_csv(RAG_ROOT / "data" / "facts_monthly.csv")
    camps = pd.read_csv(RAG_ROOT / "data" / "facts_campaigns.csv")
    questions, seen = [], set()

    def add(q):
        if q["question"] not in seen:
            seen.add(q["question"])
            questions.append(q)

    # 1) numeric from monthly reports (25 attempts, duplicates skipped)
    for _ in range(25):
        got = monthly.iloc[rnd.randrange(len(monthly))]
        metric = rnd.choice(list(METRICS))
        add(dict(type="numeric",
                 question=f"What was the {METRICS[metric]} for {SEGMENTS[got.segment]['label']} accounts in {month_name(got.month)}?",
                 expected_number=float(got[metric]), source_doc_ids=[f"RPT-{got.month}"]))

    # 2) definitions, policies, segments, products
    for doc in FACT_DOCS:
        for ask, kws in doc["qa"]:
            add(dict(type="factual", question=ask, expected_keywords=kws, source_doc_ids=[doc["id"]]))

    # 3) campaign facts (10)
    for idx in range(10):
        cell = camps.iloc[idx]
        if idx % 2 == 0:
            add(dict(type="campaign", question=f"What offer was used in campaign {cell.campaign_id}?",
                     expected_keywords=[cell.offer], source_doc_ids=[cell.campaign_id]))
        else:
            add(dict(type="campaign",
                     question=f"What uplift in percentage points did campaign {cell.campaign_id} achieve?",
                     expected_number=float(cell.uplift_pp), source_doc_ids=[cell.campaign_id]))

    # 4) multi-document: campaign start month -> monthly report (8)
    for idx in range(8):
        cell = camps.iloc[idx + 2]
        got = monthly[(monthly.month == cell.start_month) & (monthly.segment == cell.segment)].iloc[0]
        add(dict(type="multi_doc",
                 question=f"What was the logo churn rate for {SEGMENTS[cell.segment]['label']} accounts in the month campaign {cell.campaign_id} started?",
                 expected_number=float(got.logo_churn_pct), source_doc_ids=[cell.campaign_id, f"RPT-{cell.start_month}"]))

    # 5) unanswerable (7)
    for ask in UNANSWERABLE:
        add(dict(type="unanswerable", question=ask, source_doc_ids=[]))

    # ids and dev/test split (about 1/3 dev, stratified by type)
    counters = {}
    for cnt, ask in enumerate(questions, 1):
        ask["id"] = f"Q{cnt:03d}"
        top_k = counters.get(ask["type"], 0)
        ask["split"] = "dev" if top_k % 3 == 0 else "test"
        counters[ask["type"]] = top_k + 1
    (RAG_ROOT / "data" / "golden_qa.jsonl").write_text(
        "\n".join(json.dumps(q) for q in questions) + "\n", encoding="utf-8")
    print(len(questions), counters)


if __name__ == "__main__":
    main()
