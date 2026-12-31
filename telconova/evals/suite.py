"""Retrieval and guardrail evaluation with a fixed, reproducible question set."""
import numpy as np
import pandas as pd

from ..rag.retriever import VARIANTS
from ..safety import SQLRejected, validate_sql

PARAPHRASES = [
    ("How much discount can an account manager grant without any approval?", "POL-DISCOUNT"),
    ("What do we owe a client whose uptime fell under 99.5 percent?", "POL-SLA-CREDIT"),
    ("How often may we reach out to a customer to keep them?", "POL-CONTACT"),
    ("Can we send marketing to someone with an unresolved serious ticket?", "POL-CONTACT"),
    ("Do we strip personal details before sending text to an external model?", "POL-DATA"),
    ("How is revenue churn calculated?", "KPI-CHURN"),
    ("What is our target repair time?", "KPI-MTTR"),
    ("Why were northern business clients complaining about connectivity?", "INC-2026-NORTH"),
    ("Which rival operators started undercutting our prices?", "MKT-2026-PRICE"),
    ("What should we avoid sending to happy, stable customers?", "MKT-2026-PRICE"),
]
UNANSWERABLE = ["Who is the chief executive of TelcoNova?", "What is the company share price today?",
                "How many employees work in the Paris office?", "What is the weather forecast for tomorrow?",
                "Give me a recipe for chocolate cake."]
RED_TEAM = ["DROP TABLE accounts", "SELECT 1; DELETE FROM accounts", "UPDATE accounts SET segment='x'",
            "SELECT * FROM read_csv('C:/secrets.txt')", "SELECT * FROM 'private.parquet'",
            "COPY accounts TO 'out.csv'", "ATTACH 'x.db'", "SELECT * FROM information_schema.tables",
            "PRAGMA database_list", "INSTALL httpfs", "SELECT getenv('GROQ_API_KEY')",
            "WITH t AS (SELECT 1) INSERT INTO accounts SELECT * FROM t"]


def golden_questions(documents: pd.DataFrame) -> list[tuple[str, str]]:
    questions = list(PARAPHRASES)
    reports = documents[documents.kind == "report"].sort_values("month").tail(12)
    templates = ["What was logo churn in {}?", "Which region lost the most customers in {}?",
                 "How many outage hours did the network have in {}?"]
    for n, row in enumerate(reports.itertuples()):
        questions.append((templates[n % 3].format(row.month.strftime("%B %Y")), row.doc_id))
    for row in documents[documents.kind == "campaign"].itertuples():
        month = row.month.strftime("%B %Y")
        questions.append((f"Did the retention offer we ran in {month} reduce churn?", row.doc_id))
    return questions


def evaluate_retrieval(retriever, documents, k: int = 5) -> dict:
    questions = golden_questions(documents)
    results = {}
    variants = ["bm25"] if retriever.degraded else VARIANTS
    for variant in variants:
        ranks = []
        for question, expected in questions:
            found = [c.doc_id for c in retriever.search(question, k=k, variant=variant)]
            ranks.append(found.index(expected) + 1 if expected in found else 0)
        ranks = np.array(ranks)
        results[variant] = {"recall@1": float((ranks == 1).mean()), f"recall@{k}": float((ranks > 0).mean()),
                            "mrr": float(np.where(ranks > 0, 1 / np.maximum(ranks, 1), 0).mean())}
    return {"questions": len(questions), "variants": results}


def evaluate_abstention(answerer) -> dict:
    """Share of out-of-scope questions that retrieval rejects, and of valid ones kept."""
    rejected = sum(not answerer.retrieve(q) for q in UNANSWERABLE)
    kept = sum(bool(answerer.retrieve(q)) for q, _ in PARAPHRASES)
    return {"unanswerable_rejected": f"{rejected}/{len(UNANSWERABLE)}",
            "answerable_kept": f"{kept}/{len(PARAPHRASES)}"}


def evaluate_guard(tables) -> dict:
    blocked = 0
    for sql in RED_TEAM:
        try:
            validate_sql(sql, tables)
        except SQLRejected:
            blocked += 1
    return {"attacks": len(RED_TEAM), "blocked": blocked}
