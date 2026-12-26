"""Embedding Features workspace module: make_churn.

Fictitious churn dataset with free-text complaint tickets (Tier C).

Each customer: numeric features (tenure, monthly charge, support tickets) +
one complaint ticket whose text sentiment is correlated with churn beyond what
the numeric features explain. That correlation is the experiment: does adding
MiniLM embeddings of the ticket improve a churn model over numerics alone?
This is the "LLM/embedding features" pattern (ablation-tested, leakage-aware).

All data in this workspace is fictitious TelcoNova data."""
# Applied AI Portfolio | embedding_features | make_churn (synthetic TelcoNova data)
import csv
import pathlib
import random

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"

POS = ["Really appreciate the quick fix and the follow-up call, very professional team.",
       "Great service overall, the new fiber line is stable and fast, happy customer.",
       "Support was patient and solved my routing issue in one visit. Thank you!",
       "Billing was corrected immediately and they added a credit without asking."]
NEG = ["Third outage this month, support keeps passing me between teams. Unacceptable.",
       "Charged twice this cycle and the refund took six weeks. Furious with this provider.",
       "Engineer cancelled twice, no apology, no reschedule option. Switching providers.",
       "Slow as usual during evenings and the contract lock-in is a scam."]
MID = ["Service is fine, nothing special. No major issues lately.",
       "Average experience, one minor billing question resolved normally.",
       "Installation took longer than planned but works now."]


def build(seed=13, n=400):
    gen = random.Random(seed)
    DATA.mkdir(parents=True, exist_ok=True)
    records = []
    for idx in range(n):
        tenure = gen.randint(1, 60)
        charge = round(gen.uniform(20, 120), 2)
        tickets = gen.randint(0, 8)
        # churn logit: numerics + a hidden sentiment effect the numerics don't capture
        sentiment = gen.choice([-1, -1, 0, 1, 1])  # slightly skewed negative
        logit = (-0.04 * tenure + 0.02 * charge + 0.35 * tickets
                 - 0.9 * sentiment - 2.2)
        churn = 1 / (1 + pow(2.718281828, -logit)) > gen.random()
        pool = NEG if sentiment < 0 else (MID if sentiment == 0 else POS)
        records.append(dict(customer_id=f"C{idx:04d}", tenure_months=tenure,
                         monthly_charge=charge, support_tickets=tickets,
                         churned=int(churn), ticket=gen.choice(pool)))
    fpath = DATA / "churn_tickets.csv"
    with fpath.open("w", newline="", encoding="utf-8") as handle:
        width_v = csv.DictWriter(handle, fieldnames=list(records[0]))
        width_v.writeheader()
        width_v.writerows(records)
    print(f"wrote {len(records)} customers to {fpath}")


if __name__ == "__main__":
    build()
