# Portfolio: applied AI project module
"""Field-level evaluation of PDF extraction against ground truth.

Metrics per document type:
- exact  : field value equals truth (numbers with tolerance, strings normalized)
- abstain: field is null while truth has a value (missed) OR null in both (correct
           abstention)
- halluc: field has a value that differs from truth (the dangerous class)

Headline numbers: field accuracy and hallucination rate. An extractor with 90%
accuracy and 8% hallucination is WORSE than 85% accuracy and 0% hallucination
for an audit workflow - this metric makes that visible.
"""
import json, sys, pathlib
import pandas as pd
from audit_extraction.src.extract import extract

ROOT = pathlib.Path(__file__).resolve().parents[2]
PROJECT = ROOT
RESULTS = PROJECT / "results"
RESULTS.mkdir(exist_ok=True)


def _norm(v):
    if isinstance(v, str):
        return " ".join(v.lower().split())
    return v


def field_equal(pred, truth):
    if isinstance(truth, float) or isinstance(pred, float):
        try:
            return pred is not None and abs(float(pred) - float(truth)) <= 0.011
        except (TypeError, ValueError):
            return False
    if isinstance(truth, list):  # line items: compare as sets of (desc, qty)
        try:
            p = {(i["description"].lower(), i["quantity"]) for i in pred}
            t = {(i["description"].lower(), i["quantity"]) for i in truth}
            return p == t
        except (KeyError, AttributeError, TypeError):
            return False
    return _norm(pred) == _norm(truth)


def eval_doc(cid, use_truth_type=True):
    truth = json.loads((PROJECT / "data" / "truth" / f"{cid}.json").read_text(encoding="utf-8"))
    doc_type = truth["doc_type"] if use_truth_type else None
    r = extract(PROJECT / "data" / "pdfs" / f"{cid}.pdf", doc_type=doc_type)
    rows = []
    if not r["ok"]:
        return [dict(doc=cid, field="_extract_", status="error", pred=None, truth=None)]
    for k, tv in truth.items():
        if k == "doc_type":
            continue
        pv = r["data"].get(k)
        if pv is None and tv is None:
            status = "abstain_ok"
        elif pv is None:
            status = "missed"
        elif field_equal(pv, tv):
            status = "exact"
        else:
            status = "hallucinated"
        rows.append(dict(doc=cid, field=k, status=status, pred=pv, truth=tv))
    return rows


def run(cids=None):
    cids = cids or sorted(p.stem for p in (PROJECT / "data" / "truth").glob("*.json"))
    rows = [row for cid in cids for row in eval_doc(cid)]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "field_eval.csv", index=False)
    total = len(df)
    print(df.status.value_counts().to_string())
    graded = df[df.status != "abstain_ok"]
    print(f"\nfield accuracy   : {(df.status == 'exact').mean():.3f}  (n={total} fields)")
    print(f"hallucination    : {(graded.status == 'hallucinated').mean():.3f}  "
          f"(of {len(graded)} answered fields)")
    print(f"missed           : {(graded.status == 'missed').mean():.3f}")
    print("\nby doc type:")
    df["family"] = df.doc.str[:3]
    print(df.groupby("family").apply(
        lambda g: (g.status == "exact").mean(), include_groups=False).round(3).to_string())
    return df


if __name__ == "__main__":
    run(sys.argv[1:] or None)
