# Portfolio: applied AI project module
"""Structured extraction from audit PDFs: text -> validated JSON (Pydantic).

Pipeline: extract text with pypdf -> ask the LLM for schema-constrained JSON ->
parse and validate -> run one repair pass on validation failure -> if a field is
still missing/invalid, keep it as None (explicit abstention, no guessing).

The key rule is simple: for audit workflows, a missing value is safer than a
fabricated one.
"""
import json, pathlib, re
from typing import Optional
from pydantic import BaseModel, Field, ValidationError
from shared.llm_client import chat

SYSTEM = """You extract structured data from telecom infrastructure audit documents.
Rules:
1. Use ONLY information present in the document text. Never guess or compute values.
2. Every field you cannot find in the text must be null.
3. Numbers as written, dates as YYYY-MM-DD, amounts as plain numbers (no currency symbols).
4. Output ONLY a JSON object matching the requested schema, nothing else."""


class LineItem(BaseModel):
    description: Optional[str] = None
    quantity: Optional[int] = None
    unit_price: Optional[float] = None


class Invoice(BaseModel):
    invoice_number: Optional[str] = None
    date: Optional[str] = None
    supplier: Optional[str] = None
    po_number: Optional[str] = None
    line_items: list[LineItem] = Field(default_factory=list)
    total_excl_vat: Optional[float] = None
    vat: Optional[float] = None
    grand_total: Optional[float] = None
    payment_terms_days: Optional[int] = None
    currency: Optional[str] = None


class WorkOrder(BaseModel):
    work_order: Optional[str] = None
    date: Optional[str] = None
    technician: Optional[str] = None
    region: Optional[str] = None
    status: Optional[str] = None
    homes_planned: Optional[int] = None
    homes_passed: Optional[int] = None
    labour_hours: Optional[float] = None
    issues: Optional[str] = None


class Expense(BaseModel):
    claim_ref: Optional[str] = None
    date: Optional[str] = None
    submitted_by: Optional[str] = None
    category: Optional[str] = None
    amount: Optional[float] = None
    approved: Optional[bool] = None
    returned_to: Optional[str] = None


SCHEMAS = {"invoice": Invoice, "workorder": WorkOrder, "expense": Expense}


def pdf_text(path) -> str:
    from pypdf import PdfReader
    r = PdfReader(str(path))
    return "\n".join(p.extract_text() or "" for p in r.pages)


def _extract_json(text):
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError("no JSON object in model output")
    return json.loads(m.group(0))


def classify(text, model=None) -> str:
    """Route a document to its schema (the 'review routing' half of the project)."""
    msg = [{"role": "system", "content": "Classify the document. Reply with exactly one word: "
            "invoice, workorder, or expense."},
           {"role": "user", "content": text[:1500]}]
    out = chat(msg, model=model, temperature=0.0)["text"].strip().lower()
    return next((k for k in SCHEMAS if k in out), "invoice")


def extract(path, doc_type=None, model=None) -> dict:
    """Return {doc_type, data, ok, error, latency_s}. data values are None when absent."""
    import time
    t0 = time.time()
    text = pdf_text(path)
    doc_type = doc_type or classify(text, model=model)
    schema = SCHEMAS[doc_type]
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Schema:\n{json.dumps(schema.model_json_schema(), indent=1)}"
                                        f"\n\nDocument text:\n{text}"}]
    r = chat(msgs, model=model, temperature=0.0, json_mode=True)
    try:
        obj = _extract_json(r["text"])
        data = schema(**obj)
    except (ValueError, json.JSONDecodeError, ValidationError) as e:
        # one repair round-trip: send the error back, ask for corrected JSON
        repair = msgs + [{"role": "assistant", "content": r["text"]},
                         {"role": "user", "content": f"Invalid: {e}. Output corrected JSON only."}]
        r = chat(repair, model=model, temperature=0.0, json_mode=True)
        try:
            data = schema(**_extract_json(r["text"]))
        except Exception as e2:
            return dict(doc_type=doc_type, data=None, ok=False, error=str(e2),
                        latency_s=round(time.time() - t0, 2))
    return dict(doc_type=doc_type, data=data.model_dump(), ok=True, error=None,
                latency_s=round(time.time() - t0, 2))
