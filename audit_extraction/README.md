# 📑 Audit Intelligence — Structured Extraction from Audit PDFs

Turns messy audit documents (supplier invoices, field work orders, expense
claims) into **Pydantic-validated JSON** with a document router and explicit
**abstention**, then measures extraction quality at the **field level**,
separating misses from hallucinations.

> ⚠️ All 18 PDFs are generated (`src/make_pdfs.py`) — fictive suppliers,
> fictive work orders. The design mirrors real telecom audit workflows.

## Architecture

```
PDF ──pypdf──► text ──router (LLM classify)──► schema (invoice|workorder|expense)
                    └─► LLM strict-JSON extraction ─► Pydantic validation
                              │ invalid? one repair round-trip
                              ▼
                    field-level eval vs ground truth:
                    exact / missed / abstain_ok / HALLUCINATED
```

## Design decisions

1. **Three layouts on purpose** — extraction must not depend on one template;
   the router classifies before extraction (review routing).
2. **Abstention over guessing** — every schema field is `Optional`; the prompt
   forbids invention; unparseable output gets exactly one repair attempt, then
   the document is flagged, not guessed.
3. **Hallucination rate as a first-class metric** — for an audit workflow,
   90% accuracy with 8% hallucinated fields is worse than 85% with 0%:
   a missed field gets caught by a human, a plausible wrong invoice number
   does not. `eval_fields.py` reports both.
4. **Ground truth generated before the PDF** — truth JSON is written first,
   the extractor never sees it; totals are cross-checked in tests.

## Usage

```bash
python -m audit_extraction.src.make_pdfs          # generate corpus (no API)
python -m audit_extraction.src.eval_fields        # extract + field eval (API)
pytest audit_extraction/tests -q                  # 9 tests, no API
```

## Results

**Status: verified (9 unit tests + field-level evaluation on 18 synthetic PDFs).**

- `pytest audit_extraction/tests -q` -> **9 passed** (corpus integrity, truth
  consistency, field comparison, abstention semantics — no API needed).
- Field eval (`results/field_eval.csv`, `python -m audit_extraction.src.eval_fields`),
  156 fields:
  - **field accuracy 0.923** (144 of 156 fields exactly right)
  - 7 further fields correctly left null (the document has no value): abstentions
  - **hallucination rate 0.000** (no wrong value among the 149 answered fields)
  - missed (abstained when a value existed) 0.034 (5 fields)
  - exact-match accuracy by type: invoices 1.000, expense claims 0.905, work orders 0.852
- Small sample (18 documents), single free-tier model, synthetic layouts:
  read these as POC numbers, not a production benchmark.

## CV description

> **Audit document intelligence (POC)** — Multi-layout PDF extraction pipeline
> for telecom audit documents: LLM document routing, strict JSON extraction
> with Pydantic validation and one repair round-trip, explicit abstention
> instead of guessing, and field-level evaluation separating misses from
> hallucinations on a synthetic corpus with generated ground truth.
> Keywords: structured extraction, Pydantic, JSON schema, prompt engineering,
> abstention, document AI, field-level evaluation.

## Screenshot

![Field-level evaluation on 18 synthetic PDFs](screenshots/01_field_eval.png)

