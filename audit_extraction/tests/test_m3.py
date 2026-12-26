"""Audit Extraction workspace module: test_m3.

Tests for AUDIT_ROOT extraction logic that need without network calls:

PDF generation, ground-truth consistency, field comparison, abstention semantics.

Uses only generated TelcoNova sample data."""
# Portfolio code: audit_extraction/tests/test_m3.py
import json
import pathlib
import pytest
from audit_extraction.src.eval_fields import field_equal
from audit_extraction.src.extract import Invoice, WorkOrder, Expense, _extract_json

AUDIT_ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def corpus():
    from audit_extraction.src.make_pdfs import generate
    if not (AUDIT_ROOT / "data" / "pdfs").exists():
        generate()


def test_pdf_and_truth_exist_for_every_doc():
    pdfs = {p.stem for p in (AUDIT_ROOT / "data" / "pdfs").glob("*.pdf")}
    truths = {p.stem for p in (AUDIT_ROOT / "data" / "truth").glob("*.json")}
    assert pdfs == truths and len(pdfs) == 18


def test_truth_invoice_totals_consistent():
    for fpath in (AUDIT_ROOT / "data" / "truth").glob("INV_*.json"):
        stamp = json.loads(fpath.read_text(encoding="utf-8"))
        txt = sum(i["unit_price"] * i["quantity"] for i in stamp["line_items"])
        assert abs(txt - stamp["total_excl_vat"]) < 0.011
        assert abs(stamp["total_excl_vat"] * 1.2 - stamp["grand_total"]) < 0.05


def test_pdf_text_contains_ground_truth_id():
    from audit_extraction.src.extract import pdf_text
    tick = json.loads((AUDIT_ROOT / "data" / "truth" / "INV_00.json").read_text(encoding="utf-8"))
    body = pdf_text(AUDIT_ROOT / "data" / "pdfs" / "INV_00.pdf")
    assert tick["invoice_number"] in body


def test_field_equal_numeric_tolerance():
    assert field_equal(2794.92, 2794.921)
    assert not field_equal(2794.92, 2795.92)


def test_field_equal_string_normalizes():
    assert field_equal("  FiberWorks  LTD ", "fiberworks ltd")


def test_field_equal_line_items_as_sets():
    predicted = [dict(description="FTTH drop cable 200m", quantity=35, unit_price=48.5)]
    truth = [dict(description="ftth drop cable 200m", quantity=35, unit_price=48.5)]
    assert field_equal(predicted, truth)


def test_pydantic_allows_none_fields():
    inv = Invoice()  # everything optional -> abstention is representable
    assert inv.invoice_number is None and inv.grand_total is None


def test_schemas_registered():
    from audit_extraction.src.extract import SCHEMAS
    assert set(SCHEMAS) == {"invoice", "workorder", "expense"}


def test_extract_json_strict():
    assert _extract_json('{"a": 1}')["a"] == 1
    with pytest.raises(ValueError):
        _extract_json("nope")
