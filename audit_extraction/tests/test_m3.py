# Portfolio: applied AI project module
"""Tests for M3 extraction logic that need no API calls:
PDF generation, ground-truth consistency, field comparison, abstention semantics.
"""
import json, pathlib
import pytest
from audit_extraction.src.eval_fields import field_equal
from audit_extraction.src.extract import Invoice, WorkOrder, Expense, _extract_json

M3 = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def corpus():
    from audit_extraction.src.make_pdfs import generate
    if not (M3 / "data" / "pdfs").exists():
        generate()


def test_pdf_and_truth_exist_for_every_doc():
    pdfs = {p.stem for p in (M3 / "data" / "pdfs").glob("*.pdf")}
    truths = {p.stem for p in (M3 / "data" / "truth").glob("*.json")}
    assert pdfs == truths and len(pdfs) == 18


def test_truth_invoice_totals_consistent():
    for p in (M3 / "data" / "truth").glob("INV_*.json"):
        t = json.loads(p.read_text(encoding="utf-8"))
        s = sum(i["unit_price"] * i["quantity"] for i in t["line_items"])
        assert abs(s - t["total_excl_vat"]) < 0.011
        assert abs(t["total_excl_vat"] * 1.2 - t["grand_total"]) < 0.05


def test_pdf_text_contains_ground_truth_id():
    from audit_extraction.src.extract import pdf_text
    t = json.loads((M3 / "data" / "truth" / "INV_00.json").read_text(encoding="utf-8"))
    text = pdf_text(M3 / "data" / "pdfs" / "INV_00.pdf")
    assert t["invoice_number"] in text


def test_field_equal_numeric_tolerance():
    assert field_equal(2794.92, 2794.921)
    assert not field_equal(2794.92, 2795.92)


def test_field_equal_string_normalizes():
    assert field_equal("  FiberWorks  LTD ", "fiberworks ltd")


def test_field_equal_line_items_as_sets():
    pred = [dict(description="FTTH drop cable 200m", quantity=35, unit_price=48.5)]
    truth = [dict(description="ftth drop cable 200m", quantity=35, unit_price=48.5)]
    assert field_equal(pred, truth)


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
