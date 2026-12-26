"""Part of the Applied AI Portfolio (audit extraction / make_pdfs).

Create fictitious audit PDFs with reference labels (Tier C - fully fictive).

Three document families, three layouts, on purpose: extraction must not depend
on one template. Reference labels is written to data/truth/{id}.json BEFORE the PDF
exists - the extractor never sees it.

Families:
- invoice      : supplier invoices (fiber equipment / civil works)
- workorder    : field deployment completion reports
- expense      : subcontractor expense claims (the messy one)

Uses only generated TelcoNova sample data."""
# Applied AI Portfolio | audit_extraction | make_pdfs (synthetic TelcoNova data)
import json
import pathlib
import random
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
PDF_DIR = DATA / "pdfs"
TRUTH_DIR = DATA / "truth"

SUPPLIERS = ["FiberWorks Ltd", "NorthWind Civils SA", "OptiLink Systems GmbH",
             "Meridian SpA", "Atlas Trenching BV", "CablePro Iberia SL"]
TECHS = ["J. Mornar", "S. Bello", "K. Nielsen", "A. Duarte", "M. Kova", "R. Fischer"]
ITEMS = [("FTTH drop cable 200m", 48.5), ("Splice closure 24F", 22.0),
         ("ONT terminal", 61.75), ("Microduct 10/8mm 500m", 210.0),
         ("Street cabinet 12U", 340.0), ("Trenching per meter", 14.9)]
REGIONS = ["North", "South", "East", "West", "Metro-Central"]


def _format_euros(rng, lo, hi):
    return round(rng.uniform(lo, hi), 2)


def make_invoice(cid, rng):
    text_lines = [(rng.choice(ITEMS), rng.randint(1, 40)) for _ in range(rng.randint(2, 4))]
    seen, uniq = set(), []
    for it, ask in text_lines:
        if it[0] not in seen:
            seen.add(it[0])
            uniq.append((it, ask))
    text_lines = uniq
    total = round(sum(it[1] * q for it, q in text_lines), 2)
    vat = round(total * 0.20, 2)
    due_days = rng.choice([15, 30, 45, 60])
    inv_no = f"INV-2025-{rng.randint(1000, 9999)}"
    date = f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    supplier = rng.choice(SUPPLIERS)
    po = f"PO-{rng.randint(100, 999)}"

    cell = canvas.Canvas(str(PDF_DIR / f"{cid}.pdf"), pagesize=A4)
    width_v = A4[0]
    cell.setFont("Helvetica-Bold", 16)
    cell.drawString(20 * mm, 280 * mm, supplier)
    cell.setFont("Helvetica", 10)
    cell.drawString(20 * mm, 273 * mm, "VAT ID: FR " + str(rng.randint(10, 99)) + " " + str(rng.randint(100000000, 999999999)))
    cell.setFont("Helvetica-Bold", 13)
    cell.drawString(width_v - 70 * mm, 280 * mm, "INVOICE")
    cell.setFont("Helvetica", 10)
    cell.drawString(width_v - 70 * mm, 274 * mm, f"No {inv_no}")
    cell.drawString(width_v - 70 * mm, 269 * mm, f"Date: {date}")
    y_val = 250 * mm
    cell.setFont("Helvetica-Bold", 10)
    cell.drawString(20 * mm, y_val, "Bill to: TelcoNova Operations")
    y_val -= 8 * mm
    cell.setFont("Helvetica", 10)
    cell.drawString(20 * mm, y_val, f"PO reference: {po}")
    y_val -= 15 * mm
    cell.setFont("Helvetica-Bold", 10)
    cell.drawString(20 * mm, y_val, "Item")
    cell.drawString(120 * mm, y_val, "Qty")
    cell.drawString(150 * mm, y_val, "Unit price")
    cell.drawString(180 * mm, y_val, "Amount")
    y_val -= 6 * mm
    cell.setFont("Helvetica", 10)
    for (label, price), qty in text_lines:
        cell.drawString(20 * mm, y_val, label)
        cell.drawString(120 * mm, y_val, str(qty))
        cell.drawString(150 * mm, y_val, f"{price:.2f}")
        cell.drawString(180 * mm, y_val, f"{price * qty:.2f}")
        y_val -= 6 * mm
    y_val -= 8 * mm
    cell.setFont("Helvetica-Bold", 10)
    cell.drawString(150 * mm, y_val, f"Total: {total:.2f}")
    y_val -= 6 * mm
    cell.drawString(150 * mm, y_val, f"VAT 20%: {vat:.2f}")
    y_val -= 6 * mm
    cell.drawString(150 * mm, y_val, f"Grand total: {total + vat:.2f} EUR")
    y_val -= 10 * mm
    cell.setFont("Helvetica", 9)
    cell.drawString(20 * mm, y_val, f"Payment terms: net {due_days} days")
    cell.showPage()
    cell.save()
    return dict(doc_type="invoice", invoice_number=inv_no, date=date, supplier=supplier,
                po_number=po, line_items=[dict(description=n, quantity=q, unit_price=p)
                                          for (n, p), q in text_lines],
                total_excl_vat=total, vat=vat, grand_total=round(total + vat, 2),
                payment_terms_days=due_days, currency="EUR")


def make_workorder(cid, rng):
    wo = f"WO-25-{rng.randint(10000, 99999)}"
    date = f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    tech = rng.choice(TECHS)
    region = rng.choice(REGIONS)
    homes = rng.randint(12, 240)
    passed = homes - rng.randint(0, 6)
    hours = round(rng.uniform(3.0, 11.5), 1)
    status = rng.choice(["completed", "completed", "completed", "partial"])
    issues = rng.choice([None, None, "Access denied to one building",
                         "Damaged duct section replaced", "Awaiting permit for last span"])
    chunk = canvas.Canvas(str(PDF_DIR / f"{cid}.pdf"), pagesize=A4)
    chunk.setFont("Helvetica-Bold", 15)
    chunk.drawString(20 * mm, 280 * mm, "Field Deployment Completion Report")
    chunk.setFont("Helvetica", 10)
    chunk.drawString(20 * mm, 272 * mm, f"Work order: {wo}")
    chunk.drawString(20 * mm, 267 * mm, f"Date: {date}")
    chunk.drawString(20 * mm, 262 * mm, f"Technician: {tech}")
    chunk.drawString(20 * mm, 257 * mm, f"Region: {region}")
    chunk.drawString(20 * mm, 252 * mm, f"Status: {status}")
    chunk.setFont("Helvetica-Bold", 11)
    chunk.drawString(20 * mm, 240 * mm, "Results")
    chunk.setFont("Helvetica", 10)
    chunk.drawString(20 * mm, 233 * mm, f"Homes passed: {passed} / {homes}")
    chunk.drawString(20 * mm, 228 * mm, f"Labour hours: {hours}")
    if issues:
        chunk.drawString(20 * mm, 220 * mm, f"Issues: {issues}")
    chunk.showPage()
    chunk.save()
    return dict(doc_type="workorder", work_order=wo, date=date, technician=tech,
                region=region, status=status, homes_planned=homes, homes_passed=passed,
                labour_hours=hours, issues=issues)


def make_expense(cid, rng):
    ref = f"EXP-{rng.randint(1000, 9999)}"
    date = f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    tech = rng.choice(TECHS)
    amount = _format_euros(rng, 25, 480)
    category = rng.choice(["fuel", "toll", "meals", "parking", "lodging"])
    approved = rng.choice([True, True, False])
    approver = rng.choice(SUPPLIERS) if not approved else None
    entry = canvas.Canvas(str(PDF_DIR / f"{cid}.pdf"), pagesize=A4)
    entry.setFont("Helvetica-Bold", 14)
    entry.drawString(20 * mm, 280 * mm, "Subcontractor Expense Claim")
    entry.setFont("Helvetica", 10)
    entry.drawString(20 * mm, 272 * mm, f"Claim ref: {ref}")
    entry.drawString(20 * mm, 267 * mm, f"Submitted by: {tech}")
    entry.drawString(20 * mm, 262 * mm, f"Date: {date}")
    entry.drawString(20 * mm, 257 * mm, f"Category: {category}")
    entry.setFont("Helvetica-Bold", 11)
    entry.drawString(20 * mm, 245 * mm, f"Amount claimed: {amount:.2f} EUR")
    entry.setFont("Helvetica", 10)
    entry.drawString(20 * mm, 238 * mm, f"Approved: {'yes' if approved else 'no - returned for missing receipt'}")
    if approver:
        entry.drawString(20 * mm, 233 * mm, f"Returned to: {approver}")
    entry.showPage()
    entry.save()
    return dict(doc_type="expense", claim_ref=ref, date=date, submitted_by=tech,
                category=category, amount=amount, approved=approved, returned_to=approver)


def generate(n_per_family=6, seed=7):
    gen = random.Random(seed)
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    TRUTH_DIR.mkdir(parents=True, exist_ok=True)
    makers = {"invoice": make_invoice, "workorder": make_workorder, "expense": make_expense}
    made = []
    for family, maker in makers.items():
        for idx in range(n_per_family):
            chunk_id = f"{family[:3].upper()}_{idx:02d}"
            truth = maker(chunk_id, gen)
            (TRUTH_DIR / f"{chunk_id}.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
            made.append(chunk_id)
    print(f"generated {len(made)} PDFs in {PDF_DIR}")
    return made


if __name__ == "__main__":
    generate()
