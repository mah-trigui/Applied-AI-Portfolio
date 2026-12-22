# Portfolio: applied AI project module
"""Generate synthetic audit PDFs with ground truth (Tier C - fully fictive).

Three document families, three layouts, on purpose: extraction must not depend
on one template. Ground truth is written to data/truth/{id}.json BEFORE the PDF
exists - the extractor never sees it.

Families:
- invoice      : supplier invoices (fiber equipment / civil works)
- workorder    : field deployment completion reports
- expense      : subcontractor expense claims (the messy one)
"""
import json, random, pathlib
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


def _money(rng, lo, hi):
    return round(rng.uniform(lo, hi), 2)


def make_invoice(cid, rng):
    lines = [(rng.choice(ITEMS), rng.randint(1, 40)) for _ in range(rng.randint(2, 4))]
    seen, uniq = set(), []
    for it, q in lines:
        if it[0] not in seen:
            seen.add(it[0])
            uniq.append((it, q))
    lines = uniq
    total = round(sum(it[1] * q for it, q in lines), 2)
    vat = round(total * 0.20, 2)
    due_days = rng.choice([15, 30, 45, 60])
    inv_no = f"INV-2025-{rng.randint(1000, 9999)}"
    date = f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    supplier = rng.choice(SUPPLIERS)
    po = f"PO-{rng.randint(100, 999)}"

    c = canvas.Canvas(str(PDF_DIR / f"{cid}.pdf"), pagesize=A4)
    w = A4[0]
    c.setFont("Helvetica-Bold", 16)
    c.drawString(20 * mm, 280 * mm, supplier)
    c.setFont("Helvetica", 10)
    c.drawString(20 * mm, 273 * mm, "VAT ID: FR " + str(rng.randint(10, 99)) + " " + str(rng.randint(100000000, 999999999)))
    c.setFont("Helvetica-Bold", 13)
    c.drawString(w - 70 * mm, 280 * mm, "INVOICE")
    c.setFont("Helvetica", 10)
    c.drawString(w - 70 * mm, 274 * mm, f"No {inv_no}")
    c.drawString(w - 70 * mm, 269 * mm, f"Date: {date}")
    y = 250 * mm
    c.setFont("Helvetica-Bold", 10)
    c.drawString(20 * mm, y, "Bill to: TelcoNova Operations")
    y -= 8 * mm
    c.setFont("Helvetica", 10)
    c.drawString(20 * mm, y, f"PO reference: {po}")
    y -= 15 * mm
    c.setFont("Helvetica-Bold", 10)
    c.drawString(20 * mm, y, "Item")
    c.drawString(120 * mm, y, "Qty")
    c.drawString(150 * mm, y, "Unit price")
    c.drawString(180 * mm, y, "Amount")
    y -= 6 * mm
    c.setFont("Helvetica", 10)
    for (name, price), qty in lines:
        c.drawString(20 * mm, y, name)
        c.drawString(120 * mm, y, str(qty))
        c.drawString(150 * mm, y, f"{price:.2f}")
        c.drawString(180 * mm, y, f"{price * qty:.2f}")
        y -= 6 * mm
    y -= 8 * mm
    c.setFont("Helvetica-Bold", 10)
    c.drawString(150 * mm, y, f"Total: {total:.2f}")
    y -= 6 * mm
    c.drawString(150 * mm, y, f"VAT 20%: {vat:.2f}")
    y -= 6 * mm
    c.drawString(150 * mm, y, f"Grand total: {total + vat:.2f} EUR")
    y -= 10 * mm
    c.setFont("Helvetica", 9)
    c.drawString(20 * mm, y, f"Payment terms: net {due_days} days")
    c.showPage()
    c.save()
    return dict(doc_type="invoice", invoice_number=inv_no, date=date, supplier=supplier,
                po_number=po, line_items=[dict(description=n, quantity=q, unit_price=p)
                                          for (n, p), q in lines],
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
    c = canvas.Canvas(str(PDF_DIR / f"{cid}.pdf"), pagesize=A4)
    c.setFont("Helvetica-Bold", 15)
    c.drawString(20 * mm, 280 * mm, "Field Deployment Completion Report")
    c.setFont("Helvetica", 10)
    c.drawString(20 * mm, 272 * mm, f"Work order: {wo}")
    c.drawString(20 * mm, 267 * mm, f"Date: {date}")
    c.drawString(20 * mm, 262 * mm, f"Technician: {tech}")
    c.drawString(20 * mm, 257 * mm, f"Region: {region}")
    c.drawString(20 * mm, 252 * mm, f"Status: {status}")
    c.setFont("Helvetica-Bold", 11)
    c.drawString(20 * mm, 240 * mm, "Results")
    c.setFont("Helvetica", 10)
    c.drawString(20 * mm, 233 * mm, f"Homes passed: {passed} / {homes}")
    c.drawString(20 * mm, 228 * mm, f"Labour hours: {hours}")
    if issues:
        c.drawString(20 * mm, 220 * mm, f"Issues: {issues}")
    c.showPage()
    c.save()
    return dict(doc_type="workorder", work_order=wo, date=date, technician=tech,
                region=region, status=status, homes_planned=homes, homes_passed=passed,
                labour_hours=hours, issues=issues)


def make_expense(cid, rng):
    ref = f"EXP-{rng.randint(1000, 9999)}"
    date = f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    tech = rng.choice(TECHS)
    amount = _money(rng, 25, 480)
    category = rng.choice(["fuel", "toll", "meals", "parking", "lodging"])
    approved = rng.choice([True, True, False])
    approver = rng.choice(SUPPLIERS) if not approved else None
    c = canvas.Canvas(str(PDF_DIR / f"{cid}.pdf"), pagesize=A4)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(20 * mm, 280 * mm, "Subcontractor Expense Claim")
    c.setFont("Helvetica", 10)
    c.drawString(20 * mm, 272 * mm, f"Claim ref: {ref}")
    c.drawString(20 * mm, 267 * mm, f"Submitted by: {tech}")
    c.drawString(20 * mm, 262 * mm, f"Date: {date}")
    c.drawString(20 * mm, 257 * mm, f"Category: {category}")
    c.setFont("Helvetica-Bold", 11)
    c.drawString(20 * mm, 245 * mm, f"Amount claimed: {amount:.2f} EUR")
    c.setFont("Helvetica", 10)
    c.drawString(20 * mm, 238 * mm, f"Approved: {'yes' if approved else 'no - returned for missing receipt'}")
    if approver:
        c.drawString(20 * mm, 233 * mm, f"Returned to: {approver}")
    c.showPage()
    c.save()
    return dict(doc_type="expense", claim_ref=ref, date=date, submitted_by=tech,
                category=category, amount=amount, approved=approved, returned_to=approver)


def generate(n_per_family=6, seed=7):
    rng = random.Random(seed)
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    TRUTH_DIR.mkdir(parents=True, exist_ok=True)
    makers = {"invoice": make_invoice, "workorder": make_workorder, "expense": make_expense}
    made = []
    for family, maker in makers.items():
        for i in range(n_per_family):
            cid = f"{family[:3].upper()}_{i:02d}"
            truth = maker(cid, rng)
            (TRUTH_DIR / f"{cid}.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
            made.append(cid)
    print(f"generated {len(made)} PDFs in {PDF_DIR}")
    return made


if __name__ == "__main__":
    generate()
