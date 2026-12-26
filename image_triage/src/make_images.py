"""Image Triage workspace module: make_images.

Synthetic telecom site-image corpus with ground-truth defect labels.

Generates 120 images (60 cabinet, 60 pole) with procedurally drawn defects:
rust, damage, vegetation, graffiti, missing door. Each image gets a truth JSON
with defect labels AND a severity score, so calibration/threshold/drift
metrics are computed against known reference labels - no API needed for any of it.

The LLM triage step (triage.py) consumes these images later; the classical
baseline (baseline.py) and all monitoring code work completely offline.

All data in this workspace is fictitious TelcoNova data."""
# --- image_triage / make_images ---------------------------------
import json
import random
import numpy as np
from PIL import Image, ImageDraw
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "data" / "images"
TRUTH_DIR = ROOT / "data" / "truth"

DEFECTS = ["rust", "damage", "vegetation", "graffiti", "missing_door"]
# severity weights: what a field-ops triage would actually care about
SEVERITY_W = {"rust": 2, "damage": 3, "vegetation": 1, "graffiti": 1, "missing_door": 4}


def _paint_cabinet(rng):
    img = Image.new("RGB", (256, 256), (128, 132, 128))
    doc = ImageDraw.Draw(img)
    x0, y0, x1, y1 = 48, 40, 208, 216
    doc.rectangle([x0, y0, x1, y1], fill=(168, 172, 168), outline=(60, 60, 60), width=3)
    doc.line([(x0 + (x1 - x0) // 2, y0), (x0 + (x1 - x0) // 2, y1)], fill=(60, 60, 60), width=2)
    doc.rectangle([x0 + 8, y0 + 8, x1 - 8, y0 + 20], fill=(90, 92, 90))  # vent strip
    doc.rectangle([x1 - 26, y0 + 90, x1 - 18, y0 + 120], fill=(80, 80, 80))  # lock
    doc.rectangle([0, 216, 256, 256], fill=(96, 92, 84))  # ground
    return img, (x0, y0, x1, y1)


def _paint_pole(rng):
    img = Image.new("RGB", (256, 256), (150, 178, 205))  # sky
    rec = ImageDraw.Draw(img)
    px = rng.randint(100, 150)
    rec.polygon([(px - 10, 256), (px + 10, 256), (px + 6, 10), (px - 6, 10)],
              fill=(122, 96, 66), outline=(70, 55, 38))
    rec.rectangle([px - 40, 60, px + 40, 68], fill=(90, 70, 48))  # crossarm
    rec.rectangle([px - 14, 90, px + 14, 130], fill=(110, 112, 110), outline=(60, 60, 60))  # can
    rec.rectangle([0, 226, 256, 256], fill=(96, 92, 84))
    return img, (px - 14, 90, px + 14, 130)


def _stamp_defect(img, rng, defect, subject_box):
    """Paint a defect with visible color/texture deviation from the subject."""
    blob = ImageDraw.Draw(img)
    x0, y0, x1, y1 = subject_box
    if defect == "rust":
        # bright orange corrosion - distinct from the brown pole by saturation AND value
        color = (235, 110, 20)
        for _ in range(rng.randint(6, 12)):
            cx, cy = rng.randint(x0 + 4, x1 - 12), rng.randint(y0 + 24, y1 - 6)
            got = rng.randint(5, 14)
            blob.ellipse([cx, cy, cx + got, cy + got], fill=color)
    elif defect == "damage":
        # near-black crack; only drawn on the bright grey cabinet (see caller)
        color = (25, 25, 25)
        cx, cy = rng.randint(x0 + 2, max(x0 + 3, x1 - 30)), rng.randint(y0 + 26, max(y0 + 27, y1 - 30))
        pts = [(cx, cy)]
        for _ in range(4):
            pts.append((pts[-1][0] + rng.randint(6, 22), pts[-1][1] + rng.randint(-14, 18)))
        blob.line(pts, fill=color, width=rng.randint(4, 8))
    elif defect == "vegetation":
        color = (34, 120, 40)
        for _ in range(rng.randint(8, 16)):
            cx, cy = rng.randint(x0 - 18, x1 + 18), rng.randint(y1 - 40, y1 + 20)
            got = rng.randint(6, 16)
            blob.ellipse([cx, cy, cx + got, cy + got], fill=color)
    elif defect == "graffiti":
        color = (200, 40, 160)
        cx, cy = rng.randint(x0 + 2, max(x0 + 3, x1 - 40)), rng.randint(y0 + 30, max(y0 + 31, y1 - 30))
        for idx in range(rng.randint(3, 5)):
            blob.line([(cx + idx * 9, cy), (cx + idx * 9 + rng.randint(-6, 12), cy + rng.randint(14, 30))],
                   fill=color, width=4)
    elif defect == "missing_door":
        blob.rectangle([x0 + 6, y0 + 24, x1 - 6, y1 - 6], fill=(40, 38, 36))  # dark hollow interior
        blob.rectangle([x0 + 6, y0 + 24, x1 - 6, y1 - 6], outline=(20, 20, 20), width=2)


def severity(defects):
    return sum(SEVERITY_W[k] for k in defects)


def generate(n=120, seed=42):
    """Balanced labels + a severity gradient: ~1/3 clean, rest 1-3 defects."""
    gen = random.Random(seed)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    TRUTH_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for pos in range(n):
        kind = "cabinet" if pos % 2 == 0 else "pole"
        img, box = (_paint_cabinet(gen) if kind == "cabinet" else _paint_pole(gen))
        hit = gen.random()
        if hit < 0.30:
            defects = []
        elif hit < 0.70:
            defects = gen.sample(DEFECTS, 1)
        elif hit < 0.90:
            defects = gen.sample(DEFECTS, 2)
        else:
            defects = gen.sample(DEFECTS, 3)
        # missing_door only makes sense on cabinets; damage (black crack) is only
        # drawn on the bright grey cabinet so it cannot be confused with the brown pole
        if kind == "pole":
            defects = ["rust" if k in ("missing_door", "damage") else k for k in defects]
        for top_k in defects:
            _stamp_defect(img, gen, top_k, box)
        chunk_id = f"IMG_{pos:03d}"
        img = img.resize((128, 128))  # keep base64 payloads small for vision APIs
        img.save(IMG_DIR / f"{chunk_id}.png")
        truth = dict(image=chunk_id, kind=kind, defects=sorted(defects),
                     severity=severity(defects), needs_visit=int(severity(defects) >= 3))
        (TRUTH_DIR / f"{chunk_id}.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
        manifest.append(truth)
    (ROOT / "data" / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = generate()
    from collections import Counter
    print(f"generated {len(m)} images")
    print("defect prevalence:", {k: sum(k in t["defects"] for t in m) for k in DEFECTS})
    print("clean:", sum(1 for t in m if not t["defects"]),
          "| needs_visit:", sum(t["needs_visit"] for t in m))
