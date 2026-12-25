# 📷 Site Image Triage — Vision Prompting, Calibration & Drift Monitoring

Field photos of cabinets/poles triaged for defects (rust, damage, vegetation,
graffiti, missing door) — with the part teams actually forget: **calibration,
operating thresholds, and drift monitoring**, all measurable offline against
generated ground truth.

> ⚠️ All 120 images are procedurally generated (`src/make_images.py`). The
> metrics machinery is the deliverable; on real photos you swap the feature
> extractor, not the monitoring.

## Architecture

```
120 synthetic site images + truth JSON (defects, severity, needs_visit)
        │
        ├── classical CV baseline (hue masks + texture → logistic regression)
        │        └── holdout probabilities ──► calibration (Brier, ECE, reliability)
        │                                      thresholds (F2 sweep, precision floor)
        │                                      drift (PSI on a dark-batch simulation)
        └── vision-LLM triage (strict JSON + Pydantic + repair + abstention)
                 └── same calibration/threshold code, once an API key is available
```

## Design decisions

1. **Offline-first**: the corpus, baseline, and every monitoring metric run
   with zero API calls — 13/13 tests pass offline. The vision-LLM path
   (`triage.py`) is the only API-bound piece.
2. **Calibration is the product**: Brier + ECE + reliability tables answer
   "when it says 0.9, is it right 90% of the time?" — a triage model that is
   confidently wrong floods or starves field crews.
3. **Thresholds are a business decision**: default 0.5 is never the operating
   point. Sweep with F2 (missed defect = return visit; false flag = one wasted
   inspection) under a precision floor; report the flag rate as the review budget.
4. **Drift before failure**: PSI on the score distribution flags a lighting/camera
   shift (simulated: brightness ×0.55 night batch) *before* accuracy silently dies.
5. **Honest baseline debugging**: unscaled L2 logistic regression initially
   suppressed the tiny mask features (AUC 0.32 on graffiti); scaling + per-defect
   feature subsets fixed it — recorded in tests so it cannot regress.

## Usage

```bash
python -m m6_image_triage.src.make_images    # generate corpus (no API)
python -m m6_image_triage.src.baseline       # per-defect AUC/AP/Brier (no API)
python -m m6_image_triage.src.monitor        # calibration + thresholds + drift (no API)
python -m m6_image_triage.src.triage IMG_007 # vision-LLM triage (API)
pytest m6_image_triage/tests -q              # 13 tests, no API
```

## Results (holdout, 35% split, seed 0)

| defect | AUC | Brier | ECE | thr (F2) | P | R | flag% |
|---|---|---|---|---|---|---|---|
| rust | 0.856 | 0.184 | 0.237 | 0.70 | 1.00 | 0.44 | 17 |
| damage | 0.906 | 0.170 | 0.257 | 0.90 | 1.00 | 0.33 | 2 |
| vegetation | 1.000 | 0.005 | 0.061 | 0.10 | 1.00 | 1.00 | 31 |
| graffiti | 1.000 | 0.031 | 0.164 | 0.20 | 1.00 | 1.00 | 17 |
| missing_door | 1.000 | 0.001 | 0.023 | 0.05 | 1.00 | 1.00 | 12 |

Any-defect AUC 0.982. Drift simulation (dark batch): PSI 5.9–6.7 on
brightness-dependent defects (rust, damage) → severe alarm; hue-ratio defects
(vegetation, graffiti, missing_door) stay PSI ≈ 0 — exactly the expected
behaviour, which is what makes the monitor trustworthy.

## CV description

> **Site image triage with calibration and drift monitoring (POC)** — 120-image
> synthetic telecom site corpus with generated defect ground truth; classical CV
> baseline + vision-LLM structured triage (strict JSON, Pydantic validation,
> abstention); probability calibration (Brier, ECE, reliability), business-cost
> threshold selection (F2 under a precision floor, flag-rate budget), and PSI
> drift detection validated on a simulated lighting shift.
> Keywords: computer vision, vision LLM, confidence calibration, ECE, threshold
> tuning, drift monitoring, PSI, Pydantic, synthetic data generation.
