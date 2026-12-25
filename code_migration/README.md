# 🔧 Pipeline Migration & Documentation Assistant

Migrates legacy pandas code to pandas 2.x with a **behavioural equivalence
harness**: an LLM translation is accepted only if it passes the same property
tests as the hand-written migration, on randomised inputs.

## The four migration cases

| Case | Legacy pattern | Modern fix |
|---|---|---|
| M1 | chained assignment (`sub['x']=1` on a filter view) | vectorised boolean assignment |
| M2 | `df.append(frame)` loop | `pd.concat` (append removed in pandas 2.0) |
| M3 | `apply` with global side-effect | `cumsum` |
| M4 | `groupby.agg(lambda s: s.mean())` | `.mean()` |

## How acceptance works

```
legacy code ──► LLM (rules: same behaviour, same name, no new deps)
           ──► sandbox exec ──► EQUIVALENCE TESTS on 5 random DataFrames
                                 frames: assert_frame_equal
                                 series: assert_series_equal
           accepted only on PASS; failure text fed back for one repair round
```

The harness itself is tested: a deliberately wrong migration (`> 40` instead
of `> 50`) **fails** the check — the gate discriminates, it doesn't rubber-stamp.

## Results (measured, no API needed for the harness)

- 4/4 hand-written migrations pass equivalence on this pandas (2.x).
- M2's legacy code **crashes** on pandas 2.x — the harness reports that as the
  migration finding itself ("legacy broken; modern OK").
- Wrong-migration rejection test passes (the gate catches a plausible bug).

## Usage

```bash
python -m code_migration.src.equivalence   # harness vs gold migrations (no API)
python -m code_migration.src.migrate       # LLM migration flow (API)
pytest code_migration/tests -q             # 4 tests, no API
```

## CV description

> **Code migration assistant with equivalence testing (POC)** — LLM-assisted
> pandas 1.x→2.x migration gated by a behavioural equivalence harness:
> randomised-input property tests (frame/series equality) accept a translation
> only when outputs match the legacy behaviour; includes a rejection test
> proving the gate catches plausible-but-wrong migrations.
> Keywords: code migration, LLM for code, property-based testing, equivalence
> testing, pandas, regression safety.

## Screenshot

![Legacy vs modern equivalence checks](screenshots/01_equivalence.png)

