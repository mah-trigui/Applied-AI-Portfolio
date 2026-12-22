# Portfolio: applied AI project module
"""Vision-LLM triage for site images: image -> validated defect JSON (Pydantic).

This follows the same pattern as document extraction: strict JSON schema, validation, one repair
attempt, and explicit abstention (null) instead of guessing. M6 adds per-defect
confidence scores so calibration can be measured against ground truth.

Requires a vision-capable API model (only this path is API-bound; the rest of M6
runs offline).
Run:  python -m image_triage.src.triage IMG_007 IMG_012
"""
import base64, json, sys, time
from typing import Optional
from pathlib import Path
from pydantic import BaseModel, Field, ValidationError
from shared.llm_client import chat

ROOT = Path(__file__).resolve().parents[1]
DEFECTS = ["rust", "damage", "vegetation", "graffiti", "missing_door"]

SYSTEM = """You triage telecom infrastructure site photos for field-ops review.
Defect classes: rust, damage, vegetation, graffiti, missing_door.
Rules:
1. Report ONLY defects clearly visible in the image. Never guess.
2. If you cannot decide, set present=false and confidence<=0.4.
3. confidence = your honest probability that the defect is really present.
4. Output ONLY a JSON object matching the schema, nothing else."""


class DefectCall(BaseModel):
    present: bool
    confidence: float = Field(ge=0, le=1)


class Triage(BaseModel):
    kind: Optional[str] = None            # cabinet | pole
    defects: dict[str, DefectCall] = Field(default_factory=dict)
    severity: Optional[int] = None        # 0-10 operational urgency
    needs_visit: Optional[bool] = None


def _b64(path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode()


def triage(cid: str, model=None) -> dict:
    """Return {data, ok, error, latency_s}; data=None when extraction failed."""
    t0 = time.time()
    img = _b64(ROOT / "data" / "images" / f"{cid}.png")
    schema = json.dumps(Triage.model_json_schema(), indent=1)
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": [
                {"type": "text", "text": f"Schema:\n{schema}"},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{img}"}}]}]
    r = chat(msgs, model=model, temperature=0.0, json_mode=True)
    import re
    for attempt in range(2):
        try:
            m = re.search(r"\{.*\}", r["text"], re.DOTALL)
            data = Triage(**json.loads(m.group(0)))
            return dict(data=data.model_dump(), ok=True, error=None,
                        latency_s=round(time.time() - t0, 2))
        except (ValueError, TypeError, AttributeError, ValidationError) as e:
            if attempt == 0:
                repair = msgs + [{"role": "assistant", "content": r["text"]},
                                 {"role": "user", "content": f"Invalid: {e}. Corrected JSON only."}]
                r = chat(repair, model=model, temperature=0.0, json_mode=True)
            else:
                return dict(data=None, ok=False, error=str(e),
                            latency_s=round(time.time() - t0, 2))


if __name__ == "__main__":
    for cid in (sys.argv[1:] or ["IMG_007"]):
        out = triage(cid)
        print(cid, "->", json.dumps(out, indent=1)[:600])
