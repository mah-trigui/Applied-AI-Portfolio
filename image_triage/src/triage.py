"""Image Triage workspace module: triage.

Vision-LLM triage for site images: image => Pydantic-validated defect JSON.

Same discipline as audit extraction: strict JSON schema, Pydantic validation, one repair
round-trip, abstention (null) instead of guessing. Adds the image triage-specific piece:
the model must also emit a per-defect confidence, which the calibration module
then checks against reality - a model that says 0.95 and is wrong 40% of the
time is dangerous, and only calibration exposes it.

Requires a vision-capable API model (API-bound; the rest of image triage is offline).
Run:  python -m image_triage.src.triage IMG_007 IMG_012

All data in this workspace is fictitious TelcoNova data."""
# --- image_triage / triage --------------------------------------
import base64
import json
import sys
import time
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


def _to_base64(path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode()


def triage(cid: str, model=None) -> dict:
    """Produce {data, ok, error, latency_s}; data=None when extraction failed."""
    start_s = time.time()
    img = _to_base64(ROOT / "data" / "images" / f"{cid}.png")
    schema = json.dumps(Triage.model_json_schema(), indent=1)
    prompt_msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": [
                {"type": "text", "text": f"Schema:\n{schema}"},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{img}"}}]}]
    got = chat(prompt_msgs, model=model, temperature=0.0, json_mode=True)
    import re
    for attempt in range(2):
        try:
            match_obj = re.search(r"\{.*\}", got["text"], re.DOTALL)
            raw_data = Triage(**json.loads(match_obj.group(0)))
            return dict(data=raw_data.model_dump(), ok=True, error=None,
                        latency_s=round(time.time() - start_s, 2))
        except (ValueError, TypeError, AttributeError, ValidationError) as e:
            if attempt == 0:
                repair = prompt_msgs + [{"role": "assistant", "content": got["text"]},
                                 {"role": "user", "content": f"Invalid: {e}. Corrected JSON only."}]
                got = chat(repair, model=model, temperature=0.0, json_mode=True)
            else:
                return dict(data=None, ok=False, error=str(e),
                            latency_s=round(time.time() - start_s, 2))


if __name__ == "__main__":
    for cid in (sys.argv[1:] or ["IMG_007"]):
        out = triage(cid)
        print(cid, "->", json.dumps(out, indent=1)[:600])
