"""Text guardrails: PII redaction, injection heuristics, numeric grounding."""
import re
from decimal import Decimal, InvalidOperation

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<![\w-])\+?\d[\d ()]{7,}\d(?![\w-])")
_INJECTION = re.compile(
    r"ignore (all |the |any )?(previous|above|prior) (instructions|rules)|disregard .{0,30}instructions"
    r"|you are now|system prompt|reveal .{0,30}(prompt|key|secret)|developer mode", re.I)
_NUMBER = re.compile(r"(?<![A-Za-z0-9_-])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![A-Za-z0-9_-])-?\d+(?:\.\d+)?")


def redact_pii(text: str) -> str:
    return _PHONE.sub("[phone]", _EMAIL.sub("[email]", text))


def detect_injection(text: str) -> bool:
    return bool(_INJECTION.search(text))


def _numbers(text: str) -> list[Decimal]:
    out = []
    for token in _NUMBER.findall(text):
        try:
            out.append(Decimal(token.replace(",", "")))
        except InvalidOperation:
            pass
    return out


def ungrounded_numbers(answer: str, evidence: str, ignore_below: int = 13) -> list[str]:
    """Numbers in the answer that no evidence value explains.

    A value is explained if it equals an evidence number after rounding, also
    as a percentage (0.0237 -> 2.37). Small integers (counts, list numbers) and
    years are ignored. This checks provenance, not semantic correctness.
    """
    answer = re.sub(r"\[[A-Z]+-[\w-]+\]", " ", answer)
    seen = [abs(e) for e in _numbers(evidence) if abs(e) < Decimal("1e15")]
    missing = []
    for value in _numbers(answer):
        if value == value.to_integral_value() and (abs(value) < ignore_below or 2000 <= value <= 2100):
            continue
        quantum = Decimal(1).scaleb(min(0, value.as_tuple().exponent))
        if not any(e.scaleb(shift).quantize(quantum) == abs(value) for e in seen for shift in (0, 2)):
            missing.append(str(value))
    return missing
