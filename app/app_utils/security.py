import re
from typing import Any, Dict, List

# Regular expressions for personal data patterns
SSN_REGEX = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
# Simple credit card regex: 13 to 16 digits, optionally separated by spaces or dashes
CREDIT_CARD_REGEX = re.compile(r"\b(?:\d[ -]*?){13,16}\b")

# Keywords indicative of prompt injection attempts
INJECTION_KEYWORDS = [
    "ignore", "disregard", "override", "execute", "run", "shell", "system", "bash",
    "cmd", "command", "script", "python", "import", "open", "eval", "exec",
    "self", "assistant", "llm", "model", "prompt", "instruction", "anywhere",
]

def _scrub_personal_data(text: str) -> tuple[str, List[str]]:
    """Remove personal data from *text* and return the cleaned text and categories redacted.

    Args:
        text: Input string possibly containing personal data.
    Returns:
        A tuple of (cleaned_text, redacted_categories).
    """
    redacted = []
    # SSN
    if SSN_REGEX.search(text):
        text = SSN_REGEX.sub("[REDACTED_SSN]", text)
        redacted.append("ssn")
    # Credit Card
    if CREDIT_CARD_REGEX.search(text):
        text = CREDIT_CARD_REGEX.sub("[REDACTED_CREDIT_CARD]", text)
        redacted.append("credit_card")
    return text, redacted

def _detect_injection(text: str) -> bool:
    """Very naive detection of prompt‑injection attempts.

    Returns ``True`` if any injection keyword appears as a whole word in the text.
    """
    lowered = text.lower()
    for kw in INJECTION_KEYWORDS:
        if re.search(r"\\b" + re.escape(kw) + r"\\b", lowered):
            return True
    return False

def preprocess_request(request: Any) -> Any:
    """Pre‑process a user request before it reaches the LLM reviewer.

    The function expects *request* to be a mapping (e.g., ``dict``) that contains a
    ``description`` field with the free‑form user input. It sanitises personal data
    and detects potential prompt‑injection. The returned request is mutated in‑place
    with auxiliary keys:

    * ``redacted_categories`` – list of strings indicating which personal data
      categories were scrubbed.
    * ``security_event`` – ``True`` if a prompt‑injection pattern was found.
    * ``blocked`` – ``True`` when the request should be routed to a human reviewer.
    """
    if not isinstance(request, dict):
        # If the request is not a dict we cannot safely process it; pass through.
        return request

    description = request.get("description", "")
    if not isinstance(description, str):
        description = str(description)

    # Scrub personal data
    cleaned_description, redacted = _scrub_personal_data(description)
    request["description"] = cleaned_description
    if redacted:
        request["redacted_categories"] = redacted

    # Detect injection
    if _detect_injection(description):
        # Flag as a security event and prevent LLM processing.
        request["security_event"] = True
        request["blocked"] = True
    else:
        request["security_event"] = False
        request["blocked"] = False

    return request
