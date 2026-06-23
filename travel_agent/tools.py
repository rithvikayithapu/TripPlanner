# travel_agent/tools.py
"""Pure helper functions used by the ADK graph workflow.
All functions are side‑effect free – they accept inputs and return outputs
so they can be wrapped by FunctionNode.
"""

import json
import base64
from typing import Any, Dict, List, Tuple

from google.generativeai import GenerativeModel  # ADK ships this helper
from .config import MODEL_NAME, TEMPERATURE, TOP_P


def _load_payload(message: str) -> Dict[str, Any]:
    """Parse the outer JSON envelope.
    Raises ValueError if the payload cannot be decoded.
    """
    try:
        return json.loads(message)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Unable to parse request JSON: {exc}")


def parse_request(message: str) -> Tuple[int, float]:
    """Extract ``days`` and ``budget`` from the incoming request.

    Expected payload shape:
    {
        "data": "<base64‑encoded JSON or plain JSON>"
    }

    The inner JSON must contain ``days`` (int) and ``budget`` (float).
    """
    payload = _load_payload(message)

    if "data" not in payload:
        raise KeyError("Missing 'data' field in request payload")

    raw = payload["data"]
    if not isinstance(raw, str):
        raise TypeError("'data' must be a string (JSON or base64)")

    # Try base64 first; fall back to plain JSON if decode fails.
    try:
        decoded_bytes = base64.b64decode(raw)
        inner_str = decoded_bytes.decode("utf-8")
        # If the decoded string is valid JSON we assume it was base64.
        inner = json.loads(inner_str)
    except Exception:
        # Not base64 – treat as raw JSON.
        inner = json.loads(raw)

    days = int(inner["days"])
    budget = float(inner["budget"])
    return days, budget


def generate_itinerary(days: int, budget: float) -> List[Dict[str, Any]]:
    """Call Gemini to produce **three** itinerary suggestions.

    The function returns a list of dicts, each containing:
        - title (str)
        - description (str)
        - cost (float)
        - days (int)
    """
    prompt = (
        f"You are a travel assistant. Given {days} days and a budget of ${budget:.2f}, "
        "propose three distinct trip itineraries. For each itinerary return a JSON object with the keys: "
        "'title', 'description', 'cost', and 'days'. Return a JSON **array** containing the three objects, and nothing else."
    )
    model = GenerativeModel(MODEL_NAME)
    response = model.generate_content(
        prompt,
        generation_config={"temperature": TEMPERATURE, "top_p": TOP_P},
    )
    try:
        itineraries = json.loads(response.text)
    except Exception as exc:
        raise RuntimeError(f"LLM returned malformed JSON: {exc}\nRaw response: {response.text}")
    return itineraries


def present_options(itineraries: List[Dict[str, Any]]) -> str:
    """Render a user‑friendly description of the itineraries.
    The returned string will be fed into ``RequestInput``.
    """
    lines = ["Here are three possible trips for you:\n"]
    for i, it in enumerate(itineraries, start=1):
        lines.append(
            f"{i}. **{it['title']}** – {it['description']} (Cost: ${float(it['cost']):.2f}, Days: {int(it['days'])})"
        )
    lines.append("\nReply with the number of the itinerary you prefer, or type `reject` to cancel.")
    return "\n".join(lines)


def decide_selection(user_reply: str, itineraries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Choose the itinerary based on the user's reply.
    Raises ``ValueError`` if the user rejects or supplies an invalid choice.
    """
    reply = user_reply.strip().lower()
    if reply == "reject":
        raise ValueError("User rejected all itineraries")
    try:
        idx = int(reply) - 1
        if idx < 0 or idx >= len(itineraries):
            raise IndexError
    except Exception:
        raise ValueError(f"Invalid selection '{user_reply}'. Expected a number 1‑{len(itineraries)} or 'reject'.")
    return itineraries[idx]
