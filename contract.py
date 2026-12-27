"""Part E1, Task 1: Single extraction contract driving both the prompt and the validator."""
import json

CONTRACT = {
    "reasoning": {"type": "string", "description": "string (one sentence)"},
    "customer_name": {"type": "string_or_null", "description": "string or null"},
    "product": {"type": "string_or_null", "description": "string or null"},
    "issue_type": {
        "type": "enum",
        "allowed": ["billing", "technical", "cancellation", "other"],
        "description": "one of billing, technical, cancellation, other",
    },
    "urgency": {
        "type": "enum",
        "allowed": ["urgent", "normal", "low"],
        "description": "one of urgent, normal, low",
    },
    "refund_requested": {"type": "boolean", "description": "boolean"},
    "amount_inr": {"type": "number_or_null", "description": "number or null (a boolean is not a number)"},
}


def clean_for_prompt(text):
    return " ".join(str(text).replace("!", "").split())


def build_prompt(text, feedback=""):
    """Build the extraction prompt from CONTRACT; MESSAGE: <text> is always the last line."""
    spec = {}
    for key, rule in CONTRACT.items():
        if rule["type"] == "enum":
            spec[key] = {"allowed": rule["allowed"], "rule": rule["description"]}
        else:
            spec[key] = {"rule": rule["description"]}
    parts = [
        "Write only valid JSON following this contract:",
        json.dumps(spec),
    ]
    if feedback:
        parts.append(feedback)
    parts.append(f"MESSAGE: {text}")
    return "\n".join(parts)


def parse(raw):
    """Strict JSON object parser. Does not strip code fences or repair malformed output."""
    if not isinstance(raw, str):
        raise ValueError("Response is not a string")
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("Parsed JSON is not an object")
    return obj


def _is_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def check(result):
    """Return a list of schema violations against CONTRACT."""
    problems = []
    if not isinstance(result, dict):
        return ["result must be a JSON object"]

    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key '{key}'")
            continue
        val = result[key]
        kind = rule["type"]
        if kind == "string":
            if not isinstance(val, str):
                problems.append(f"'{key}' must be a string")
        elif kind == "string_or_null":
            if val is not None and not isinstance(val, str):
                problems.append(f"'{key}' must be a string or null")
        elif kind == "enum":
            if not isinstance(val, str) or val not in rule["allowed"]:
                problems.append(f"'{key}' must be one of {rule['allowed']}, got {val!r}")
        elif kind == "boolean":
            if not isinstance(val, bool):
                problems.append(f"'{key}' must be a boolean")
        elif kind == "number_or_null":
            if val is not None and not _is_number(val):
                problems.append(f"'{key}' must be a number or null")
    return problems
