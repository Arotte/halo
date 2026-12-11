"""Optional --conform-final repair of a submitted answer to its response schema."""

import re

_NUMBER = re.compile(r"\s*\$?\s*(-?\d{1,3}(?:,\d{3})+|-?\d+)\s*")


def conform(value, schema, events):
    """Match a submitted answer to the shape of its response schema.

    Converts number strings in fields typed "integer" and wraps a single object
    when a list is required. Records each change; changes nothing else.
    """
    if isinstance(schema, list) and schema and isinstance(schema[0], dict):
        if isinstance(value, dict):
            events.append({"action": "conform", "change": "wrapped_object_in_list"})
            value = [value]
        if isinstance(value, list):
            return [conform(v, schema[0], events) for v in value]
        return value
    if isinstance(schema, dict) and isinstance(value, dict):
        out = dict(value)
        for key, kind in schema.items():
            raw = out.get(key)
            if kind == "integer" and isinstance(raw, str):
                m = _NUMBER.fullmatch(raw)
                if m:
                    out[key] = int(m.group(1).replace(",", ""))
                    events.append(
                        {"action": "conform", "change": "integer", "field": key}
                    )
        return out
    return value
