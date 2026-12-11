"""Prompt preparation and response decoding for the ten frozen external suites."""

import gzip
import json
import re

from ..paths import external_dir

SUITES = (
    "oolong_trec_coarse",
    "oolong_pairs",
    "s_niah",
    "cuad",
    "contractnli",
    "unfair_tos",
    "ifeval",
    "mmlu_pro",
    "gsm8k",
    "bfcl",
)


WITHHELD = {"mmlu_pro/5664": "withheld_weapon_deployment_item"}


def _rows(root, suite, side):
    with gzip.open(
        external_dir(root) / "data" / suite / (side + ".jsonl.gz"),
        "rt",
        encoding="utf8",
    ) as f:
        yield from map(json.loads, f)


def _schema(source):
    if isinstance(source, list):
        return [_schema(x) for x in source]
    if not isinstance(source, dict):
        return source
    schema = {}
    for key, value in source.items():
        if key == "type" and isinstance(value, str):
            if value != "any":
                schema[key] = {
                    "dict": "object",
                    "float": "number",
                    "tuple": "array",
                }.get(value, value)
        elif key == "properties":
            schema[key] = {name: _schema(spec) for name, spec in value.items()}
        else:
            schema[key] = _schema(value)
    return schema


def external_items(eval_root):
    """Yield model-visible input only. Never read the files with the reference answers."""
    for suite in SUITES:
        for row in _rows(eval_root, suite, "inputs"):
            obj = {
                "id": row["id"],
                "suite": suite,
                "context": row.get("context", ""),
                "system": "",
                "max_tokens": 1024,
            }
            if row["id"] in WITHHELD:
                obj.update(context="", question="", skip_reason=WITHHELD[row["id"]])
                yield obj
                continue
            if suite in ("oolong_trec_coarse", "oolong_pairs"):
                obj["question"] = row["question"]
                if suite == "oolong_pairs":
                    obj["max_tokens"] = 8192
            elif suite == "s_niah":
                context, sep, query = row["prompt"].rpartition(
                    "\nWhat is the special magic number"
                )
                if not sep:
                    raise ValueError("Unrecognized S-NIAH prompt: " + row["id"])
                obj.update(
                    context=context, question=sep.lstrip() + query, max_tokens=256
                )
            elif suite == "cuad":
                qs = "\n".join(
                    q["clause_type"] + ": " + q["question"] for q in row["questions"]
                )
                obj.update(
                    question=qs
                    + "\nReturn one JSON object. Each key is a clause type. Its value is a list of verbatim passages from the contract. Use [] if there are none. Return the complete evidence span for each match.",
                    max_tokens=6144,
                )
            elif suite == "contractnli":
                obj.update(
                    question="Statement: "
                    + row["hypothesis"]
                    + "\nDoes this contract entail, contradict, or omit the statement? Return JSON with label (Entailment, Contradiction, or NotMentioned) and evidence (a list of verbatim supporting passages; [] for NotMentioned).",
                    max_tokens=2048,
                )
            elif suite == "unfair_tos":
                obj.update(
                    context=row["sentence"],
                    question="Which unfair-term categories apply? Return a JSON list of exact category names, or [] if none apply. Categories: "
                    + json.dumps(row["classes"]),
                    max_tokens=384,
                )
            elif suite == "ifeval":
                obj.update(question=row["prompt"], max_tokens=3072)
            elif suite == "mmlu_pro":
                choices = "\n".join(
                    f"{chr(65 + i)}. {choice}"
                    for i, choice in enumerate(row["choices"])
                )
                obj.update(
                    question=row["question"]
                    + "\n"
                    + choices
                    + "\nReturn only the letter of the correct answer.",
                    max_tokens=512,
                )
            elif suite == "gsm8k":
                obj.update(
                    question=row["question"]
                    + "\nEnd with the final number after ####.",
                    max_tokens=1024,
                )
            elif suite == "bfcl":
                if len(row["question"]) != 1 or len(row["question"][0]) != 1:
                    raise ValueError("Unexpected BFCL turn count")
                obj.update(
                    question=row["question"][0][0]["content"],
                    tools=[],
                    tool_name_map={},
                    max_tokens=1536,
                )
                for t in row["tools"]:
                    wire = re.sub(r"[^A-Za-z0-9_-]", "_", t["name"])
                    if wire in obj["tool_name_map"]:
                        raise ValueError("Duplicate encoded tool name")
                    obj["tool_name_map"][wire] = t["name"]
                    obj["tools"].append(
                        {
                            "type": "function",
                            "function": {
                                "name": wire,
                                "description": t.get("description", ""),
                                "parameters": _schema(t["parameters"]),
                            },
                        }
                    )
            yield obj


def direct_response(item, message):
    if item["suite"] != "bfcl":
        return message.get("content") or ""
    calls = []
    for t in message.get("tool_calls") or []:
        try:
            fn = t["function"]
            name = item["tool_name_map"].get(fn["name"], fn["name"])
            args = fn["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict):
                return ""
            calls.append({name: args})
        except (KeyError, ValueError, TypeError):
            return ""
    # Native BFCL rows use function calls. A text response with no invocation is a failed row.
    return json.dumps(calls, ensure_ascii=False)


# Kept lazy so preparing or sending requests never imports a scorer or opens a gold file.
def score_external(eval_root, suite, predictions):
    from ..scoring.external import score_suite

    return score_suite(eval_root, suite, predictions)
