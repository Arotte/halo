"""Deterministic scoring of responses against the frozen external answer keys."""

import json
import re
import sys
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path

from ..datasets.external import SUITES, WITHHELD, _rows

METRICS = {
    "oolong_trec_coarse": "OOLONG mean score",
    "oolong_pairs": "Mean pair-set F1",
    "s_niah": "Single-needle recall",
    "cuad": "Micro evidence-span F1",
    "contractnli": "Three-way accuracy",
    "unfair_tos": "Multilabel micro F1",
    "ifeval": "Strict prompt accuracy",
    "mmlu_pro": "Multiple-choice accuracy",
    "gsm8k": "Exact numeric accuracy",
    "bfcl": "AST accuracy",
}


def json_result(raw):
    """Read a JSON answer, including a single enclosing Markdown fence."""
    raw = raw.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, re.S | re.I)
    try:
        return json.loads(match.group(1) if match else raw)
    except (ValueError, RecursionError):
        return None


def ratio(a, b):
    return a / b if b else 0.0


def scores(tp, fp, fn):
    return {
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def span_counts(context, quotes, gold):
    """Maximum one-to-one matching for passages with at least 50% character IoU."""
    neighbors = []
    for quote in quotes:
        matches = set()
        if isinstance(quote, str) and quote:
            start = context.find(quote)
            while start >= 0:
                end = start + len(quote)
                for j, (a, b) in enumerate(gold):
                    intersection = max(0, min(b, end) - max(a, start))
                    if (
                        intersection
                        and 2 * intersection >= b - a + len(quote) - intersection
                    ):
                        matches.add(j)
                if len(matches) == len(gold):
                    break
                start = context.find(quote, start + 1)
        neighbors.append(matches)
    owners = {}

    def assign(i, seen):
        for j in neighbors[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owners or assign(owners[j], seen):
                owners[j] = i
                return True
        return False

    for i in range(len(neighbors)):
        assign(i, set())
    tp = len(owners)
    return tp, len(quotes) - tp, len(gold) - tp


def pair_set(text):
    return {
        tuple(sorted((int(x), int(y))))
        for x, y in re.findall(r"[\[(]\s*(\d+)\s*,\s*(\d+)\s*[\])]", text)
    }


@lru_cache(maxsize=1)
def ifeval_module():
    # Preserve the absolute imports used inside the upstream implementation.
    vendor = str(Path(__file__).resolve().parent / "vendor")
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    from instruction_following_eval import evaluation_lib
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0
    return evaluation_lib


def ifeval(row, gold, raw):
    ev = ifeval_module()
    inp = ev.InputExample(
        int(row["id"].split("/")[-1]),
        gold["instruction_id_list"],
        row["prompt"],
        gold["kwargs"],
    )
    responses = {inp.prompt: raw}
    result = {}
    for mode, fn in (
        ("strict", ev.test_instruction_following_strict),
        ("loose", ev.test_instruction_following_loose),
    ):
        out = fn(inp, responses)
        result[mode + "_prompts"] = int(out.follow_all_instructions)
        result[mode + "_instructions"] = sum(out.follow_instruction_list)
    result["instructions"] = len(inp.instruction_id_list)
    result["score"] = result["strict_prompts"]
    return result


def bfcl(row, gold, raw):
    from .vendor.bfcl_ast import Language, ast_checker

    calls = json_result(raw)
    if not isinstance(calls, list) or not calls:
        return False
    if not all(
        isinstance(call, dict)
        and len(call) == 1
        and isinstance(next(iter(call.values())), dict)
        for call in calls
    ):
        return False
    if gold["language"] != "Python":
        raise ValueError("Only the four frozen Python categories are supported")
    return ast_checker(
        row["tools"],
        calls,
        gold["ground_truth"],
        Language.PYTHON,
        gold["category"],
        "native",
    )["valid"]


def answer_option(raw):
    clean = raw.strip().strip("*").strip()
    match = re.fullmatch(r"(?:\(([A-J])\)|([A-J])|([0-9]))[.\s]*", clean, re.I)
    if not match:
        matches = re.findall(
            r"(?:final\s+answer|answer|answer\s+is)\s*(?::|=|\bis\b)?\s*[* (]*([A-J]|[0-9])\b",
            clean,
            re.I,
        )
        return matches[-1].upper() if matches else None
    return next(group.upper() for group in match.groups() if group is not None)


def final_number(raw):
    # Prefer the requested GSM8K delimiter. Without it accept a final number with
    # optional currency, commas, or a sentence terminator, not a number mid-explanation.
    tail = raw.rsplit("####", 1)[-1].strip().replace("**", "").replace("$", "")
    number = r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    ending = r"[.!\s]*\Z"
    if "####" in raw:
        match = re.fullmatch(number + ending, tail)
    else:
        match = re.search(r"(?<![\w.,/+-])" + number + ending, tail)
    if match:
        try:
            return Decimal(match.group(1).replace(",", ""))
        except InvalidOperation:
            pass
    return None


def measure(suite, row, gold, raw, present):
    if suite == "ifeval":
        return (
            ifeval(row, gold, raw)
            if raw.strip()
            else {
                "score": 0,
                "instructions": len(gold["instruction_id_list"]),
                "strict_prompts": 0,
                "strict_instructions": 0,
                "loose_prompts": 0,
                "loose_instructions": 0,
            }
        )
    if suite == "oolong_trec_coarse":
        from .vendor.oolong import synth_process_response

        if not raw.strip():
            return {"score": 0}
        datapoint = dict(gold, answer=repr(gold["answers"]), dataset="trec_coarse")
        return {"score": synth_process_response(datapoint, raw, "evaluation")["score"]}
    if suite == "oolong_pairs":
        truth = pair_set("\n".join(gold["pairs"]))
        pred = pair_set(raw)
        result = scores(len(truth & pred), len(pred - truth), len(truth - pred))
        valid_empty = bool(
            re.fullmatch(r"\s*(?:\[\]|\{\}|none|no pairs)[.!\s]*", raw, re.I)
        )
        if not truth and not pred and valid_empty:
            result.update(precision=1, recall=1, f1=1)
        return dict(result, score=result["f1"])
    if suite == "s_niah":
        return {
            "score": sum(str(a).lower() in raw.lower() for a in gold["answers"])
            / len(gold["answers"])
        }
    if suite == "mmlu_pro":
        opt = answer_option(raw)
        return {
            "score": int(opt in (gold["answer"], str(gold["answer_index"]))),
            "group": gold["subject"],
        }
    if suite == "gsm8k":
        return {
            "score": int(
                final_number(raw)
                == Decimal(str(gold["numeric_answer"]).replace(",", ""))
            )
        }
    if suite == "bfcl":
        return {"score": int(bfcl(row, gold, raw)), "group": gold["category"]}
    value = json_result(raw)
    if suite == "contractnli":
        label = value.get("label") if isinstance(value, dict) else raw.strip()
        return {
            "score": int(
                isinstance(label, str) and label.casefold() == gold["label"].casefold()
            ),
            "group": gold["label"],
        }
    if suite == "unfair_tos":
        valid = isinstance(value, list) and all(
            isinstance(v, str) and v in row["classes"] for v in value
        )
        pred = set(value) if valid else set()
        truth = set(gold["labels"])
        counts = {
            k: (int(k in pred & truth), int(k in pred - truth), int(k in truth - pred))
            for k in row["classes"]
        }
        return {"counts": counts, "invalid": int(present and not valid)}
    if suite == "cuad":
        valid = isinstance(value, dict)
        counts = {}
        for k, gold_spans in gold["evidence_offsets"].items():
            quotes = value.get(k, []) if isinstance(value, dict) else []
            if not isinstance(quotes, list):
                valid = False
                quotes = [quotes]
            counts[k] = span_counts(row["context"], quotes, gold_spans)
        return {"counts": counts, "invalid": int(present and not valid)}
    raise KeyError(suite)


def summarize(suite, rows):
    n = len(rows)
    if suite in ("cuad", "unfair_tos"):
        counts = defaultdict(Counter)
        for row in rows:
            for field, (tp, fp, fn) in row["counts"].items():
                counts[field].update(tp=tp, fp=fp, fn=fn)
        by_label = {k: scores(c["tp"], c["fp"], c["fn"]) for k, c in counts.items()}
        total = sum(counts.values(), Counter())
        detail = scores(total["tp"], total["fp"], total["fn"])
        detail.update(
            by_label=by_label, invalid_responses=sum(row["invalid"] for row in rows)
        )
        if suite == "unfair_tos":
            detail["macro_f1"] = ratio(
                sum(v["f1"] for v in by_label.values()), len(by_label)
            )
        return detail["f1"], detail
    avg = ratio(sum(row["score"] for row in rows), n)
    detail = {}
    if suite == "ifeval":
        totals = Counter()
        for row in rows:
            totals.update(row)
        for mode in ("strict", "loose"):
            detail[mode + "_prompt_accuracy"] = ratio(totals[mode + "_prompts"], n)
            detail[mode + "_instruction_accuracy"] = ratio(
                totals[mode + "_instructions"], totals["instructions"]
            )
        detail["instructions"] = totals["instructions"]
    elif suite == "oolong_pairs":
        for metric in ("precision", "recall", "f1"):
            detail[metric] = ratio(sum(row[metric] for row in rows), n)
    elif rows and "group" in rows[0]:
        groups = defaultdict(list)
        for row in rows:
            groups[row["group"]].append(row["score"])
        detail["by_group"] = {
            k: {"n": len(vals), "score": sum(vals) / len(vals)}
            for k, vals in groups.items()
        }
    return avg, detail


def score_suite(eval_root, suite, predictions):
    """Return planned-set and answered-only scores. Counts always use frozen IDs."""
    if suite not in SUITES:
        raise KeyError(suite)
    golds = {r["id"]: r for r in _rows(eval_root, suite, "gold")}
    planned = len(golds)
    data, observed = [], []
    for row in _rows(eval_root, suite, "inputs"):
        key = row["id"]
        gold = golds.pop(key)
        if key in WITHHELD:
            continue
        present = key in predictions
        raw = predictions.get(key, "")
        if not isinstance(raw, str):
            raise TypeError(f"Response must be a string for {key}")
        result = measure(suite, row, gold, raw, present)
        data.append(result)
        if present:
            observed.append(result)
    if golds:
        raise ValueError("Missing inputs for reference records")
    score, details = summarize(suite, data)
    observed_score, observed_details = (
        summarize(suite, observed) if observed else (None, {})
    )
    return {
        "suite": suite,
        "metric": METRICS[suite],
        "score": score,
        "observed_score": observed_score,
        "planned": planned,
        "eligible": len(data),
        "answered": len(observed),
        "missing": len(data) - len(observed),
        "withheld": planned - len(data),
        "details": details,
        "observed_details": observed_details,
    }
