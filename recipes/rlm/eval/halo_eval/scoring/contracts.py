"""Offline exact verifier shared by evaluation and future rollout scoring."""
import re
from collections import Counter

FIELDS = {
    "R1": {"document_id", "value", "quote"},
    "R2": {"document_id", "item", "usd", "quote"},
    "C1": {"verdict", "document_id", "quote", "explanation"},
    "C3": {"rule", "severity", "document_id", "quote"},
    "C6": {"override_id", "document_id", "value", "quote"},
}
SCHEMAS = {
    "R1": {"document_id": "id", "value": "integer", "quote": "verbatim text"},
    "R2": [{"item": "fee name", "usd": "integer", "document_id": "id", "quote": "verbatim text"}],
    "C1": {"verdict": "yes | no | not_in_contract", "document_id": "id or null",
           "quote": "verbatim text or null", "explanation": "short plain-language explanation"},
    "C3": [{"rule": "playbook rule id", "severity": "medium | high", "document_id": "id", "quote": "verbatim text"}],
    "C6": {"override_id": "id or null", "document_id": "governing id", "value": "integer", "quote": "verbatim text"},
}

def norm(s):
    return " ".join(s.split()) if isinstance(s, str) else ""

def _operative(text):
    words = re.findall(r"[\w]+(?:['’][\w]+)?", text.casefold())
    if words and words[0] in {"a", "an", "the"}:
        words = words[1:]
    return " ".join(words)

def _sufficient(task, overlap, target):
    lang=overlap.casefold()
    gold=target["quote"]
    if not lang:
        return False
    if _operative(gold) in _operative(lang):
        return True
    if task=="R2":
        return (target["item"].casefold() in lang and
                re.search(r"(?<![0-9])"+str(target["usd"])+r"(?![0-9])",lang) is not None)
    if task=="C6":
        return (f'{target["value"]} calendar days' in lang and "notice" in lang and
                any(x in lang for x in ("end service","cancellation","service ends")))
    if task=="R1":
        return (f'{target["value"]} business days' in lang and
                any(k in lang for k in ("invoice dispute","delivery discrepancy","statement correction","receipt query")))
    if task=="C1":
        # Any complete independently informative sentence of the planted answer suffices.
        return any(_operative(x) in _operative(lang) for x in re.split(r"(?<=[.!?])\s+",gold) if x.strip())
    if task=="C3":
        # Exact contiguous overlap with the annotated clause plus language denoting the risk.
        if target["rule"]=="renewal":
            return ("renew" in lang and re.search(r"(?:45|60|75|90) days",lang) is not None)
        if target["rule"]=="early_exit":
            return any(t in lang for t in ("exit payment","early termination charge"))
        if target["rule"]=="price_change":
            return "price" in lang and any(t in lang for t in ("without notifying","no advance notice"))
        if target["rule"]=="arbitration":
            return "binding arbitration" in lang and any(t in lang for t in ("must be resolved","exclusive forum","gives up the right"))
        if target["rule"]=="liability":
            return ("monthly payment" in lang or "month's subscription payment" in lang) and any(t in lang for t in ("one quarter","one half"))
        if target["rule"]=="data_sharing":
            return any(t in lang for t in ("usage records","activity logs")) and any(t in lang for t in ("own campaigns","own offers"))
    return False


def _grounded(doc, row, target=None, task=None):
    quote = norm(row.get("quote"))
    if not doc or not quote or len(row["quote"]) > 400:
        return False
    # A source quote has to occur in the declared document. An overlapping gold
    # quote must match the planted location, even when a different clause repeats words.
    if target is None:
        return quote in norm(doc)
    if target["document_id"] != row["document_id"]:
        return False
    left, right = target["start"], target["end"]
    radius = 2000
    chunk = doc[max(0, left-radius):min(len(doc), right+radius)]
    prefix = doc[max(0, left-radius):left]
    text = norm(chunk)
    gold = norm(target["quote"])
    a = text.find(gold, max(0, len(norm(prefix))-1))
    if a < 0:
        return False
    pos = text.find(quote)
    while pos >= 0:
        overlap = text[max(pos, a):min(pos+len(quote), a+len(gold))]
        if _sufficient(task,overlap,target):
            return True
        pos = text.find(quote, pos + 1)
    return False

def _shape(task, row):
    if not isinstance(row, dict) or set(row) != FIELDS[task]:
        return False
    if task == "C1" and (row["verdict"] not in ("yes", "no", "not_in_contract")
                         or not isinstance(row["explanation"], str) or not row["explanation"].strip()):
        return False
    if task == "C1" and row["verdict"] == "not_in_contract":
        return row["document_id"] is None and row["quote"] is None
    if not isinstance(row["document_id"], str) or not isinstance(row["quote"], str):
        return False
    if task == "R2":
        return isinstance(row["item"], str) and type(row["usd"]) is int
    if task == "C3":
        return isinstance(row["rule"], str) and row["severity"] in ("high", "medium")
    if task == "C6" and not (row["override_id"] is None or isinstance(row["override_id"], str)):
        return False
    return task == "C1" or type(row["value"]) is int

def score(task, response, gold, documents):
    """documents maps public IDs to body text. Missing/malformed responses receive zero."""
    multi = task in ("C3", "R2")
    preds = response if multi and isinstance(response, list) else [] if multi else [response]
    expected = gold if multi else [gold]
    valid_format = (not multi or isinstance(response, list)) and all(_shape(task, p) for p in preds)
    result = {"score": 0.0, "format_valid": valid_format, "quotes_valid": False,
              "tp": 0, "fp": len(preds), "fn": len(expected)}
    if not valid_format:
        return result
    result["quotes_valid"] = all((task == "C1" and p["verdict"] == "not_in_contract") or
                                 _grounded(documents.get(p["document_id"]), p) for p in preds)
    if not result["quotes_valid"]:
        return result
    if not multi:
        p = preds[0]
        if task == "C1":
            result["abstained"] = p["verdict"] == "not_in_contract"
            numbers = re.findall(r"\d+(?:[.,]\d+)*", p["explanation"])
            quoted_numbers = re.findall(r"\d+(?:[.,]\d+)*", p["quote"] or "")
            result["numbers_grounded"] = all(n in quoted_numbers for n in numbers)
            correct = p["verdict"] == gold["verdict"] and (result["abstained"] or
                       _grounded(documents.get(p["document_id"]), p, gold, task))
        else:
            correct = p["value"] == gold["value"] and _grounded(documents.get(p["document_id"]), p, gold, task)
            if task == "C6":
                correct = correct and p["override_id"] == gold["override_id"]
                result["accused"] = p["override_id"] is not None
        result.update(score=float(correct), tp=int(correct), fp=int(not correct), fn=int(not correct))
        return result
    remaining = list(expected)
    severities = []
    for pred in preds:
        for i, target in enumerate(remaining):
            same = (pred["rule"] == target["rule"] if task == "C3" else
                    norm(pred["item"]).casefold() == target["item"].casefold() and pred["usd"] == target["usd"])
            if same and _grounded(documents.get(pred["document_id"]), pred, target, task):
                if task == "C3":
                    severities.append(pred["severity"] == target["severity"])
                remaining.pop(i)
                break
    tp = len(expected)-len(remaining)
    den = len(preds)+len(expected)
    result.update(tp=tp, fp=len(preds)-tp, fn=len(expected)-tp, score=2*tp/den if den else 1.0)
    if task == "C3":
        result.update(flagged=bool(preds), severity_correct=sum(severities), severity_total=len(severities))
    return result

def gold_response(task, gold):
    rows = gold if isinstance(gold, list) else [gold]
    response = [{k:v for k,v in r.items() if k in FIELDS[task]} for r in rows]
    if task == "C1":
        response[0]["explanation"] = "The answer follows from the cited account terms." if gold["quote"] else "The account terms do not specify this."
    return response if isinstance(gold, list) else response[0]
