"""Score saved answers and reconcile OpenRouter charges without making model calls."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
import gzip
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import tempfile

from .datasets import external as external_tasks
from .models.ledger import unpacked
from .paths import EVAL_ROOT, contracts_dir
from .scoring import contracts as contract_scorer

TASKS = ("R1", "R2", "C1", "C3", "C6")
DEFAULT_ARMS = tuple(
    f"{model}-{method}-s17"
    for model in ("mini", "frontier")
    for method in ("direct", "fixed", "rlm")
)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def pct(value):
    return f"{value:.1%}" if value is not None else "—"


def lines(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as tmp:
        try:
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            os.unlink(tmp.name)
            raise
    os.replace(tmp.name, path)


def decode_answer(raw):
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    # Accept a single fenced JSON value. Never extract answers from surrounding prose.
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n?```", text, re.I | re.S)
    try:
        return json.loads(fence.group(1) if fence else text)
    except (ValueError, RecursionError):
        return None


def snapshot(path):
    if not path.is_file():
        raise FileNotFoundError(f"No ledger at {path}")
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    ) as con:
        con.row_factory = sqlite3.Row
        con.execute("begin")
        settings = dict(con.execute("select name,value from settings"))
        calls = {}
        # Requests can contain megabytes of document text. No report metric needs that text.
        for record in con.execute(
            "select key,model,provider,role,state,reserve,usd,started,ended,answer from calls"
        ):
            call = dict(record)
            answer = unpacked(call.pop("answer")) if record["answer"] else {}
            call.update(
                usage=answer.get("usage") or {},
                model_served=answer.get("model"),
                provider_served=answer.get("provider"),
                finish=answer.get("finish"),
                native_finish=answer.get("native_finish"),
                tier=answer.get("service_tier"),
            )
            calls[call["key"]] = call
        rows = []
        for record in con.execute(
            "select arm,id,suite,raw,trace,calls,elapsed,error from results order by arm,id"
        ):
            row = dict(record)
            row["trace"] = unpacked(row["trace"]) if row["trace"] else {}
            row["refs"] = unpacked(row.pop("calls")) if record["calls"] else []
            rows.append(row)
        # A retry can replace the item row that first paid for a request. Read its
        # actual seed for attribution without retaining the contract or chat history.
        first_keys = {
            ref["key"] for row in rows for ref in row["refs"] if not ref.get("reused")
        }
        for key, call in calls.items():
            if call["usd"] and key not in first_keys:
                blob = con.execute(
                    "select request from calls where key=?", (key,)
                ).fetchone()[0]
                call["request_seed"] = unpacked(blob).get("seed")
    return settings, calls, rows


def read_scope(root, split, full):
    folder = contracts_dir(root, split)
    catalog = lines(folder / "catalog.jsonl")
    selected = [c for c in catalog if full or c["target_tokens"] <= 131072]
    scope = {"core": {f"{c['id']}/{t}" for c in selected for t in TASKS}}
    withheld = {}
    for item in external_tasks.external_items(root):
        scope.setdefault(item["suite"], set()).add(item["id"])
        reason = item.get("skip_reason") or item.get("withheld")
        if reason:
            withheld[item["id"]] = reason
    for item_id in getattr(external_tasks, "WITHHELD", ()):
        withheld.setdefault(item_id, "withheld")
    eligible = {suite: ids - withheld.keys() for suite, ids in scope.items()}
    return (
        folder,
        selected,
        eligible,
        {
            "split": split,
            "bins": sorted({c["target_tokens"] for c in selected}),
            "selected_questions": sum(map(len, scope.values())),
            "eligible_questions": sum(map(len, eligible.values())),
            "withheld": withheld,
            "excluded_core_questions_by_bin": dict(
                Counter(
                    c["target_tokens"]
                    for c in catalog
                    if c not in selected
                    for _ in TASKS
                )
            ),
            "suites": {
                s: {
                    "selected": len(ids),
                    "eligible": len(eligible[s]),
                    "withheld": len(ids) - len(eligible[s]),
                }
                for s, ids in scope.items()
            },
        },
    )


def core_answers(root, folder, catalog, arms, completed, output):
    verifier = contract_scorer
    gold = {g["id"]: g for g in lines(folder / "private" / "gold.jsonl")}
    evidence = {arm: {} for arm in arms}
    exports = {arm: [] for arm in arms}
    for package in catalog:
        pid = package["id"]
        if not any(f"{pid}/{t}" in completed[a] for a in arms for t in TASKS):
            continue
        with gzip.open(folder / package["path"], "rt", encoding="utf-8") as file:
            docs = {d["document_id"]: d["text"] for d in json.load(file)["documents"]}
        item_gold = gold[pid]
        for task in TASKS:
            uid = f"{pid}/{task}"
            target = item_gold["answers"][task]
            for arm in arms:
                row = completed[arm].get(uid)
                if row is None:
                    continue
                pred = decode_answer(row["raw"])
                score = verifier.score(task, pred, target, docs)
                counts = Counter(
                    completed=1,
                    score_sum=score["score"],
                    fully_correct=int(score["score"] == 1),
                    invalid_format=int(not score["format_valid"]),
                    invalid_quote_answer=int(
                        score["format_valid"] and not score["quotes_valid"]
                    ),
                    tp=score["tp"],
                    fp=score["fp"],
                    fn=score["fn"],
                )
                values = pred if isinstance(pred, list) else [pred]
                for value in values:
                    if isinstance(value, dict) and isinstance(value.get("quote"), str):
                        did = value.get("document_id")
                        counts["quoted_spans"] += 1
                        counts["valid_spans"] += int(
                            isinstance(did, str)
                            and verifier._grounded(docs.get(did), value)
                        )
                if task == "C3":
                    counts.update(
                        severity_correct=score.get("severity_correct", 0),
                        severity_total=score.get("severity_total", 0),
                    )
                    if item_gold["clean_risks"]:
                        counts.update(
                            clean=1,
                            false_flags=int(isinstance(pred, list) and bool(pred)),
                            clean_invalid=int(
                                not score["format_valid"] or not score["quotes_valid"]
                            ),
                        )
                if task == "C6" and item_gold["clean_override"]:
                    counts.update(
                        clean=1,
                        false_accusations=int(
                            isinstance(pred, dict)
                            and pred.get("override_id") is not None
                        ),
                    )
                if task == "C1":
                    expected = target["verdict"] == "not_in_contract"
                    abstain = (
                        isinstance(pred, dict)
                        and pred.get("verdict") == "not_in_contract"
                    )
                    counts.update(
                        abstentions_expected=int(expected),
                        abstentions_predicted=int(abstain),
                        correct_abstentions=int(
                            abstain and expected and score["score"] == 1
                        ),
                    )
                    if "numbers_grounded" in score:
                        counts.update(
                            explanations_checked=1,
                            grounded_numbers=int(score["numbers_grounded"]),
                        )
                evidence[arm][uid] = (task, package["target_tokens"], counts)
                exports[arm].append(
                    json.dumps(
                        {"id": pid, "task": task, "answer": pred}, ensure_ascii=False
                    )
                )
    for arm, records in exports.items():
        write_atomic(
            output / "predictions" / f"{arm}-core.jsonl",
            "".join(r + "\n" for r in records),
        )
    return evidence


def summarize_cell(task, counts, eligible):
    n = counts["completed"]
    cell = dict(
        counts,
        completed=n,
        eligible=eligible,
        mean_score=ratio(counts["score_sum"], n),
        quote_span_validity=ratio(counts["valid_spans"], counts["quoted_spans"]),
    )
    if task in ("R2", "C3"):
        den = 2 * counts["tp"] + counts["fp"] + counts["fn"]
        # Matches the frozen evaluator's zero-denominator rule for an observed group.
        cell["micro_f1"] = (2 * counts["tp"] / den if den else 0.0) if n else None
    if task == "C3":
        cell.update(
            false_flag_rate=ratio(counts["false_flags"], counts["clean"]),
            severity_accuracy=ratio(
                counts["severity_correct"], counts["severity_total"]
            ),
        )
    if task == "C1":
        cell.update(
            abstain_precision=ratio(
                counts["correct_abstentions"], counts["abstentions_predicted"]
            ),
            abstain_recall=ratio(
                counts["correct_abstentions"], counts["abstentions_expected"]
            ),
            explanation_number_grounding=ratio(
                counts["grounded_numbers"], counts["explanations_checked"]
            ),
        )
    if task == "C6":
        cell.update(
            false_accusation_rate=ratio(counts["false_accusations"], counts["clean"])
        )
    return cell


def core_summary(observations, catalog):
    sizes = Counter(c["target_tokens"] for c in catalog)
    cells = defaultdict(Counter)
    totals = defaultdict(Counter)
    for task, size, counts in observations.values():
        cells[size, task].update(counts)
        totals[task].update(counts)
    groups = {
        size: {
            task: summarize_cell(task, cells[size, task], sizes[size]) for task in TASKS
        }
        for size in sorted(sizes)
    }
    by_task = {task: summarize_cell(task, totals[task], len(catalog)) for task in TASKS}
    long = [size for size in sorted(groups) if size >= 32768]
    ready = bool(long) and all(groups[s]["C3"]["completed"] == sizes[s] for s in long)
    headline = (
        sum(groups[s]["C3"]["micro_f1"] for s in long) / len(long) if ready else None
    )
    return {
        "by_task": by_task,
        "by_bin": groups,
        "C3_headline": headline,
        "C3_headline_bins": long,
    }


def usage_counts(call):
    use = call["usage"]
    details = use.get("prompt_tokens_details") or {}
    comp = use.get("completion_tokens_details") or {}
    return Counter(
        prompt_tokens=use.get("prompt_tokens") or 0,
        completion_tokens=use.get("completion_tokens") or 0,
        cache_read_tokens=details.get("cached_tokens") or 0,
        reasoning_tokens=comp.get("reasoning_tokens") or 0,
        reported_reasoning_breakdowns=int(comp.get("reasoning_tokens") is not None),
        reported_cache_breakdowns=int(details.get("cached_tokens") is not None),
        calls_with_usage=int(bool(use)),
        known_usd=call["usd"] or 0,
    )


def duration_stats(values):
    ordered = sorted(v for v in values if v is not None)
    return {
        "count": len(ordered),
        "sum_seconds": sum(ordered),
        "median_seconds": (
            ordered[(len(ordered) - 1) // 2] + ordered[len(ordered) // 2]
        )
        / 2
        if ordered
        else None,
        "p95_seconds": ordered[math.ceil(0.95 * len(ordered)) - 1] if ordered else None,
    }


def infer_owner(call, consumers, protocols, all_registered):
    methods = {
        "map": "fixed",
        "reduce": "fixed",
        "rlm_root": "rlm",
        "rlm_reader": "rlm",
    }
    method = methods.get(call["role"])
    seed = call.get("request_seed")
    if not all_registered or seed is None:
        return None, "unassigned"
    # Consider every recorded arm, including other seeds, splits and report filters.
    # Payloads contain no split identifier. An equal seed in two compatible arms
    # remains ambiguous if the original first-use reference has gone missing.
    candidates = [
        arm
        for arm, p in protocols.items()
        if p["model"] == call["model"]
        and p["seed"] == seed
        and (method is None or p["method"] == method)
    ]
    if len(candidates) != 1:
        return None, "unassigned"
    owner = candidates[0]
    if consumers - {owner}:
        return None, "unassigned"
    if method:
        return owner, "unique_method_role"
    if consumers == {owner}:
        return owner, "sole_consumer"
    return None, "unassigned"


def accounting(calls, rows, arms, eligible_core, protocols):
    measures = {key: usage_counts(c) for key, c in calls.items()}
    users = defaultdict(set)
    owners = {}
    logical = {a: Counter() for a in arms}
    by_role = {a: defaultdict(Counter) for a in arms}
    completed_core_tokens = Counter()
    for row in rows:
        arm = row["arm"]
        for ref in row["refs"]:
            key = ref["key"]
            if key not in calls:
                raise ValueError(f"Missing call {key} referenced by {arm}/{row['id']}")
            users[key].add(arm)
            if not ref.get("reused"):
                if key in owners and owners[key] != arm:
                    raise ValueError(f"Two first owners recorded for call {key}")
                owners[key] = arm
            if arm in logical:
                metrics = measures[key]
                logical[arm].update(metrics)
                logical[arm].update(
                    request_references=1, reused_references=int(bool(ref.get("reused")))
                )
                by_role[arm][ref["role"]].update(metrics)
                by_role[arm][ref["role"]]["request_references"] += 1
                if row["id"] in eligible_core and row["error"] is None:
                    completed_core_tokens[arm] += (
                        metrics["prompt_tokens"] + metrics["completion_tokens"]
                    )
    overall = Counter()
    per_arm = {}
    cost_by_owner = Counter()
    attribution = defaultdict(lambda: defaultdict(Counter))
    inferred_rows = []
    # Legacy diagnostic rows may have no protocol record. References identify the
    # model for that arm, so an unrelated model's costs can still be resolved.
    unregistered = {row["arm"] for row in rows if row["arm"] not in protocols}
    unregistered_models = {arm: set() for arm in unregistered}
    for key, consumers in users.items():
        for arm in consumers & unregistered:
            unregistered_models[arm].add(calls[key]["model"])
    unknown_models = any(not ms for ms in unregistered_models.values())
    unspecified = set().union(*unregistered_models.values())
    physical_roles = defaultdict(Counter)
    physical_models = defaultdict(Counter)
    routes = Counter()
    states = Counter()
    finishes = Counter()
    native_finishes = Counter()
    reservations = Counter()
    unknown_reservations = []
    for key, call in calls.items():
        m = measures[key]
        overall.update(m)
        states[call["state"]] += 1
        physical_roles[call["role"]].update(m)
        physical_roles[call["role"]]["requests"] += 1
        physical_models[call["model"]].update(m)
        physical_models[call["model"]]["requests"] += 1
        paid = bool(call["usd"] and call["usd"] > 0)
        physical_models[call["model"]]["paid_responses"] += int(paid)
        physical_models[call["model"]]["rejected_attempts"] += int(
            call["state"] == "rejected"
        )
        if call["state"] in ("active", "unknown"):
            reservations[call["state"]] += call["reserve"]
        if call["state"] == "unknown":
            unknown_reservations.append(
                {
                    "key": key,
                    "model": call["model"],
                    "role": call["role"],
                    "reserved_usd": call["reserve"],
                }
            )
        if paid:
            owner = owners.get(key)
            basis = "explicit_first_use"
            if owner is None:
                model_registered = (
                    not unknown_models and call["model"] not in unspecified
                )
                owner, basis = infer_owner(
                    call, users.get(key, set()), protocols, model_registered
                )
                inferred_rows.append(
                    {
                        "key": key,
                        "owner": owner,
                        "basis": basis,
                        "role": call["role"],
                        "model": call["model"],
                        "seed": call.get("request_seed"),
                        "consumers": sorted(users.get(key, ())),
                        "usd": call["usd"],
                    }
                )
            attribution[owner][basis].update(responses=1, usd=call["usd"])
            cost_by_owner[owner] += call["usd"]
        if call["finish"]:
            finishes[call["finish"]] += 1
        if call["native_finish"]:
            native_finishes[call["native_finish"]] += 1
        if call["provider_served"]:
            route = f"{call['model_served']} @ {call['provider_served']}"
            if call["tier"]:
                route += " / " + call["tier"]
            routes[route] += 1
    for arm in arms:
        keys = [key for key, u in users.items() if arm in u]
        served = Counter(
            f"{calls[k]['model_served']} @ {calls[k]['provider_served']}"
            for k in keys
            if calls[k]["provider_served"]
        )
        per_arm[arm] = {
            "logical": dict(logical[arm]),
            "logical_by_role": dict(by_role[arm]),
            "unique_referenced_requests": len(keys),
            "referenced_routes": served,
            "referenced_finish_reasons": Counter(
                calls[k]["finish"] for k in keys if calls[k]["finish"]
            ),
            "requests_shared_with_other_arms": sum(len(users[k]) > 1 for k in keys),
            "newly_billed_usd": cost_by_owner[arm],
            "charge_attribution": dict(attribution[arm]),
            "unique_referenced_usd": sum((calls[k]["usd"] or 0) for k in keys),
            "completed_core_logical_tokens": completed_core_tokens[arm],
        }
    durations = [
        c["ended"] - c["started"] for c in calls.values() if c["ended"] is not None
    ]
    other_arms = {
        owner: {"usd": usd, "charge_attribution": dict(attribution[owner])}
        for owner, usd in cost_by_owner.items()
        if owner is not None and owner not in arms
    }
    return {
        "unique_requests": len(calls),
        "paid_responses": sum(bool(c["usd"] and c["usd"] > 0) for c in calls.values()),
        "zero_price_responses": sum(c["usd"] == 0 for c in calls.values()),
        "confirmed_unbilled_rejections": states["rejected"],
        "charges_without_first_use": inferred_rows,
        "states": states,
        "known_billed_usd": overall["known_usd"],
        "billed_to_scored_arms_usd": sum(cost_by_owner[a] for a in arms),
        "billed_to_other_arms_usd": sum(group["usd"] for group in other_arms.values()),
        "other_arm_charges": other_arms,
        "unresolved_reservations_usd": sum(reservations.values()),
        "active_reservations_usd": reservations["active"],
        "unknown_reservations_usd": reservations["unknown"],
        "unknown_reservations": unknown_reservations,
        "unattributed_billed_usd": cost_by_owner[None],
        "shared_across_arms_requests": sum(len(u) > 1 for u in users.values()),
        "without_result_reference": len(calls.keys() - users.keys()),
        "unique_usage": dict(overall),
        "unique_by_role": dict(physical_roles),
        "served_routes": routes,
        "unique_by_model": dict(physical_models),
        "finish_reasons": finishes,
        "native_finish_reasons": native_finishes,
        "provider_call_latency": duration_stats(durations),
        "started_utc": utc(min(c["started"] for c in calls.values()))
        if calls
        else None,
        "last_known_completion_utc": utc(
            max(c["ended"] for c in calls.values() if c["ended"] is not None)
        )
        if durations
        else None,
    }, per_arm


def trace_summary(rows):
    statuses, routes, events = Counter(), Counter(), Counter()
    counters = Counter()
    coverages = []
    peaks = []
    for row in rows:
        trace = row["trace"]
        route = trace.get("route") or trace.get("path") or "unknown"
        routes[route] += 1
        statuses[trace.get("status") or "unknown"] += 1
        if route == "rlm":
            counters.update(
                root_calls=trace.get("root_calls", 0),
                reader_calls=trace.get("reader_calls", 0),
                items_with_reader=int(bool(trace.get("reader_calls"))),
            )
            events.update(
                e["action"] for e in trace.get("events", []) if e.get("action")
            )
            counters["console_errors"] += sum(
                bool(a.get("error"))
                for t in trace.get("turns", [])
                for a in t.get("actions", [])
            )
            if trace.get("coverage") is not None:
                coverages.append(trace["coverage"])
            if trace.get("peak_root_prompt_tokens") is not None:
                peaks.append(trace["peak_root_prompt_tokens"])
    return {
        "completed_by_route": routes,
        "terminal_status": statuses,
        "rlm": dict(counters),
        "rlm_mean_character_coverage": ratio(sum(coverages), len(coverages)),
        "rlm_max_root_prompt_tokens": max(peaks, default=None),
        "rlm_events": events,
        "completed_item_latency": duration_stats(row["elapsed"] for row in rows),
    }


def utc(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat(timespec="seconds")


def score_suite(root, suite, rows, eligible, selected):
    present = {i: rows[i]["raw"] or "" for i in eligible & rows.keys()}
    result = {
        **selected,
        "answered": len(present),
        "missing": len(eligible) - len(present),
        "score": None,
        "observed_score": None,
        "status": "unrun",
    }
    if not present:
        return result
    try:
        scored = external_tasks.score_external(root, suite, present)
    except (ImportError, FileNotFoundError, LookupError) as exc:
        # Dependency failures must be visible; an incomplete scorer cannot issue a zero score.
        return {**result, "status": "scorer_unavailable", "reason": str(exc)[:700]}
    if scored["eligible"] != len(eligible) or scored["answered"] != len(present):
        raise ValueError(
            f"Eligibility mismatch in {suite}: {scored['eligible']}, {scored['answered']}"
        )
    result.update(scored)
    if result["missing"]:
        result.update(status="partial", score=None)
        result.pop(
            "details", None
        )  # Full-denominator breakdowns do not describe the observed subset.
    else:
        result.update(status="complete", observed_score=result["score"])
    return result


def assemble(root, output, split, full, chosen):
    settings, calls, rows = snapshot(output / "ledger.sqlite")
    suffix = ("-full" if full else "") + ("-" + split if split != "test" else "")
    recorded = {r["arm"] for r in rows} | {
        k.removeprefix("protocol/") for k in settings if k.startswith("protocol/")
    }
    arms = tuple(
        dict.fromkeys(
            chosen
            or (
                *(name + suffix for name in DEFAULT_ARMS),
                *(
                    name
                    for name in sorted(recorded)
                    if re.fullmatch(
                        r"(?:mini|frontier)-(?:direct|fixed|rlm)-s-?\d+" + suffix, name
                    )
                ),
            )
        )
    )
    if any(
        not re.fullmatch(r"[A-Za-z0-9_.-]+", arm) or arm in {".", ".."} for arm in arms
    ):
        raise ValueError("Invalid arm name.")
    folder, catalog, eligible, scope = read_scope(root, split, full)
    all_ids = set.union(*eligible.values())
    by_arm = {a: {} for a in arms}
    errors = {a: {} for a in arms}
    outside = Counter()
    for row in rows:
        arm, uid = row["arm"], row["id"]
        if arm not in by_arm:
            continue
        if uid not in eligible.get(row["suite"], set()):
            outside[arm] += 1
            continue
        if row["error"] is not None:
            errors[arm][uid] = row["error"]
        else:
            by_arm[arm][uid] = row
    facts = core_answers(root, folder, catalog, arms, by_arm, output)
    protocols = {
        k.removeprefix("protocol/"): json.loads(v)
        for k, v in settings.items()
        if k.startswith("protocol/")
    }
    cost, arm_cost = accounting(calls, rows, arms, eligible["core"], protocols)
    common = set.intersection(*(set(values) for values in by_arm.values()))
    core_common = common & eligible["core"]
    reports = {}
    for arm in arms:
        done = by_arm[arm]
        missing = all_ids - done.keys()
        core = core_summary(facts[arm], catalog)
        resources = arm_cost[arm]
        correct = sum(item[2]["fully_correct"] for item in facts[arm].values())
        resources["logical_tokens_per_fully_correct_core_answer"] = ratio(
            resources["completed_core_logical_tokens"], correct
        )
        external = {
            s: score_suite(root, s, done, ids, scope["suites"][s])
            for s, ids in eligible.items()
            if s != "core"
        }
        reports[arm] = {
            "protocol": json.loads(settings["protocol/" + arm])
            if "protocol/" + arm in settings
            else None,
            "completed": len(done),
            "eligible": len(all_ids),
            "missing": len(missing),
            "attempts_with_error": len(errors[arm]),
            "no_result": len(missing - errors[arm].keys()),
            "error_by_item": errors[arm],
            "missing_ids": sorted(missing),
            "outside_report_scope": outside[arm],
            "core": core,
            "external": external,
            "execution": trace_summary(done.values()),
            "cost": resources,
        }
    matched = {
        "eligible": len(all_ids),
        "completed_in_every_arm": len(common),
        "completed_in_every_arm_by_suite": {
            s: len(common & ids) for s, ids in eligible.items()
        },
        "core_task_means_on_common_items": {},
    }
    for arm in arms:
        grouped = defaultdict(Counter)
        for uid in core_common:
            task, size, counts = facts[arm][uid]
            grouped[task].update(counts)
        matched["core_task_means_on_common_items"][arm] = {
            t: {
                "count": grouped[t]["completed"],
                "mean_score": ratio(grouped[t]["score_sum"], grouped[t]["completed"]),
            }
            for t in TASKS
        }
    matched["by_model_pair"] = {}
    for base_arm in arms:
        if not base_arm.startswith("mini-"):
            continue
        other_arm = "frontier-" + base_arm[len("mini-") :]
        if other_arm not in by_arm:
            continue
        common_pair = by_arm[base_arm].keys() & by_arm[other_arm].keys()
        pair = {
            "arms": [base_arm, other_arm],
            "completed_in_both": len(common_pair),
            "completed_in_both_by_suite": {
                s: len(common_pair & ids) for s, ids in eligible.items()
            },
            "core": {},
            "external": {},
        }
        matched["by_model_pair"][base_arm[len("mini-") :]] = pair
        for arm in (base_arm, other_arm):
            common_core = {
                uid: fact for uid, fact in facts[arm].items() if uid in common_pair
            }
            pair["core"][arm] = core_summary(common_core, catalog)
            pair["external"][arm] = {}
            for suite, ids in eligible.items():
                if suite == "core":
                    continue
                supplied = common_pair & ids
                ext = reports[arm]["external"][suite]
                if supplied and len(supplied) < ext["answered"]:
                    ext = score_suite(
                        root,
                        suite,
                        {uid: by_arm[arm][uid] for uid in supplied},
                        ids,
                        scope["suites"][suite],
                    )
                pair["external"][arm][suite] = {
                    "completed": len(supplied),
                    "eligible": len(ids),
                    "observed_score": ext.get("observed_score") if supplied else None,
                }
    return {
        "as_of_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope": scope,
        "comparison": matched,
        "budget_limit_usd": float(settings["cap"]),
        "billing": cost,
        "arms": reports,
    }


def markdown(report):
    scope, billing = report["scope"], report["billing"]
    out = [
        "# Model evaluation",
        "",
        f"Ledger snapshot {report['as_of_utc']}.",
        f"The {scope['split']} selection contains {scope['selected_questions']:,} questions. "
        f"{scope['eligible_questions']:,} are eligible per method and {len(scope['withheld'])} are withheld.",
        "",
        f"OpenRouter reported **${billing['known_billed_usd']:.6f}** for {billing['paid_responses']:,} paid responses. "
        f"The ledger contains {billing['unique_requests']:,} request records, including "
        f"{billing['confirmed_unbilled_rejections']:,} confirmed unbilled rejections. "
        f"Active requests hold ${billing['active_reservations_usd']:.6f} and requests with an unknown outcome hold ${billing['unknown_reservations_usd']:.6f}. "
        f"Unassigned charges total ${billing['unattributed_billed_usd']:.6f}.",
        "",
        "A missing item has no completed model result. A model that finished with an invalid or empty answer receives its verifier score. "
        "A dash means the measurement is unavailable. Each score below uses the completed items shown for that method.",
        "",
        "| Method | Completed / eligible | Attempt errors | Logical calls | Newly billed | Cost of logical calls |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, arm in report["arms"].items():
        c = arm["cost"]
        out.append(
            f"| {name} | {arm['completed']:,} / {arm['eligible']:,} | {arm['attempts_with_error']:,} | "
            f"{c['logical'].get('request_references', 0):,} | ${c['newly_billed_usd']:.6f} | "
            f"${c['logical'].get('known_usd', 0):.6f} |"
        )
    if billing["other_arm_charges"]:
        out.extend(
            [
                "",
                "| Other runs outside the score comparison | Billed |",
                "| --- | ---: |",
            ]
        )
        for name, charges in sorted(billing["other_arm_charges"].items()):
            out.append(f"| {name} | ${charges['usd']:.6f} |")
    out += [
        "",
        "Newly billed charges count each response once. The report uses the recorded first caller. When that record is missing, it identifies a unique method from the model, sampling seed, reader role and registered runs, or uses the sole compatible consumer. "
        "The JSON report lists each inferred assignment and each unassigned charge. Logical cost assigns the recorded price to each use of a response, including a reuse. "
        "Adding logical costs across methods counts shared calls more than once. The shared ledger gives the total spent. "
        f"{report['comparison']['completed_in_every_arm']:,} eligible questions have a completed result in every listed method.",
    ]
    pairs = report["comparison"]["by_model_pair"]
    if pairs:
        out.extend(
            [
                "",
                "| Method and seed | Questions completed by both models | Eligible |",
                "| --- | ---: | ---: |",
            ]
        )
        for label, pair in pairs.items():
            out.append(
                f"| {label} | {pair['completed_in_both']:,} | {scope['eligible_questions']:,} |"
            )
        out.append(
            "\nThe JSON comparison scores both models on the same finished questions for each method and seed."
        )
    excluded = scope["excluded_core_questions_by_bin"]
    if excluded:
        out += [
            "",
            "The selected run excludes "
            + ", ".join(
                f"{n} core questions at {int(b) // 1024}k" for b, n in excluded.items()
            )
            + ".",
        ]
    out += [
        "",
        "Each contract package has five questions. R1 asks for a deadline. R2 asks for all fees. C1 asks for a supported verdict or an abstention. "
        "C3 asks for contract risks and C6 asks which amendment controls. An exact answer needs the correct value or verdict and supporting text where required. "
        "F1 gives credit for matching findings and penalizes extra and missing findings. C3 pools findings in each length group.",
    ]
    for name, arm in report["arms"].items():
        core = arm["core"]
        out.extend(
            [
                "",
                f"## {name}",
                "",
                "| Context | R1 exact | R2 mean F1 | C1 exact | C3 micro F1 | C6 exact |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for size, group in core["by_bin"].items():
            cells = [
                f"{pct(group[t]['micro_f1' if t == 'C3' else 'mean_score'])} ({group[t]['completed']}/{group[t]['eligible']})"
                for t in TASKS
            ]
            out.append(f"| {int(size) // 1024}k | " + " | ".join(cells) + " |")
        bins = " and ".join(f"{int(s) // 1024}k" for s in core["C3_headline_bins"])
        a = core["by_task"]
        c3, c1, c6 = a["C3"], a["C1"], a["C6"]
        out += [
            "",
            f"**C3 headline ({bins})** {pct(core['C3_headline'])}. This is the equal-weight mean of per-bin micro F1 after every selected long-bin C3 item finishes.",
            "",
            f"C3 false flags on clean contracts {pct(c3['false_flag_rate'])} ({c3.get('false_flags', 0)}/{c3.get('clean', 0)}). "
            f"C3 severity accuracy {pct(c3['severity_accuracy'])}. C6 false accusations on clean contracts "
            f"{pct(c6['false_accusation_rate'])} ({c6.get('false_accusations', 0)}/{c6.get('clean', 0)}). "
            f"C1 abstention precision {pct(c1['abstain_precision'])} and recall {pct(c1['abstain_recall'])}.",
            "",
            "| Public benchmark | Completed / eligible | Score | Status |",
            "| --- | ---: | ---: | --- |",
        ]
        for suite, ext in arm["external"].items():
            score = (
                ext["observed_score"] if ext["status"] == "partial" else ext["score"]
            )
            out.append(
                f"| {suite} | {ext['answered']}/{ext['eligible']} | {pct(score)} | {ext['status']} |"
            )
        tr = arm["execution"]
        roles = (
            ", ".join(f"{k} {v}" for k, v in sorted(tr["completed_by_route"].items()))
            or "none"
        )
        finishes = (
            ", ".join(f"{k} {v}" for k, v in sorted(tr["terminal_status"].items()))
            or "none"
        )
        out.extend(
            [
                "",
                f"Completed routes include {roles}. Terminal outcomes include {finishes}. "
                f"The RLM issued {tr['rlm'].get('reader_calls', 0)} reader calls on completed items.",
            ]
        )
    out.extend(
        [
            "",
            "The JSON report gives per-bin counts, usage and latency. The predictions directory contains decoded core answers. "
            "The ledger retains original response text, traces, provider charges and call references.",
            "",
        ]
    )
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-root", type=Path, default=EVAL_ROOT, help="Eval directory (holds data/)."
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Directory containing ledger.sqlite."
    )
    parser.add_argument("--split", choices=["dev", "test", "fresh"], default="test")
    parser.add_argument(
        "--full", action="store_true", help="Include 512k core packages."
    )
    parser.add_argument(
        "--arm",
        action="append",
        help="Limit the comparison to these arm names. Repeat for each arm.",
    )
    args = parser.parse_args()
    result = assemble(
        args.eval_root.resolve(), args.output.resolve(), args.split, args.full, args.arm
    )
    write_atomic(args.output / "report.md", markdown(result))
    write_atomic(
        args.output / "report.json",
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )
    print(
        f"Saved {args.output / 'report.json'}. Confirmed spend ${result['billing']['known_billed_usd']:.6f}."
    )


if __name__ == "__main__":
    main()
