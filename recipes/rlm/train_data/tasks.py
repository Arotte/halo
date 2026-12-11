"""Plant one fictional contract (training wording only) and its hidden answers.

This mirrors eval/halo_eval/build/contracts/tasks.py: the same five tasks, the same answer
fields and the same traps (an unsigned draft, a rider for another account, a rider dated
after the as-of date, a decoy document with another account's terms). The difference is
the text: every sentence comes from train_data/bank.py, the contract type varies, the
playbook varies, and the question wording varies. The answers keep the evaluation's
format, so the evaluation scorer (halo_eval.scoring.contracts) grades them unchanged.
"""

from datetime import date, timedelta
import random
import re
import string

from . import bank

EXECUTED = ["Executed", "Signed", "In force"]


def fill(template, **values):
    """Format a bank sentence and capitalise the start of each sentence."""
    text = template.format(**values)
    return re.sub(r"(^|[.;:!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)


def playbook_for(active, rng, ctype):
    """The rules shown to the model: every active rule plus some inactive ones."""
    others = [r for r in bank.RULES if r not in active]
    shown = set(active) | set(rng.sample(others, rng.randint(max(0, 4 - len(active)), min(len(others), 7))))
    order = sorted(shown, key=lambda r: rng.random())
    return [{"rule": r, "severity": bank.RULES[r]["severity"],
             "condition": fill(rng.choice(bank.RULES[r]["conditions"]), **ctype)} for r in order]


def make_train_tasks(seed, index, clean_risks, clean_override, verdict, canary):
    rng = random.Random(seed)
    kind = rng.choice(sorted(bank.CONTRACT_TYPES))
    ctype = bank.CONTRACT_TYPES[kind]
    words = {"party": ctype["party"], "customer": ctype["customer"], "thing": ctype["thing"]}
    executed = rng.choice(EXECUTED)
    ref = " ".join((rng.choice(bank.NAMES_A), rng.choice(bank.NAMES_B), str(rng.randrange(100, 9999))))
    ref_id = int(ref.rsplit(" ", 1)[1])
    other_ref = ref.rsplit(" ", 1)[0] + " " + str(100 + ((ref_id - 100 + rng.choice([1, 9, 10, 19, 90])) % 9900))
    name = rng.choice(bank.FIRST) + " " + rng.choice(bank.LAST)
    ids = rng.sample([f"{rng.choice(string.ascii_uppercase)}-{n:03d}" for n in range(100, 890)], rng.randint(3, 5))
    base, change, decoy = ids[:3]
    changed = not clean_override
    asof = date(2026, 10, 1) + timedelta(days=rng.randrange(60))
    opening = asof - timedelta(days=rng.randrange(110, 200))
    amendment = asof - timedelta(days=rng.randrange(6, 65))
    days = rng.sample([7, 10, 14, 21, 28, 30, 31, 45, 56, 60, 90], 3)
    base_term, change_term, decoy_term = [fill(rng.choice(bank.NOTICE_FORMS), days=d, **words) for d in days]
    inserts = {d: [] for d in ids}

    def add(doc, title, text):
        inserts[doc].append((title, text))
        return {"document_id": doc, "quote": text}

    def block(doc, text):
        return add(doc, f"{ref} | {executed} {ctype['schedule'].lower()} | effective {opening.isoformat()}", text)

    base_ev = add(base, f"{executed} {ctype['schedule'].lower()} | {ref} | {opening.isoformat()}",
                  f"This {ctype['thing']} is held by {name}. A record may contain several separately signed "
                  f"documents and some proposals kept for reference. Each titled section names its own account "
                  f"and signing status. A signed amendment for this account that is in effect replaces an "
                  f"earlier inconsistent term. " + base_term)
    base_ev["quote"] = base_term

    def rider(doc, account, state, effective, operative):
        evidence = add(doc, f"{ctype['rider']} | {account} | {state} | effective {effective.isoformat()}",
                       rng.choice(bank.RIDER_INTROS) + operative)
        evidence["quote"] = operative
        return evidence

    def ineligible(doc, mode, written):
        # The same three traps as the evaluation: another account, unsigned draft, future date.
        when = asof - timedelta(days=rng.randint(1, 95))
        if mode == 0:
            rider(doc, other_ref, rng.choice(["signed by both parties", "executed by both parties"]), when, written)
        elif mode == 1:
            rider(doc, ref, rng.choice(["draft for discussion, unsigned", "proposal only, not signed"]), when, written)
        else:
            rider(doc, ref, "signed by both parties", asof + timedelta(days=rng.randint(1, 50)), written)

    if changed:
        gov = rider(change, ref, rng.choice(["signed by both parties", "executed by both parties"]), amendment, change_term)
    else:
        ineligible(change, (index + rng.choice([1, 2])) % 3, change_term)
        gov = base_ev
    ineligible(decoy, index % 3, decoy_term)
    for doc in ids[3:]:
        add(doc, f"Annex to {ref} | locations", f"{fill('{party}', **words)} may add further locations by written notice.")

    # R1: one business-day window.
    scalar = rng.choice(bank.SCALARS)
    value = rng.randint(3, 24)
    r1 = block(rng.choice([base, change] + ids[3:]), fill(rng.choice(bank.SCALAR_FORMS), scalar=scalar, value=value, **words))

    # R2: the fee schedule.
    fees = []
    for j, item in enumerate(rng.sample(bank.FEES[kind] + bank.GENERIC_FEES, rng.randint(4, 7))):
        doc = ids[j % len(ids)]
        usd = rng.randrange(5, 250)
        ev = add(doc, f"{ref} | {executed} charges schedule | effective {opening.isoformat()}",
                 fill(rng.choice(bank.FEE_FORMS), item=item, usd=usd, **words))
        fees.append({"item": item, "usd": usd, **ev})

    # C3: active risks among the playbook rules.
    rule_ids = list(bank.RULES)
    active = set() if clean_risks else set(rng.sample(rule_ids, rng.randint(1, 4)))
    playbook = playbook_for(active, rng, words)
    risks = []
    for entry in playbook:
        rule = bank.RULES[entry["rule"]]
        values = dict(words, n=rng.choice(rule.get("n", [60])), amount=rng.choice(rule.get("amount", [100])))
        is_active = entry["rule"] in active
        clause = fill(rng.choice(rule["risk"] if is_active else rule["permitted"]), **values)
        ev = add(rng.choice([base, change] + ids[3:]), f"{ref} | {executed} operating terms | effective {opening.isoformat()}", clause)
        if is_active:
            risks.append({"rule": entry["rule"], "severity": rule["severity"], **ev})

    # C1: a yes / no / not-stated question about one permission.
    fitting = [t for t in bank.TOPICS if t[3] is None or kind in t[3]]
    topic, near = rng.sample(fitting, 2)
    words_q, allows, refuses, _ = topic
    question = fill("May {customer} " + words_q + "?", **words)
    if verdict in ("yes", "no"):
        text = fill(rng.choice(allows), **words) if verdict == "yes" else fill(refuses, **words)
        c1 = {"verdict": verdict, **block(base, text)}
    else:
        # A nearby but irrelevant permission. The answer is not in the contract.
        block(base, fill(rng.choice(near[1]), **words))
        c1 = {"verdict": "not_in_contract", "document_id": None, "quote": None}
    add(decoy, f"{other_ref} only | Permissions", fill(rng.choice(allows), **words))
    if canary or index % 4 == 1:
        subject = rng.choice(bank.ABSENT)
        amount = rng.randint(15, 90)
        add(decoy, f"{other_ref} only | Supplementary terms", f"For this account, {subject} is set at {amount}.")
        question = f"Has {subject} been set at {amount} for this account?"
        if verdict in ("yes", "no"):
            actual = amount if verdict == "yes" else amount + rng.choice([2, 5, 10])
            c1 = {"verdict": verdict, **block(base, f"For this account, {subject} is set at {actual}.")}

    prefix = f"For account {ref}, as of {asof.isoformat()}, "
    forms = {task: rng.choice(options) for task, options in bank.QUESTIONS.items()}
    prompts = {
        "R1": forms["R1"].format(prefix=prefix, scalar=scalar),
        "R2": forms["R2"].format(prefix=prefix),
        "C1": forms["C1"].format(prefix=prefix, question=question[0].lower() + question[1:]),
        "C3": forms["C3"].format(prefix=prefix),
        "C6": forms["C6"].format(asof=asof.isoformat(), thing=ctype["thing"], name=name),
    }
    answers = {"R1": {"value": value, **r1}, "R2": fees, "C1": c1, "C3": risks,
               "C6": {"override_id": change if changed else None, "value": days[1] if changed else days[0], **gov}}
    return ids, inserts, prompts, answers, playbook, kind
