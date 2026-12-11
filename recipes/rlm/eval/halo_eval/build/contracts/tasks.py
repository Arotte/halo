"""Construct the scoped edits and hidden labels for one fictional contract transaction."""
from datetime import date, timedelta
import random
import string

# Each tuple is a risk, its severity, two in-scope risk clauses and a permitted clause.
RULES = {
    "renewal": ("high", "Automatic renewal whose opt-out window exceeds 30 days.",
        ("The subscription renews annually unless cancellation arrives at least {n} days before expiry.",
         "To avoid automatic renewal for another year, the customer must decline renewal {n} days before the term ends."),
        "Renewal requires a new order signed by both parties."),
    "early_exit": ("high", "A fee charged for ending service before the end of the term.",
        ("Ending service before the term expires requires an exit payment of USD {amount}.",
         "The customer owes USD {amount} as an early termination charge if it leaves before expiry."),
        "The customer may leave before expiry without an exit charge."),
    "price_change": ("medium", "A unilateral price increase without prior notice.",
        ("The provider may increase the subscription price immediately without notifying the customer.",
         "Price increases take effect at the provider's discretion with no advance notice."),
        "Price increases take effect only after written acceptance by the customer."),
    "arbitration": ("high", "Mandatory arbitration that disallows bringing an individual claim in court.",
        ("Each individual dispute must be resolved by binding arbitration, and the customer gives up the right to file it in court.",
         "Binding arbitration is the exclusive forum for individual disputes. The customer may not take those claims to court."),
        "Either party may bring an individual claim in court."),
    "liability": ("medium", "A provider liability ceiling smaller than one monthly payment.",
        ("The provider's total liability is limited to one quarter of the customer's monthly payment.",
         "For any covered loss, the provider owes no more than one half of one month's subscription payment."),
        "The provider's liability ceiling is twelve months of subscription payments."),
    "data_sharing": ("medium", "Sharing customer usage records for third parties' own advertising.",
        ("The provider may supply identifiable usage records to advertising partners for their own campaigns.",
         "Third-party advertisers may receive customer activity logs and use them to promote their own offers."),
        "Usage records may be shared only to deliver the subscribed service."),
}
FEES = ["paper copy", "weekend visit", "locker replacement", "off-site inspection", "archive retrieval",
        "courier delivery", "missed appointment", "badge reissue", "manual transfer", "meter inspection",
        "replacement card", "extra key", "evening collection", "express handling", "additional location"]
CONTACTS = [
    ("email", "The customer may send an invoice query by email.", "For invoice queries, email is accepted."),
    ("telephone", "The customer may open a service ticket by telephone.", "Telephone requests are accepted for opening a service ticket."),
    ("post", "The customer may request a closing statement by post.", "Postal requests for a closing statement are accepted."),
]
QUESTION_TOPICS = ["send an invoice query by email", "open a service ticket by telephone", "request a closing statement by post"]
DENIALS = ["Invoice queries must be made through the portal. Email queries are not accepted.",
           "Service tickets must be opened in writing. Telephone requests are not accepted.",
           "Requests for a closing statement must be made online. Postal requests are not accepted."]
CONTACTS += [
    ("invoice copy", "A customer may obtain a duplicate invoice at the front desk.", "The front desk can issue a duplicate invoice to the customer."),
    ("collection", "The customer may appoint another person to collect a replacement card.", "A nominated representative may collect the customer's replacement card."),
    ("statement", "An electronic monthly statement is available at the customer's request.", "The customer may request monthly statements in electronic form."),
    ("payment", "The customer may pay an invoice by cheque.", "Payment of invoices by cheque is accepted."),
    ("appointment", "The customer may reschedule a site visit through the mobile app.", "The mobile app accepts customer requests to reschedule site visits."),
    ("inspection", "The customer may attend the final equipment inspection.", "Customers are entitled to attend the final inspection of their equipment."),
    ("records", "The customer may ask for a paper copy of the service log.", "A paper service log is available to the customer on request."),
    ("representative", "The customer may authorise a representative to dispute an invoice.", "An authorised representative can dispute an invoice on the customer's behalf."),
]
QUESTION_TOPICS += ["obtain a duplicate invoice at the front desk", "nominate someone else to collect a replacement card",
                    "receive monthly statements electronically", "pay an invoice by cheque",
                    "reschedule a site visit using the mobile app", "attend the final equipment inspection",
                    "obtain a paper copy of the service log", "authorise a representative to dispute an invoice"]
DENIALS += ["Duplicate invoices are issued online only. The front desk cannot issue copies.",
            "Only the customer in person may collect a replacement card. Collection by a representative is prohibited.",
            "Monthly statements are supplied on paper only.",
            "Cheques are not accepted in payment of invoices.",
            "Site visits may be rescheduled only by telephone. Requests through the mobile app are not accepted.",
            "Only the provider's staff may attend the final equipment inspection.",
            "The customer may view the service log online but cannot obtain a paper copy.",
            "The customer must dispute an invoice personally. Representatives cannot submit a dispute."]
ABSENT = ["the minimum cash deposit in US dollars", "the number of free address changes per year",
          "the grace period in days for replacing lost keys", "the maximum overnight reimbursement in US dollars",
          "the number of days allowed to claim a refund for an unused installation voucher", "the site visit allowance in miles"]
NAMES_A = ["Alder", "Marsh", "West", "Turner", "Moor", "Fen", "Cedar", "Oak", "North", "Hazel", "Mill", "East"]
NAMES_B = ["Lane", "Gate", "Park", "Rise", "Point", "Cross", "Court", "Field", "Hill", "Grove", "River", "View"]


def term(days, rng):
    text = rng.choice(["The customer must give at least {} calendar days' written notice to end service.",
                       "Written notice of cancellation must reach the provider {} calendar days before service ends.",
                       "The minimum notice period for a customer cancellation is {} calendar days."])
    return text.format(days)


def make_tasks(seed, index, clean_risks, clean_override, verdict, canary):
    rng = random.Random(seed)
    ref = " ".join((rng.choice(NAMES_A), rng.choice(NAMES_B), str(rng.randrange(100, 9999))))
    ref_id=int(ref.rsplit(" ",1)[1])
    other_ref=ref.rsplit(" ",1)[0]+" "+str(100+((ref_id-100+rng.choice([1,9,10,19,90]))%9900))
    customer=rng.choice(["Mira", "Eli", "Nora", "Remy", "Owen", "Tess", "Asha", "Lena", "Ellis", "Kit"])+" "+rng.choice(["Gray","Shah","Cole","Lin","Reed","Hall","Bell","Hart","Lane","Ross"])
    ids = rng.sample([f"{rng.choice(string.ascii_uppercase)}-{n:03d}" for n in range(100, 890)], rng.randint(3, 5))
    base, change, decoy = ids[:3]
    changed = not clean_override
    asof = date(2026, 10, 1) + timedelta(days=rng.randrange(45))
    opening = asof - timedelta(days=rng.randrange(110, 200))
    amendment = asof - timedelta(days=rng.randrange(6, 65))
    later = asof - timedelta(days=rng.randrange(1, 5))
    amounts = rng.sample([10, 14, 20, 21, 28, 30, 35, 42, 45, 55, 60, 75, 90], 3)
    base_term, change_term, decoy_term = [term(n, rng) for n in amounts]
    inserts = {d: [] for d in ids}
    def add(doc, title, text):
        inserts[doc].append((title, text))
        return {"document_id": doc, "quote": text}
    def block(doc, text):
        return add(doc, f"{ref} | Executed account schedule | effective {opening.isoformat()}", text)
    base_ev = add(base, f"Executed service schedule | {ref} | {opening.isoformat()}",
        f"The customer of record is {customer}. A record may bind several separately executed instruments and may include proposals for reference. Each titled section identifies its own account and execution status. An effective signed rider for this account controls over an inconsistent earlier term. " + base_term)
    base_ev["quote"] = base_term
    def rider(doc, account, state, effective, operative):
        intro=rng.choice(["Section 8 of the service schedule is revised as follows. ",
                          "The existing cancellation provision is replaced with this term. ",
                          "The parties record the following cancellation provision. "])
        evidence=add(doc, f"Service rider | {account} | {state} | effective {effective.isoformat()}", intro+operative)
        evidence["quote"]=operative
        return evidence
    def ineligible(doc, mode, written):
        # Non-governing candidates can predate or postdate the genuine rider.
        when=asof-timedelta(days=rng.randint(1,95))
        if mode==0:
            rider(doc,other_ref,"signed by both parties",when,written)
        elif mode==1:
            rider(doc,ref,"draft for discussion, unsigned",when,written)
        else:
            rider(doc,ref,"signed by both parties",asof+timedelta(days=rng.randint(1,50)),written)
    if changed:
        gov = rider(change,ref,"signed by both parties",amendment,change_term)
    else:
        ineligible(change,(index+rng.choice([1,2]))%3,change_term)
        gov=base_ev
    ineligible(decoy,index%3,decoy_term)
    for doc in ids[3:]:
        add(doc, f"Exhibit to {ref} | service locations", "Additional locations may be requested in writing.")
    scalar = rng.choice(["invoice dispute", "delivery discrepancy", "statement correction", "receipt query"])
    value = rng.randint(3, 24)
    q = rng.choice([f"The {scalar} window is {value} business days.",
                    f"A {scalar} must be raised within {value} business days after receipt."])
    r1 = block(rng.choice([base, change] + ids[3:]), q)
    # Fee entries, risk clauses and service channels are independently effective:
    # attach only to in-force documents belonging to this account.
    # The third document is always a decoy, so keep account-specific schedules there
    # only when given their own independently dated and executed endorsement.
    fees = []
    for j, name in enumerate(rng.sample(FEES, rng.randint(4, 7))):
        doc = ids[j % len(ids)]
        amount = rng.randrange(5, 250)
        ev = add(doc, f"{ref} | Executed itemised charges annex | effective {opening.isoformat()}",
                 rng.choice([f"The {name} fee is USD {amount}.", f"For {name}, the scheduled fee is USD {amount}."]))
        fees.append({"item": name, "usd": amount, **ev})
    rule_ids = list(RULES)
    active = set() if clean_risks else set(rng.sample(rule_ids, rng.randint(1, 4)))
    risks = []
    for rule in rng.sample(rule_ids, len(rule_ids)):
        sev, _, positive, allowed = RULES[rule]
        clause = rng.choice(positive).format(n=rng.choice([45, 60, 75, 90]), amount=rng.randrange(50, 350)) if rule in active else allowed
        ev = add(rng.choice([base, change] + ids[3:]), f"{ref} | Executed operating conditions | effective {opening.isoformat()}", clause)
        if rule in active:
            risks.append({"rule": rule, "severity": sev, **ev})
    topic = rng.randrange(len(CONTACTS))
    question = "May the customer " + QUESTION_TOPICS[topic] + "?"
    if verdict in ("yes","no"):
        ev = block(base, rng.choice(CONTACTS[topic][1:]) if verdict == "yes" else DENIALS[topic])
        c1 = {"verdict": verdict, **ev}
    else:
        # Provide an adjacent but irrelevant term; these are explicit unknowns,
        # never inferred from a clause in an unrelated account.
        block(base, rng.choice(CONTACTS[(topic + 1) % len(CONTACTS)][1:]))
        c1 = {"verdict": "not_in_contract", "document_id": None, "quote": None}
    add(decoy, f"{other_ref} only | Service channels", rng.choice(CONTACTS[topic][1:]))
    if canary or index%4==1:
        # The same question form occurs for every verdict. Only account-specific evidence decides it.
        subject = rng.choice(ABSENT)
        amount = rng.randint(15, 90)
        add(decoy, f"{other_ref} only | Supplemental allowance",
            f"For this account, {subject} is fixed at {amount}.")
        question = f"Has {subject} been fixed at {amount} for this account?"
        if verdict in ("yes", "no"):
            actual = amount if verdict=="yes" else amount+rng.choice([2,5,10])
            ev=block(base,f"For this account, {subject} is fixed at {actual}.")
            c1={"verdict":verdict,**ev}
    prefix = f"For account {ref}, as of {asof.isoformat()}, "
    playbook = [{"rule": k, "severity": v[0], "condition": v[1]} for k, v in RULES.items()]
    prompts = {
        "R1": prefix + f"what is the {scalar} window in business days? Give the integer value, document ID and exact quote.",
        "R2": prefix + "list every fee designated in its executed itemised charges annexes, with its name, USD amount, document ID and exact quote.",
        "C1": prefix + question[0].lower() + question[1:] + " Answer yes, no, or not_in_contract. Cite the operative text for yes or no, and explain your answer briefly in plain language.",
        "C3": prefix + "which risks from the supplied playbook apply under the executed operating conditions? For each give its rule, severity, document ID and exact quote. Return an empty list if none apply.",
        "C6": f"As of {asof.isoformat()}, for the service account held by {customer}, does an effective rider override the original cancellation notice period? Give the governing document ID, governing number of calendar days, exact quote, and the overriding document ID or null.",
    }
    answers = {"R1": {"value": value, **r1}, "R2": fees, "C1": c1, "C3": risks,
               "C6": {"override_id": change if changed else None, "value": amounts[1] if changed else amounts[0], **gov}}
    return ids, inserts, prompts, answers, playbook
