"""The training-only wording bank for the fictional contract inside each training package.

The evaluation generator (eval/halo_eval/build/contracts/tasks.py) has a small fixed set of
sentences. Dev, test and fresh all use them. Training must not use them: if it did, a
higher test score could come from memorised sentences instead of the reading skill.

Everything in this file is new wording. tests/test_bank.py checks that no sentence here
is one of the evaluation sentences. Placeholders: {n} days, {amount} USD, {party} and
{customer} come from the contract type (see CONTRACT_TYPES).
"""

# --- Contract types -------------------------------------------------------------------
# The evaluation contract is always a generic service subscription. Training also writes
# the fictional contract as a lease, a gym membership, a phone plan and so on. Each type
# names its two parties and its schedule. "party" is the provider side and "customer" the
# person who signs.
CONTRACT_TYPES = {
    "subscription": {"party": "the provider", "customer": "the subscriber", "thing": "subscription",
                     "schedule": "Subscription terms", "rider": "Subscription amendment"},
    "lease": {"party": "the landlord", "customer": "the tenant", "thing": "tenancy",
              "schedule": "Tenancy agreement", "rider": "Tenancy variation"},
    "gym": {"party": "the club", "customer": "the member", "thing": "membership",
            "schedule": "Membership agreement", "rider": "Membership variation"},
    "phone": {"party": "the carrier", "customer": "the account holder", "thing": "mobile plan",
              "schedule": "Mobile plan terms", "rider": "Plan change notice"},
    "freelance": {"party": "the client", "customer": "the contractor", "thing": "engagement",
                  "schedule": "Statement of work", "rider": "Change order"},
    "software": {"party": "the vendor", "customer": "the licensee", "thing": "licence",
                 "schedule": "Licence terms", "rider": "Licence addendum"},
    "storage": {"party": "the facility", "customer": "the occupant", "thing": "storage rental",
                "schedule": "Storage rental agreement", "rider": "Rental addendum"},
    "energy": {"party": "the supplier", "customer": "the account holder", "thing": "energy supply",
               "schedule": "Supply contract", "rider": "Supply variation"},
}

# --- Risk rules (task C3) ---------------------------------------------------------------
# Each rule: severity, two ways to state the playbook condition, sentences where the risk
# applies, and permitted sentences where it does not. Permitted sentences include near
# misses (for example a 14-day opt-out window, which the renewal rule allows), so the
# model has to read the condition and not only spot a topic.
# The first six rule IDs are the evaluation's IDs, with new wording only.
RULES = {
    "renewal": {
        "severity": "high",
        "conditions": ["The term renews by itself and the opt-out window is longer than 30 days.",
                       "Automatic renewal that needs notice more than 30 days ahead to stop."],
        "risk": ["Unless {customer} objects in writing at least {n} days before the anniversary, the {thing} continues for a further twelve months.",
                 "The {thing} rolls over for another full term; to stop this, {customer} must give notice no later than {n} days before the current term ends.",
                 "A further one-year term starts automatically unless notice of non-renewal reaches {party} {n} days before expiry.",
                 "Each term extends by itself for one year, and the deadline to opt out falls {n} days before the end of the term.",
                 "{customer} is renewed for successive annual periods unless {customer} cancels at least {n} days prior to the renewal date.",
                 "Renewal is automatic. The last day to refuse renewal is {n} days before the term expires."],
        "permitted": ["The {thing} ends at the close of the term unless both parties sign a renewal.",
                      "Unless {customer} chooses to renew, the {thing} simply expires at the end of the term.",
                      "The {thing} renews each year unless {customer} cancels at least 14 days before the renewal date.",
                      "Automatic renewal applies, but {customer} may opt out up to 7 days before the term ends."],
        "n": [40, 45, 50, 60, 75, 90, 120],
    },
    "early_exit": {
        "severity": "high",
        "conditions": ["A charge for ending the contract before the term is over.",
                       "{customer} must pay a fee to leave before the end of the term."],
        "risk": ["If {customer} ends the {thing} before the term is complete, {customer} must pay a termination fee of USD {amount}.",
                 "Leaving before the end of the minimum term costs USD {amount}.",
                 "An early cancellation fee of USD {amount} applies when the {thing} ends before its expiry date.",
                 "{customer} owes {party} USD {amount} if {customer} terminates during the minimum period.",
                 "Cancelling ahead of the scheduled end date triggers a charge of USD {amount}."],
        "permitted": ["{customer} may end the {thing} at any time and owes nothing beyond charges already due.",
                      "No fee applies if {customer} cancels before the end of the term.",
                      "Ending the {thing} early carries no penalty; only unpaid usage is billed."],
        "amount": [60, 95, 120, 150, 199, 240, 300, 375],
    },
    "price_change": {
        "severity": "medium",
        "conditions": ["{party} may raise the price without telling {customer} first.",
                       "A price increase that takes effect with no advance notice."],
        "risk": ["{party} may change the monthly charge at any time, and the new charge applies at once without notice.",
                 "Prices may go up whenever {party} decides; no prior notice will be given.",
                 "{party} reserves the right to increase fees immediately and without informing {customer} in advance.",
                 "Any increase in charges is effective from the date {party} sets it, with no notice to {customer}."],
        "permitted": ["Any price increase requires 60 days' written notice, and {customer} may cancel without charge before it applies.",
                      "Charges stay fixed for the whole term.",
                      "{party} must give {customer} two full billing cycles' notice of any increase."],
    },
    "arbitration": {
        "severity": "high",
        "conditions": ["Disputes must go to binding arbitration and {customer} cannot take an individual claim to court.",
                       "Forced arbitration that removes the right to sue individually."],
        "risk": ["All claims by {customer} are settled only by final and binding arbitration; {customer} waives any right to sue in court.",
                 "{customer} agrees that no individual claim may be brought in any court, and that arbitration is the sole remedy.",
                 "Any disagreement goes exclusively to a binding arbitrator, and {customer} gives up access to the courts for individual claims.",
                 "Court proceedings are excluded. Each claim of {customer} must be decided by binding arbitration."],
        "permitted": ["Either side may take an individual dispute to the courts.",
                      "Arbitration is optional, and {customer} keeps the right to file an individual claim in court.",
                      "Small claims court remains available to {customer} for any individual dispute."],
    },
    "liability": {
        "severity": "medium",
        "conditions": ["{party} caps its liability below one month of payments.",
                       "A liability limit smaller than a single monthly charge."],
        "risk": ["The maximum amount {party} will pay for any loss is one tenth of one monthly charge.",
                 "Liability of {party} for any claim may not exceed one third of the monthly fee.",
                 "Whatever the cause, {party} is never liable for more than half of a single month's charge.",
                 "Total compensation from {party} is capped at one quarter of what {customer} pays in a month."],
        "permitted": ["{party} is liable up to the total charges paid in the previous twelve months.",
                      "The liability cap of {party} equals six months of charges.",
                      "Liability is limited to direct losses up to three times the annual fee."],
    },
    "data_sharing": {
        "severity": "medium",
        "conditions": ["{party} gives personal usage data to third parties for their own marketing.",
                       "Sharing identifiable records with advertisers for the advertisers' own use."],
        "risk": ["{party} may pass the personal usage details of {customer} to marketing companies for their own promotions.",
                 "Identifiable information about {customer} may be sold to third parties for their own advertising.",
                 "{party} may disclose records of how {customer} uses the service to partners who market their own products.",
                 "Data about {customer} may be shared with advertising networks so they can target their own offers."],
        "permitted": ["Personal data is used only to provide the service and is never shared for marketing.",
                      "{party} shares data only with processors that act on its instructions.",
                      "No personal information is given to advertisers."],
    },
    # New rule IDs. These are not in the evaluation playbook.
    "deposit": {
        "severity": "high",
        "conditions": ["{party} may keep the deposit without a reason or a list of deductions.",
                       "A deposit that need not be returned or itemised."],
        "risk": ["{party} may retain the full deposit at its discretion without giving reasons.",
                 "The deposit of USD {amount} is non-refundable in all cases.",
                 "{party} need not provide an itemised list of deductions before keeping the deposit."],
        "permitted": ["{party} returns the deposit within 14 days, less itemised deductions for damage.",
                      "The deposit is refunded in full unless {party} shows written evidence of loss."],
        "amount": [200, 350, 500, 750, 1000],
    },
    "cancel_channel": {
        "severity": "medium",
        "conditions": ["{customer} can cancel only by post or in person.",
                       "Cancellation is restricted to a hard channel such as registered mail."],
        "risk": ["Cancellation is valid only if sent by registered post to the head office of {party}.",
                 "{customer} must cancel in person at the branch; online or telephone requests are refused.",
                 "Notices of cancellation are accepted only on paper, delivered by hand."],
        "permitted": ["{customer} may cancel online, by email or by telephone.",
                      "A cancellation request through the account page is sufficient."],
    },
    "trial_conversion": {
        "severity": "high",
        "conditions": ["A free trial turns into a paid plan without a reminder.",
                       "Silent conversion from a free trial to paid charges."],
        "risk": ["At the end of the free trial the paid plan starts and is charged at USD {amount} per month without any reminder.",
                 "Unless cancelled during the trial, billing at USD {amount} begins automatically and {party} sends no notice first.",
                 "The trial converts into a paid {thing} without further notice to {customer}."],
        "permitted": ["{party} emails a reminder 7 days before a trial converts to a paid plan.",
                      "The trial ends without charge unless {customer} actively chooses a paid plan."],
        "amount": [9, 12, 15, 20, 30],
    },
    "unilateral_change": {
        "severity": "medium",
        "conditions": ["{party} may change any term at will with no right for {customer} to leave.",
                       "One-sided changes to terms without a free exit."],
        "risk": ["{party} may amend these terms at any time, and continued use means {customer} accepts the change.",
                 "Changes to this agreement bind {customer} from publication, and {customer} has no right to cancel because of them.",
                 "{party} may vary any provision unilaterally without consent from {customer}."],
        "permitted": ["Material changes need 30 days' notice, and {customer} may leave without charge before they apply.",
                      "Terms change only by a written amendment signed by both parties."],
    },
    "late_fee": {
        "severity": "medium",
        "conditions": ["A late payment charge above 10% of the overdue amount.",
                       "Late fees that exceed one tenth of the unpaid sum."],
        "risk": ["Overdue amounts attract a late charge of 25% of the unpaid balance.",
                 "If payment is late, {customer} pays a penalty equal to 30% of the sum outstanding.",
                 "A late fee of 20% of the overdue invoice applies from the first day after the due date."],
        "permitted": ["A late fee of 2% of the overdue amount applies after 14 days.",
                      "Late payment carries interest at the statutory rate only."],
    },
    "access_entry": {
        "severity": "high",
        "conditions": ["{party} may enter or access the premises or account without notice.",
                       "Entry or access by {party} at any time without warning."],
        "risk": ["{party} may enter the premises at any time without notice to {customer}.",
                 "{party} may access the account and its contents whenever it chooses, without telling {customer}.",
                 "Inspection visits by {party} may take place unannounced at any hour."],
        "permitted": ["{party} may enter only after 24 hours' written notice, except in an emergency.",
                      "Access to the account by {party} requires a request from {customer}."],
    },
}

# --- Fees (task R2) ----------------------------------------------------------------------
# Each contract type has its own fees; GENERIC_FEES fit any type.
FEES = {
    "subscription": ["paper bill", "account reactivation", "change of plan", "card reissue", "invoice reprint"],
    "lease": ["key cutting", "parking permit", "pet registration", "move-in cleaning", "bin replacement", "contract transfer"],
    "gym": ["guest pass", "towel service", "locker rental", "late night access", "personal training session", "card reissue"],
    "phone": ["SIM replacement", "roaming activation", "data top-up", "number porting", "paper bill", "change of plan"],
    "freelance": ["rush delivery", "extra revision round", "weekend work", "travel day", "source file handover"],
    "software": ["extra seat", "priority support", "data export", "sandbox environment", "account reactivation"],
    "storage": ["unit lock", "trolley hire", "late night access", "unit transfer", "insurance cover"],
    "energy": ["meter reading visit", "smart meter install", "paper bill", "reconnection", "payment card replacement"],
}
GENERIC_FEES = ["invoice reprint", "returned payment", "account transfer", "duplicate statement"]
FEE_FORMS = ["{party} charges USD {usd} for {item}.",
             "A {item} costs USD {usd}.",
             "Fee for {item}: USD {usd}.",
             "{customer} pays USD {usd} for each {item}."]

# --- Scalar window (task R1) -------------------------------------------------------------
SCALARS = ["refund request", "billing error claim", "damage report", "warranty claim", "invoice query",
           "service complaint", "charge reversal request", "quality complaint"]
SCALAR_FORMS = ["{customer} must submit a {scalar} no later than {value} business days after the event.",
                "The deadline for a {scalar} is {value} business days.",
                "A {scalar} is accepted only within {value} business days of the relevant date.",
                "{party} considers a {scalar} only if it arrives within {value} business days."]

# --- Notice period (task C6) -------------------------------------------------------------
NOTICE_FORMS = ["To end the {thing}, {customer} must give {party} {days} calendar days' notice.",
                "{customer} may terminate the {thing} on {days} calendar days' written notice.",
                "A notice period of {days} calendar days applies when {customer} ends the {thing}.",
                "The {thing} ends {days} calendar days after {party} receives notice of cancellation."]
RIDER_INTROS = ["The notice clause is amended to read as follows. ",
                "With effect from the date below, the termination notice term is replaced. ",
                "The parties agree this new notice provision. "]

# --- Yes/no/not stated (task C1) -----------------------------------------------------------
# Each topic: the question words, two sentences that allow it, one that refuses it, and the
# contract types it fits (None = any type).
TOPICS = [
    ("request a refund by email",
     ["{customer} may ask for a refund by email.", "Refund requests sent by email are accepted."],
     "Refunds must be requested through the account portal; email requests are refused.", None),
    ("pause the {thing} for one month",
     ["{customer} may suspend the {thing} for up to one month each year.", "A one-month pause of the {thing} is available on request."],
     "The {thing} cannot be paused or suspended.", ("subscription", "gym", "phone", "software", "storage")),
    ("sublet or transfer the {thing} to another person",
     ["{customer} may transfer the {thing} to another person with written notice.", "Transfer of the {thing} to a third party is permitted."],
     "{customer} may not transfer or sublet the {thing}.", ("lease", "gym", "phone", "storage", "software")),
    ("bring a guest without charge",
     ["{customer} may bring one guest per visit at no cost.", "Guests accompany {customer} free of charge."],
     "Every guest pays the standard day rate.", ("gym",)),
    ("receive invoices on paper",
     ["{party} sends paper invoices on request.", "{customer} may choose paper invoices."],
     "Invoices are available only in electronic form.", None),
    ("keep a pet at the property",
     ["{customer} may keep one small pet with prior written consent.", "Pets are allowed."],
     "No animals may be kept on the premises.", ("lease",)),
    ("pay by bank transfer",
     ["Payment by bank transfer is accepted.", "{customer} may pay each invoice by bank transfer."],
     "{party} accepts card payments only; bank transfers are refused.", None),
    ("downgrade to a cheaper plan mid-term",
     ["{customer} may move to a lower plan at any time.", "Downgrades take effect from the next billing date."],
     "{customer} may not move to a cheaper plan before the term ends.", ("subscription", "phone", "software", "energy", "gym")),
    ("use the service abroad",
     ["The service may be used outside the country at standard rates.", "{customer} may use the service while travelling abroad."],
     "The service works only inside the home country.", ("phone", "software", "subscription")),
    ("ask for a copy of personal data",
     ["{customer} may request a copy of the personal data {party} holds.", "{party} provides a copy of personal data on request."],
     "{party} does not provide copies of stored personal data.", None),
    ("subcontract part of the work",
     ["{customer} may subcontract parts of the work with notice to {party}.", "Subcontracting is permitted."],
     "{customer} must perform all work personally and may not subcontract.", ("freelance",)),
    ("invoice for the work in instalments",
     ["{customer} may invoice in monthly instalments.", "Staged invoices are accepted."],
     "{customer} may invoice only once, after final delivery.", ("freelance",)),
    ("access the unit outside opening hours",
     ["{customer} may enter the unit at any hour with a personal code.", "Access is available around the clock."],
     "The unit is accessible only during staffed opening hours.", ("storage",)),
    ("switch to a fixed-price tariff",
     ["{customer} may move to a fixed-price tariff at any time.", "A fixed-price tariff is available on request."],
     "Only the variable tariff is offered under this contract.", ("energy",)),
]
# Subjects that are never fixed in the contract (C1 "not_in_contract" with a decoy value).
ABSENT = ["the number of free plan changes per year", "the maximum refund for a missed visit in US dollars",
          "the number of guest passes included each month", "the replacement deadline in days for a faulty device",
          "the daily cap on roaming charges in US dollars", "the number of parking spaces included",
          "the hours of free technical support per month", "the age limit for the junior rate"]

# --- Question forms -------------------------------------------------------------------------
# {prefix} is "For account X, as of DATE, ". The required answer fields are appended by the loader.
QUESTIONS = {
    "R1": ["{prefix}what is the time limit for a {scalar}, in business days? Give the integer, the document ID and the exact quote.",
           "{prefix}within how many business days must a {scalar} be made? Return the number, its document ID and an exact quote.",
           "{prefix}find the business-day deadline for a {scalar}. Report the integer value with its document ID and verbatim quote."],
    "R2": ["{prefix}list each fee in the executed charges schedules: name, amount in USD, document ID and exact quote.",
           "{prefix}what fees does the executed fee schedule set? Give every fee with its USD amount, document ID and verbatim quote.",
           "{prefix}extract all charges listed in the signed fee annexes, each with name, USD amount, document ID and quote."],
    "C1": ["{prefix}{question} Answer yes, no, or not_in_contract. For yes or no, quote the operative text, and explain briefly in plain words.",
           "{prefix}{question} Reply yes, no or not_in_contract, cite the deciding sentence for yes or no, and give a short plain-language reason.",
           "{prefix}{question} Choose yes, no, or not_in_contract. Quote the governing words if the answer is yes or no, and explain simply."],
    "C3": ["{prefix}which playbook risks apply under the executed conditions? For each, give rule, severity, document ID and exact quote. Return an empty list if none apply.",
           "{prefix}check the executed conditions against the supplied risk rules. List every rule that applies with severity, document ID and verbatim quote, or an empty list.",
           "{prefix}review the signed operating terms using the playbook. Report each applicable rule with its severity, document ID and exact quote; if no rule applies, return an empty list."],
    "C6": ["As of {asof}, for the {thing} held by {name}, does an effective signed amendment change the original notice period? Give the governing document ID, the governing number of calendar days, the exact quote, and the overriding document ID or null.",
           "As of {asof}, which notice period governs the {thing} of {name}: the original or a valid amendment? Return the governing document ID, calendar days, exact quote, and the overriding document ID (null if none).",
           "On {asof}, has the notice period for {name}'s {thing} been validly overridden? Report the governing document ID, number of calendar days, verbatim quote, and the overriding document ID or null."],
}

# --- Names ------------------------------------------------------------------------------
NAMES_A = ["Birch", "Copper", "Dale", "Elm", "Flint", "Harbor", "Ivy", "Juniper", "Kestrel", "Linden", "Maple", "Quarry"]
NAMES_B = ["Row", "Yard", "Wharf", "Close", "Mews", "Terrace", "Crescent", "Square", "Walk", "Heights", "Bank", "End"]
FIRST = ["Ada", "Bram", "Cleo", "Dev", "Esme", "Finn", "Greta", "Hugo", "Iris", "Jonah", "Kaia", "Luca"]
LAST = ["Abbott", "Brook", "Carter", "Drake", "Evans", "Frost", "Grant", "Hughes", "Irwin", "Jones", "Knight", "Lowe"]
