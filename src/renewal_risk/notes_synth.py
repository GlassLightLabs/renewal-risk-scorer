"""Synthetic customer notes for the churn-reason analyzer: cancellation notes, call notes, tickets and surveys.

All companies, people and competitors are fictional. Each account gets a hidden root cause drawn from its own
signals, so the notes agree with the data the way they would in a real book: an account with a competitor
evaluation usually churns to a competitor, one whose champion left usually loses its sponsor, and so on. Part
of every book is noise the data can't explain: acquisitions, layoffs, budget cuts and plain bad luck.

Three things make the notes realistic rather than easy:

* **Surface reasons.** A third of the cancellation notes for a value loss lead with price or budget, the way
  customers usually phrase it, and mention the real reason second.
* **Subtle wording.** About a third of the notes say what happened without the words a keyword rule looks
  for ("only the Denver team ever logged in"). The rules classifier misses many of these; that's where a
  language model earns its keep.
* **Noise.** Tickets and calls about password resets, invoices sent to the wrong address and good QBRs,
  which carry no churn reason at all.

Each note records the cause it was written to express (``note_cause``) and the account's root cause
(``planted_cause``), so tests and docs can measure how well a classifier recovers them. Real notes have no
such columns; the analyzer ignores them.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

CAUSES = (
    "adoption_value",
    "onboarding",
    "product_gap",
    "product_quality",
    "support_experience",
    "sponsor_loss",
    "competitor",
    "price_budget",
    "business_change",
    "billing_payment",
)
VALUE_CAUSES = ("adoption_value", "onboarding", "product_gap", "product_quality", "support_experience")

# Prior share of each root cause before the account's own signals move it. A design choice, not a benchmark:
# value and adoption first, as most CS practitioners report, with a sizable share of losses the data can't see.
PRIOR = {
    "adoption_value": 0.20,
    "onboarding": 0.08,
    "product_gap": 0.12,
    "product_quality": 0.08,
    "support_experience": 0.06,
    "sponsor_loss": 0.08,
    "competitor": 0.08,
    "price_budget": 0.12,
    "business_change": 0.14,
    "billing_payment": 0.04,
}

# Scorer alerts that make a cause more likely, and by how much.
ALERT_LIFT: dict[str, tuple[str, float]] = {
    "competitor_eval": ("competitor", 10.0),
    "champion_left": ("sponsor_loss", 5.0),
    "signer_gone": ("sponsor_loss", 4.0),
    "no_exec_sponsor_enterprise": ("sponsor_loss", 2.0),
    "dark_account": ("sponsor_loss", 1.6),
    "critical_support": ("product_quality", 5.0),
    "engineering_escalations": ("product_quality", 4.0),
    "aging_bugs": ("product_quality", 3.0),
    "reliability": ("product_quality", 4.0),
    "support_strain": ("support_experience", 4.0),
    "sla_breach": ("support_experience", 4.0),
    "delivery_lead_change": ("support_experience", 2.0),
    "payment_risk": ("billing_payment", 8.0),
    "bill_shock": ("price_budget", 4.0),
    "uplift_without_value": ("price_budget", 3.0),
    "discount_cliff": ("price_budget", 3.0),
    "experimental_budget": ("price_budget", 2.0),
    "seat_compression": ("price_budget", 2.5),
    "coverage_erosion": ("price_budget", 2.0),
    "stalled_pilot": ("onboarding", 5.0),
    "first_renewal": ("onboarding", 1.8),
    "delivery_slipping": ("onboarding", 4.0),
    "model_retirement": ("product_gap", 2.5),
    "eosl_cliff": ("product_gap", 2.5),
    "usage_decline": ("adoption_value", 3.0),
    "usage_collapse": ("adoption_value", 4.0),
    "shelfware": ("adoption_value", 4.0),
    "under_burn": ("adoption_value", 2.5),
    "under_consuming": ("adoption_value", 3.0),
    "consumption_decline": ("adoption_value", 3.0),
    "idle_capacity": ("adoption_value", 2.5),
    "underused_retainer": ("adoption_value", 3.0),
    "single_workload": ("adoption_value", 1.5),
    "blind_fleet": ("adoption_value", 1.5),
}

TERMS = {
    "ai_usage": {"product": "the API", "unit": "credits", "thing": "the copilot"},
    "saas": {"product": "the platform", "unit": "seats", "thing": "the app"},
    "consumption": {"product": "the platform", "unit": "commit", "thing": "the data platform"},
    "hardware": {"product": "the devices", "unit": "units", "thing": "the fleet"},
    "services": {"product": "the engagement", "unit": "hours", "thing": "the program"},
}
COMPETITORS = ("Quillstack", "Norvale", "Ferrolink", "Tessaro")
TEAMS = ("Denver", "the finance team", "EMEA", "the ops team", "the Toronto office", "marketing")
ROLES = ("VP of Operations", "Director of IT", "Head of Data", "CIO", "VP of Customer Experience")

# What a note says, per cause. "clear" lines use the words a keyword rule would look for; "subtle" lines say
# the same thing without them. Placeholders: {product} {unit} {thing} {comp} {team} {role}.
LINES: dict[str, dict[str, tuple[str, ...]]] = {
    "adoption_value": {
        "clear": (
            "Adoption stayed low after launch and they couldn't justify the spend internally.",
            "They are not seeing enough value from {product} to keep paying for it.",
            "Usage dropped off after the first quarter; most {unit} sat unused.",
            "Low adoption outside {team}; the rest went back to spreadsheets.",
            "Leadership said there was no clear ROI from {thing}.",
        ),
        "subtle": (
            "Only {team} ever logged in. Everyone else kept doing it the old way.",
            "When we asked what {thing} had changed for them, nobody on the call had an answer.",
            "Their exec asked what they got for the money last year and the team came up empty.",
            "Most of what they bought this term was never touched.",
        ),
    },
    "onboarding": {
        "clear": (
            "Implementation never finished; they were still waiting on the SSO integration at renewal.",
            "The pilot never converted to production and the project lost its funding.",
            "Rollout stalled after the first team and never reached the other regions.",
            "They never went live on {product}; the migration was abandoned in the spring.",
        ),
        "subtle": (
            "Six months in they were still in setup, with test data only.",
            "Kickoff happened, then the project owner got pulled onto other work and it just sat there.",
            "They paid for a year and spent most of it waiting on their own IT to connect the systems.",
        ),
    },
    "product_gap": {
        "clear": (
            "{thing} lacks the reporting they need for their board pack.",
            "They needed a Salesforce integration we don't support, and the roadmap slipped again.",
            "Feature gap on audit logs was a dealbreaker for their security review.",
            "They were oversold during the sales cycle; {product} doesn't do what they need for multi-entity billing.",
            "The model they built on is being retired and they didn't want to rebuild.",
        ),
        "subtle": (
            "They kept asking for a way to roll up results across subsidiaries and we kept saying next quarter.",
            "Their use case turned out to be mostly offline field work, which we were never built for.",
            "They need everything in one view for the regional managers and we can only give them exports.",
        ),
    },
    "product_quality": {
        "clear": (
            "Two outages during their month-end close; they lost confidence in {product}.",
            "Constant bugs in the scheduler and three P1 escalations this quarter.",
            "Performance issues and timeouts made {thing} unusable at peak hours.",
            "Data quality errors in the exports kept breaking their downstream reports.",
        ),
        "subtle": (
            "Reports that used to load in seconds now take minutes, and their analysts gave up waiting.",
            "Their team found the same totals coming out different on two screens and stopped trusting the numbers.",
            "Every release breaks something they depend on.",
        ),
    },
    "support_experience": {
        "clear": (
            "Support took weeks to respond on their critical ticket and nobody followed up.",
            "They felt ignored after the account changed hands; this is their third CSM in a year.",
            "Poor support experience; we missed the SLA on four tickets in a row.",
            "Slow support responses were the main complaint in their survey.",
        ),
        "subtle": (
            "They had to chase us for every answer and said it felt like they were the ones managing the account.",
            "Promised a call back from engineering twice; it never came.",
            "Every time they reached out they had to explain their setup from scratch to someone new.",
        ),
    },
    "sponsor_loss": {
        "clear": (
            "Our champion left the company in the summer and the new {role} wasn't invested.",
            "Executive sponsor departed; the incoming {role} has their own preferred tools.",
            "Lost our champion after the reorg of their team and the account went dark.",
            "The admin who ran {thing} resigned and nobody picked it up.",
        ),
        "subtle": (
            "Since Priya moved on, nobody there really owns this, and our emails go unanswered.",
            "The person who bought it is gone and the new {role} has never met us.",
            "Every meeting now has different people on it and none of them were here when it was set up.",
        ),
    },
    "competitor": {
        "clear": (
            "They switched to {comp} after a competitive bake-off.",
            "Moving to {comp}; the competitor bundled it with tools they already pay for.",
            "Consolidating onto another vendor's platform as part of a tools review; {comp} won.",
            "They built it in-house with their own engineering team.",
        ),
        "subtle": (
            "{comp} came in with a demo for their whole leadership team and a migration offer.",
            "Their new CTO brought {comp} in from their last company.",
            "They decided their own developers could cover what they used us for.",
        ),
    },
    "price_budget": {
        "clear": (
            "Budget cuts across the department; every software contract was reviewed.",
            "They said the price increase at renewal was too expensive to approve.",
            "Overage charges last quarter caused bill shock with their finance team.",
            "Procurement pushed for a cheaper option as part of a cost reduction program.",
        ),
        "subtle": (
            "Their finance team asked every department to cut its tools list by a third this year.",
            "The renewal number went up and their CFO wouldn't sign without a fight.",
            "They told us money is tight until their next funding round.",
        ),
    },
    "business_change": {
        "clear": (
            "They were acquired and the parent company is standardizing on its own stack.",
            "The business is shutting down the division that used {product}.",
            "Big layoffs this year; the team that used {thing} was cut.",
            "Corporate mandate after the merger to move every subsidiary to one platform.",
        ),
        "subtle": (
            "Their company is being folded into a larger group in the new year.",
            "The whole product line we supported is being wound up by their board.",
            "They lost their largest customer and are cutting back to the core business.",
        ),
    },
    "billing_payment": {
        "clear": (
            "Invoice still unpaid after 90 days and the contract lapsed during collections.",
            "Payment failed twice and the PO expired before the renewal was processed.",
            "Billing error on the last invoice was disputed and never resolved.",
        ),
        "subtle": (
            "Their accounts payable team never received the paperwork they needed to release the money.",
            "The renewal fell through a gap between their purchasing system and ours.",
        ),
    },
}

# Notes with no churn reason in them.
NOISE = (
    "Password reset for a new admin user.",
    "Asked for a copy of the latest invoice for their records.",
    "Requested a W-9 and our security questionnaire for their vendor file.",
    "Asked how to add a new user to {thing}.",
    "Good QBR; they want to add {team} next year.",
    "Quick check-in, things are going fine. Next call in a month.",
    "They asked for the release notes for the last update.",
    "Updated their billing contact email.",
)

SURFACE_PRICE = (
    "They said it was a budget decision.",
    "Main reason given was the price at renewal.",
    "They told us it came down to cost.",
)

# Notes planted for the five story accounts every synthetic book carries (see synth.py).
STORY_NOTES: dict[str, tuple[str, list[tuple[str, str, int, str]]]] = {
    # account_id: (root cause, [(source, text, days before as_of, cause the note expresses)])
    "A-90001": (
        "sponsor_loss",
        [
            (
                "call",
                "Our champion left in October and no exec sponsor has stepped in; renewal owner unclear.",
                30,
                "sponsor_loss",
            ),
            ("call", "Usage is down since the change. The new team lead hasn't taken our calls.", 12, "sponsor_loss"),
        ],
    ),
    "A-90002": (
        "product_quality",
        [
            (
                "ticket",
                "P1: scheduled jobs failing every night since the last release, third escalation this month.",
                20,
                "product_quality",
            ),
            (
                "call",
                "They are frustrated by the outages and say the value isn't there at this price.",
                8,
                "product_quality",
            ),
            ("survey", "Bugs every week. Support is friendly but nothing gets fixed.", 15, "product_quality"),
        ],
    ),
    "A-90003": (
        "onboarding",
        [
            (
                "call",
                "Implementation stalled after kickoff; they never went live on the main workflow.",
                140,
                "onboarding",
            ),
            ("email", "No response to our last four emails about the go-live plan.", 60, "sponsor_loss"),
        ],
    ),
    "A-90004": (
        "none",
        [
            (
                "call",
                "Great QBR, they want to add the finance team next year and asked for a multi-year quote.",
                20,
                "none",
            ),
        ],
    ),
    "A-90005": (
        "billing_payment",
        [
            ("email", "Invoice still unpaid at 78 days; their AP contact says the PO expired.", 10, "billing_payment"),
            (
                "call",
                "Usage is healthy and the team is happy; the open item is the past due invoice.",
                5,
                "billing_payment",
            ),
        ],
    ),
}


def _weights(alert_ids: list[str]) -> np.ndarray:
    w = np.array([PRIOR[c] for c in CAUSES])
    for a in alert_ids:
        if a in ALERT_LIFT:
            cause, lift = ALERT_LIFT[a]
            w[CAUSES.index(cause)] *= lift
    return w / w.sum()


def _line(rng: np.random.Generator, cause: str, terms: dict[str, str], subtle_share: float) -> str:
    bank = LINES[cause]["subtle" if rng.random() < subtle_share else "clear"]
    text = str(rng.choice(bank))
    return _fill(rng, text, terms)


def _fill(rng: np.random.Generator, text: str, terms: dict[str, str]) -> str:
    out = text.format(
        product=terms["product"],
        unit=terms["unit"],
        thing=terms["thing"],
        comp=str(rng.choice(COMPETITORS)),
        team=str(rng.choice(TEAMS)),
        role=str(rng.choice(ROLES)),
    )
    return out[:1].upper() + out[1:]


def _alert_ids(row: pd.Series) -> list[str]:
    return [str(a["id"]) for a in (row.get("alerts") or [])]


def generate_notes(
    open_accounts: pd.DataFrame | None,
    lost_accounts: pd.DataFrame | None = None,
    *,
    profile: str = "saas",
    as_of: date | None = None,
    seed: int = 17,
    subtle_share: float = 0.33,
) -> pd.DataFrame:
    """Notes for scored open accounts (``risk_tier``, ``alerts``) and scored lost renewals (``outcome``).

    Returns one row per note: note_id, account_id, date, source, text, note_cause, planted_cause.
    """
    rng = np.random.default_rng(seed)
    as_of = as_of or date.today()
    terms = TERMS.get(profile, TERMS["saas"])
    rows: list[dict[str, Any]] = []

    def add(acct: str, when: date, source: str, text: str, note_cause: str, root: str) -> None:
        rows.append(
            {
                "account_id": acct,
                "date": when,
                "source": source,
                "text": text,
                "note_cause": note_cause,
                "planted_cause": root,
            }
        )

    def extras(acct: str, root: str, contrib: str | None, end: date, n: int) -> None:
        for _ in range(n):
            u = rng.random()
            cause = root if u < 0.6 else (contrib or root) if u < 0.85 else "none"
            if cause == "none":
                add(
                    acct,
                    end - timedelta(days=int(rng.integers(1, 150))),
                    "ticket",
                    _fill(rng, str(rng.choice(NOISE)), terms),
                    "none",
                    root,
                )
                continue
            source = (
                "ticket"
                if cause in ("product_quality", "support_experience", "billing_payment")
                else str(rng.choice(["call", "call", "survey", "email"]))
            )
            add(
                acct,
                end - timedelta(days=int(rng.integers(1, 150))),
                source,
                _line(rng, cause, terms, subtle_share),
                cause,
                root,
            )

    if lost_accounts is not None and len(lost_accounts):
        for _, r in lost_accounts.iterrows():
            acct = str(r["account_id"])
            w = _weights(_alert_ids(r))
            root = str(rng.choice(CAUSES, p=w))
            contrib: str | None = None
            if rng.random() < 0.45:
                w2 = w.copy()
                w2[CAUSES.index(root)] = 0
                contrib = str(rng.choice(CAUSES, p=w2 / w2.sum()))
            end = pd.Timestamp(r["renewal_date"]).date()
            if rng.random() < 0.9:  # a few losses have no cancellation note at all, as in real CRMs
                parts = []
                if root in VALUE_CAUSES and rng.random() < 0.33:
                    parts.append(str(rng.choice(SURFACE_PRICE)))
                parts.append(_line(rng, root, terms, subtle_share))
                lead = "Not renewing." if r.get("outcome") == "churned" else "Renewing at a smaller size."
                add(
                    acct,
                    end - timedelta(days=int(rng.integers(0, 30))),
                    "cancellation",
                    " ".join([lead, *parts]),
                    root,
                    root,
                )
            extras(acct, root, contrib, end, int(rng.choice([0, 1, 1, 2])))

    if open_accounts is not None and len(open_accounts):
        for _, r in open_accounts.iterrows():
            acct = str(r["account_id"])
            if acct in STORY_NOTES:
                root, notes = STORY_NOTES[acct]
                for source, text, days, cause in notes:
                    add(acct, as_of - timedelta(days=days), source, text, cause, root)
                continue
            tier = r.get("risk_tier")
            if tier == "low":
                if rng.random() < 0.25:
                    add(
                        acct,
                        as_of - timedelta(days=int(rng.integers(1, 150))),
                        "call",
                        _fill(rng, str(rng.choice(NOISE)), terms),
                        "none",
                        "none",
                    )
                continue
            w = _weights(_alert_ids(r))
            root = str(rng.choice(CAUSES, p=w))
            n = {"critical": 3, "high": 2}.get(str(tier), 1) + int(rng.integers(0, 2))
            first = "ticket" if root in ("product_quality", "support_experience", "billing_payment") else "call"
            add(
                acct,
                as_of - timedelta(days=int(rng.integers(1, 60))),
                first,
                _line(rng, root, terms, subtle_share),
                root,
                root,
            )
            extras(acct, root, None, as_of, n - 1)

    out = pd.DataFrame(rows, columns=["account_id", "date", "source", "text", "note_cause", "planted_cause"])
    out.insert(0, "note_id", [f"N-{i:05d}" for i in range(1, len(out) + 1)])
    return out
