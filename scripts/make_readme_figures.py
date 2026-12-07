"""Rebuild the README figures from the bundled synthetic data.

    pip install -e ".[figures]"
    python scripts/make_readme_figures.py            # writes docs/images/*-light.png and *-dark.png

Every number on a chart comes from the same commands CI runs (``renewal-risk forecast --demo``,
``renewal-risk reasons --demo``) and from the same time-ordered backtest as ``renewal-risk evaluate --demo``,
all as of 2026-12-01 with the default seeds. Each figure is drawn twice, for GitHub's light and dark themes.
"""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from renewal_risk.cli import main as cli  # noqa: E402
from renewal_risk.config import load_config  # noqa: E402
from renewal_risk.evaluate import backtest  # noqa: E402
from renewal_risk.ingest import ingest  # noqa: E402
from renewal_risk.metrics import arr_capture_at  # noqa: E402
from renewal_risk.model import train  # noqa: E402
from renewal_risk.scorecard import compute_health, scorecard_prior_probability  # noqa: E402
from renewal_risk.synth import generate_history  # noqa: E402

AS_OF = "2026-12-01"
LEGEND_GROUPS = ["Controllable", "Uncontrollable, involuntary or unknown"]
OUT = Path(__file__).resolve().parents[1] / "docs" / "images"


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    panel: str
    border: str
    text: str
    muted: str
    grid: str
    s1: str  # categorical slot 1 (blue)
    s2: str  # categorical slot 2 (orange)
    ramp: tuple[str, str, str]  # ordinal blue: commit, most likely, best case
    neutral: str


# Reference palette (validated: categorical slots 1-2 and the ordinal blue ramp, against each surface).
LIGHT = Theme(
    "light",
    "#ffffff",
    "#f6f8fa",
    "#d0d7de",
    "#191919",
    "#666666",
    "#e6e6e6",
    "#257de0",
    "#f47230",
    ("#84b9f3", "#257de0", "#0f4a96"),
    "#9c9c9c",
)
DARK = Theme(
    "dark",
    "#0d1117",
    "#161b22",
    "#30363d",
    "#efefef",
    "#9c9c9c",
    "#262c33",
    "#338ced",
    "#e76624",
    ("#1757ac", "#338ced", "#84b9f3"),
    "#6e7681",
)


def style(t: Theme) -> None:
    plt.rcParams.update(
        {
            "font.family": ["Inter", "DejaVu Sans"],
            "font.size": 11,
            "figure.facecolor": t.surface,
            "axes.facecolor": t.surface,
            "savefig.facecolor": t.surface,
            "axes.edgecolor": t.grid,
            "axes.labelcolor": t.muted,
            "axes.titlecolor": t.text,
            "axes.titlesize": 13,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": t.grid,
            "grid.linewidth": 0.8,
            "xtick.color": t.muted,
            "ytick.color": t.muted,
            "text.color": t.text,
            "legend.frameon": False,
            "legend.labelcolor": t.text,
        }
    )


def money(x: float) -> str:
    return f"${x / 1e6:.1f}M" if abs(x) >= 1e6 else f"${x / 1e3:.0f}k"


def save(fig: plt.Figure, name: str, t: Theme) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}-{t.name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"  wrote {path.relative_to(OUT.parents[1])}")


# ------------------------------------------------------------------------------------------- data


def demo_outputs(tmp: Path) -> dict[str, Path]:
    out = {"forecast": tmp / "forecast", "reasons": tmp / "reasons"}
    cli(["forecast", "--demo", "--profile", "saas", "--as-of", AS_OF, "--out", str(out["forecast"])])
    cli(["reasons", "--demo", "--profile", "ai_usage", "--as-of", AS_OF, "--out", str(out["reasons"])])
    return out


def backtest_predictions(profile: str = "ai_usage", seed: int = 42, test_share: float = 0.25) -> dict:
    """The held-out predictions behind ``renewal-risk evaluate --demo`` for one profile."""
    as_of = date.fromisoformat(AS_OF)
    hist, _ = ingest(generate_history(4000, profile=profile, as_of=as_of, seed=seed), as_of=as_of, require_outcome=True)
    cfg = load_config(profile)
    report = backtest(hist, cfg, source="synthetic data", seed=seed)
    # Same split and fit as evaluate.backtest, kept here to draw the curve; the check below ties them together.
    h = hist[hist["renewal_date"].notna()].sort_values("renewal_date", kind="stable").reset_index(drop=True)
    cut = int(round(len(h) * (1 - test_share)))
    tr, te = h.iloc[:cut].reset_index(drop=True), h.iloc[cut:].reset_index(drop=True)
    model = train(tr, cfg, seed=seed)
    prior = scorecard_prior_probability(compute_health(te, cfg).health["health_score"])
    preds = model.predict(te, prior)
    y = (te["outcome"] == "churned").to_numpy().astype(int)
    arr = te["arr"].to_numpy(float)
    p = {"scorecard": prior.to_numpy(float), "blend": preds["churn_probability"].to_numpy(float)}
    for k in p:
        want = report.methods[k]["arr_capture_top_20pct"]
        got = arr_capture_at(y, p[k], arr, 0.2)
        if abs(got - want) > 1e-3:
            sys.exit(f"Backtest mismatch for {k}: {got} vs {want}")
    return {"y": y, "arr": arr, "p": p, "report": report}


def capture_curve(y: np.ndarray, p: np.ndarray, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-(p * arr), kind="stable")
    lost = np.cumsum((arr * y)[order]) / (arr * y).sum()
    share = np.arange(1, len(p) + 1) / len(p)
    return np.r_[0, share], np.r_[0, lost]


# ---------------------------------------------------------------------------------------- figures


def fig_architecture(t: Theme) -> None:
    fig, ax = plt.subplots(figsize=(13, 6.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    cols = [
        (
            "Your data",
            1,
            [
                ("Open renewals", "Salesforce or Gainsight export"),
                ("Past renewals", "outcomes, to train on your book"),
                ("Support and product", "Zendesk, Jira, ChurnZero, Pendo"),
                ("CRM", "HubSpot, Salesforce, Dynamics 365,\nZoho CRM and Pipedrive"),
                ("Notes", "cancellations, calls, tickets, surveys"),
            ],
        ),
        (
            "Score",
            26.5,
            [
                ("Ingest and map", "columns matched, quality checked"),
                ("Health scorecard", "transparent rules, weights, alerts"),
                ("Churn and downsell models", "LightGBM, calibrated, with reasons"),
                ("Stack and rank", "expected loss × renewal urgency"),
                ("Scored book", "tier, reasons, play, act-by date"),
            ],
        ),
        (
            "Act",
            52,
            [
                ("Priority list and worklists", "one per CSM, plays and next steps"),
                ("Account briefs and QBRs", "deck and internal prep sheet"),
                ("Outreach copilot", "email, follow-up and call per play"),
                ("Price uplift planner", "increase per renewal, with reasons"),
                ("Expansion finder", "sized, weighted, risk-gated"),
                ("Renewal forecast", "quarterly GRR and NRR, with a range"),
                ("Churn-reason analyzer", "root causes, in dollars"),
            ],
        ),
        (
            "Deliver",
            77.5,
            [
                ("Streamlit app", "10 tabs for reps and leaders"),
                ("CLI", "CSV, JSON, Markdown for RevOps"),
                ("Webhooks", "6 events for Zapier and others"),
                ("Your CRM, Slack, email", "via the Zapier flows"),
            ],
        ),
    ]
    width, top = 22.0, 46.5
    accents = {"Score": t.s1}
    for title, x, items in cols:
        ax.text(x, 50, title.upper(), fontsize=10.5, fontweight="bold", color=t.muted, va="center")
        n = len(items)
        gap = 1.2
        h = (top - 1 - gap * (n - 1)) / n
        for i, (head, sub) in enumerate(items):
            y = top - (i + 1) * h - i * gap
            edge = accents.get(title, t.border)
            ax.add_patch(
                FancyBboxPatch(
                    (x, y),
                    width,
                    h,
                    boxstyle="round,pad=0,rounding_size=0.9",
                    linewidth=1.3 if title == "Score" else 1.0,
                    edgecolor=edge,
                    facecolor=t.panel,
                    mutation_aspect=0.5,
                )
            )
            ax.text(x + 1.2, y + h * 0.66, head, fontsize=10.5, fontweight="semibold", color=t.text, va="center")
            ax.text(x + 1.2, y + h * 0.30, sub, fontsize=8.4, color=t.muted, va="center", linespacing=1.15)
    # Arrows between columns.
    for x in (1 + width, 26.5 + width, 52 + width):
        ax.add_patch(
            FancyArrowPatch(
                (x + 0.5, 24), (x + 3.0, 24), arrowstyle="-|>", mutation_scale=16, linewidth=1.6, color=t.s1
            )
        )
    save(fig, "architecture", t)


def fig_accuracy(t: Theme, bt: dict) -> None:
    y, arr, p, rep = bt["y"], bt["arr"], bt["p"], bt["report"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.0), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.28})

    x, sc = capture_curve(y, p["scorecard"], arr)
    _, bl = capture_curve(y, p["blend"], arr)
    a1.plot([0, 1], [0, 1], color=t.neutral, linewidth=1.4, linestyle=(0, (4, 3)))
    a1.plot(x, sc, color=t.s2, linewidth=2.0)
    a1.plot(x, bl, color=t.s1, linewidth=2.4)
    i20 = int(round(len(y) * 0.2))
    for curve, color in ((bl, t.s1), (sc, t.s2)):
        a1.plot(
            [0.2],
            [curve[i20]],
            marker="o",
            markersize=8,
            color=color,
            markeredgecolor=t.surface,
            markeredgewidth=2,
            zorder=4,
        )
    a1.text(
        0.24,
        0.70,
        f"Top 20% of accounts by expected churned ARR:\nRenewal Risk Scorer catches {bl[i20]:.0%}\n"
        f"Scorecard alone catches {sc[i20]:.0%}",
        fontsize=10.5,
        color=t.text,
        va="top",
        linespacing=1.5,
    )
    from matplotlib.lines import Line2D

    a1.legend(
        [
            Line2D([0], [0], color=t.s1, linewidth=2.4),
            Line2D([0], [0], color=t.s2, linewidth=2.0),
            Line2D([0], [0], color=t.neutral, linewidth=1.4, linestyle=(0, (4, 3))),
        ],
        ["Renewal Risk Scorer", "Scorecard alone", "Random order"],
        loc="lower right",
        fontsize=10,
    )
    a1.axvline(0.2, color=t.grid, linewidth=1.0, zorder=0)
    a1.set_xlim(0, 1)
    a1.set_ylim(0, 1.02)
    a1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a1.set_xlabel("Share of accounts worked, in the scorer's dollar order")
    a1.set_ylabel("Share of churned ARR caught")
    a1.set_title("Work the top fifth, catch most of the lost dollars")

    cal = pd.DataFrame(rep.calibration)
    lim = max(cal["predicted"].max(), cal["actual"].max()) * 1.1
    a2.plot([0, lim], [0, lim], color=t.neutral, linewidth=1.4, linestyle=(0, (4, 3)))
    a2.plot(
        cal["predicted"],
        cal["actual"],
        color=t.s1,
        linewidth=2.0,
        marker="o",
        markersize=8,
        markeredgecolor=t.surface,
        markeredgewidth=2,
    )
    last = cal.iloc[-1]
    label = f"predicted {last['predicted']:.0%},\n{last['actual']:.0%} churned"
    a2.text(last["predicted"] - 0.025, last["actual"], label, fontsize=9.5, color=t.text, ha="right", va="center")
    a2.text(lim * 0.55, lim * 0.42, "perfect calibration", fontsize=9.5, color=t.muted, rotation=0)
    a2.set_xlim(0, lim)
    a2.set_ylim(0, lim)
    a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a2.set_xlabel("Predicted churn odds (fifths of accounts)")
    a2.set_ylabel("Share that churned")
    a2.set_title("The odds mean what they say")

    fig.text(
        0.0,
        -0.06,
        f"Synthetic AI-products history: trained on {rep.n_train:,} earlier renewals, tested on the next "
        f"{rep.n_test:,} it never saw. Ranked by churn odds x ARR.",
        fontsize=9,
        color=t.muted,
    )
    save(fig, "accuracy", t)


def fig_forecast(t: Theme, folder: Path) -> None:
    q = pd.read_csv(folder / "forecast_quarters.csv")
    q = q[q["quarter"] != "Total"].reset_index(drop=True) if "Total" in set(q["quarter"]) else q
    s = json.loads((folder / "forecast_summary.json").read_text())
    total = s["total"]
    q = q[~q["quarter"].astype(str).str.startswith("Next")].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(13, 5.2))
    x = np.arange(len(q))
    w = 0.24
    names = [("commit", "Commit (the floor)"), ("most_likely_net", "Most likely"), ("best_case", "Best case")]
    for i, ((col, label), color) in enumerate(zip(names, t.ramp, strict=True)):
        xs = x + (i - 1) * (w + 0.02)
        ax.bar(xs, q[col] / 1e6, width=w, color=color, label=label, zorder=2)
    # P10 to P90 around most likely (GRR range times the ARR up for renewal, plus the expected increases).
    lo = q["grr_p10"] * q["arr_up_for_renewal"] + (q["most_likely_net"] - q["most_likely_gross"])
    hi = q["grr_p90"] * q["arr_up_for_renewal"] + (q["most_likely_net"] - q["most_likely_gross"])
    ax.vlines(x, lo / 1e6, hi / 1e6, color=t.text, linewidth=1.6, zorder=3)
    ax.hlines(np.r_[lo, hi] / 1e6, np.r_[x, x] - 0.05, np.r_[x, x] + 0.05, color=t.text, linewidth=1.6, zorder=3)
    for xi, (_, r) in zip(x, q.iterrows(), strict=True):
        ax.text(
            xi,
            -0.06,
            f"{money(r['arr_up_for_renewal'])} up",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=9,
            color=t.muted,
        )
    ax.set_xticks(x, q["quarter"])
    ax.tick_params(axis="x", length=0, pad=4, labelcolor=t.text)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:.0f}M"))
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Renewed ARR")
    ax.set_title(
        f"Renewal forecast by quarter: most likely GRR {total['grr_most_likely']:.1%}, "
        f"NRR {total['nrr_most_likely']:.1%}"
    )
    handles, labels = ax.get_legend_handles_labels()
    from matplotlib.lines import Line2D

    handles.append(Line2D([0], [0], color=t.text, linewidth=1.6))
    labels.append("P10 to P90 of most likely")
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0, 1.0), ncols=4, fontsize=10)
    ax.set_ylim(0, max(q["best_case"].max(), hi.max()) / 1e6 * 1.18)
    fig.text(
        0.0,
        -0.05,
        f"Synthetic seat-based SaaS book, {total['renewals']} open renewals over the next {s['horizon_days']} days, "
        f"as of {AS_OF}. Most likely and best case include the uplift planner's recommended increases. "
        "Q4 2026 includes renewals past their date and still open.",
        fontsize=9,
        color=t.muted,
    )
    save(fig, "forecast", t)


def fig_reasons(t: Theme, folder: Path) -> None:
    s = json.loads((folder / "reasons_summary.json").read_text())
    lost = s["lost"]
    rows = sorted(lost["by_cause"].values(), key=lambda r: r["dollars"])
    fig, ax = plt.subplots(figsize=(13, 0.52 * len(rows) + 1.6))
    y = np.arange(len(rows))
    colors = [t.s1 if r["group"] == "controllable" else t.neutral for r in rows]
    ax.barh(y, [r["dollars"] / 1e6 for r in rows], color=colors, height=0.62, zorder=2)
    for yi, r in zip(y, rows, strict=True):
        ax.text(
            r["dollars"] / 1e6 + 0.12,
            yi,
            f"{money(r['dollars'])}  ({r['accounts']} accounts)",
            va="center",
            fontsize=9.5,
            color=t.text,
        )
    ax.set_yticks(y, [r["label"] for r in rows])
    ax.tick_params(axis="y", length=0, labelcolor=t.text)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:.0f}M"))
    ax.set_xlim(0, max(r["dollars"] for r in rows) / 1e6 * 1.28)
    ctrl = sum(r["dollars"] for r in rows if r["group"] == "controllable")
    ax.set_title(f"Why customers left: {money(lost['dollars'])} lost, {ctrl / lost['dollars']:.0%} of it controllable")
    from matplotlib.patches import Patch

    ax.legend(
        [Patch(color=t.s1), Patch(color=t.neutral)],
        LEGEND_GROUPS,
        loc="lower right",
        fontsize=10,
    )
    fig.text(
        0.0,
        -0.04,
        f"Synthetic AI-products book: {lost['accounts']} lost accounts over the last {s['lookback_days']} days, "
        "each cause read from cancellation notes, call notes, tickets and surveys by the keyword rules.",
        fontsize=9,
        color=t.muted,
    )
    save(fig, "churn-reasons", t)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        print("Running the demos...")
        folders = demo_outputs(Path(tmp))
        print("Running the AI-products backtest...")
        bt = backtest_predictions()
        for t in (LIGHT, DARK):
            style(t)
            fig_architecture(t)
            fig_accuracy(t, bt)
            fig_forecast(t, folders["forecast"])
            fig_reasons(t, folders["reasons"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
