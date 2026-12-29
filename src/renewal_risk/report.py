"""Write scoring results as files a team can use: a ranked CSV, a JSON summary and a Markdown brief."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .changes import headline as changes_headline
from .pipeline import ScoreResult, act_by_label, fmt_money, plural
from .provenance import SOURCES_COLUMN, sources_text, with_source
from .worklists import build_worklists, worklists_markdown, worklists_summary

CSV_COLUMNS = [
    "rank",
    "account_id",
    "account_name",
    "segment",
    "csm_owner",
    "arr",
    "renewal_date",
    "days_to_renewal",
    "act_by",
    "risk_tier",
    "renewal_window",
    "tier_reason",
    "churn_probability",
    "contraction_probability",
    "expected_arr_loss",
    "expected_downsell",
    "priority_arr",
    "health_score",
    "health_band",
    "confidence",
    "watermelon",
    "top_reason",
    "risk_drivers",
    "protective_factors",
    "scorecard_gaps",
    "alerts",
    "alert_ids",
    "save_play",
    "play_id",
    "play_owner",
    "play_timing",
    "play_motion",
    "play_cadence",
    "play_escalation",
    "play_actions",
    "play_talk_track",
    "play_exit_criteria",
    "supporting_plays",
    "model_churn_probability",
    "scorecard_churn_probability",
    "risk_source",
]


def _fmt_items(items: list[dict[str, Any]], key: str = "label") -> str:
    parts = []
    for it in items:
        if "value" in it:
            parts.append(with_source(f"{it[key]}: {it['value']}", it))
        elif "points" in it:
            parts.append(with_source(f"{it[key]} (-{it['points']} pts)", it))
        else:
            parts.append(with_source(str(it.get("message", it)), it))
    return "; ".join(parts)


def accounts_table(result: ScoreResult) -> pd.DataFrame:
    """Flat, spreadsheet-friendly version of the ranked accounts."""
    df = result.accounts.copy()
    if "act_by" in df.columns:
        df["act_by"] = pd.to_datetime(df["act_by"]).dt.strftime("%Y-%m-%d")
    df["risk_drivers"] = df["risk_drivers"].map(_fmt_items)
    df["protective_factors"] = df["protective_factors"].map(_fmt_items)
    df["scorecard_gaps"] = df["scorecard_gaps"].map(_fmt_items)
    df["alert_ids"] = df["alerts"].map(lambda xs: ",".join(a["id"] for a in xs))
    df["alerts"] = df["alerts"].map(lambda xs: "; ".join(with_source(a["message"], a) for a in xs))
    df["play_actions"] = df["play_actions"].map(lambda xs: " | ".join(xs))
    if "supporting_plays" in df.columns:
        df["supporting_plays"] = df["supporting_plays"].map(lambda xs: "; ".join(xs))
    added = [c for c in result.summary.get("add_on_fields", []) if c in df.columns and c not in CSV_COLUMNS]
    group_cols = [c for c in df.columns if c.endswith("_score") and c != "health_score" and c not in added]
    cols = [c for c in CSV_COLUMNS if c in df.columns] + group_cols + added
    if SOURCES_COLUMN in df.columns:
        df[SOURCES_COLUMN] = df[SOURCES_COLUMN].map(sources_text)
        cols.append(SOURCES_COLUMN)
    return df[cols]


_money = fmt_money


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]).replace("|", "/") for c in cols) + " |")
    return "\n".join(lines)


def _r3(v: object, nd: int = 3) -> str:
    return "" if v is None else f"{float(v):.{nd}f}"  # type: ignore[arg-type]


def markdown_report(
    result: ScoreResult,
    *,
    top: int = 15,
    briefs_md: str | None = None,
    worklists: list[dict[str, Any]] | None = None,
) -> str:
    """The Markdown report. Pass ``worklists`` if :func:`build_worklists` has already run on this result."""
    s, fc, a = result.summary, result.forecast, result.accounts
    tiers = s["accounts_by_tier"]
    lines = [
        f"# Renewal risk report: {s['profile_label']}",
        "",
        f"As of {s['as_of']}. {plural(s['accounts'], 'account')}, {_money(s['total_arr'])} ARR. "
        f"Risk source: {s['risk_source']}.",
        "",
    ]
    if s.get("this_week"):
        lines += ["## This week", "", *(f"- {line}" for line in s["this_week"]["lines"]), ""]
    ch = s.get("changes")
    if ch:
        lines += ["## What changed since the last run", "", changes_headline(ch, _money)]
        if ch["tier_moves_up"]:
            lines += [
                "",
                "**Moved up a tier** (largest expected loss first):",
                "",
                *(
                    f"- {m['account']} (#{m['rank']}): {m['from']} to {m['to']}, "
                    f"{_money(m['expected_arr_loss'])} at risk"
                    for m in ch["tier_moves_up"]
                ),
            ]
        if ch["new_alerts"]:
            lines += [
                "",
                "**New alerts:**",
                "",
                # Alert messages can contain semicolons, so each new alert gets its own line.
                *(
                    line
                    for x in ch["new_alerts"]
                    for line in [
                        f"- {x['account']} (#{x['rank']}, {x['risk_tier']})",
                        *(f"  - {msg}" for msg in x["alerts"]),
                    ]
                ),
            ]
        if ch["tier_moves_down"]:
            lines += [
                "",
                "**Moved down a tier:** "
                + ", ".join(f"{m['account']} ({m['from']} to {m['to']})" for m in ch["tier_moves_down"])
                + (
                    "."
                    if ch["moved_down"] <= len(ch["tier_moves_down"])
                    else f", and {ch['moved_down'] - len(ch['tier_moves_down'])} more."
                ),
            ]
        if not ch["alerts_compared"]:
            lines += [
                "",
                "_The previous file has no alert_ids column (it predates them), so new alerts were not compared._",
            ]
        lines.append("")
    lines += [
        "## Summary",
        "",
        f"- **Expected ARR loss (whole book):** {_money(s['expected_arr_loss'])}",
        "- **Priority tiers:** " + ", ".join(f"{k} {v} ({_money(s['arr_by_tier'][k])} ARR)" for k, v in tiers.items()),
        f"- **Watermelons (green score, model sees risk):** {s['watermelons']}",
        f"- **Lifted for a likely downsell (renewal at risk of shrinking, not of churning):** "
        f"{s.get('lifted_for_downsell', 0)}",
        f"- **Lifted for a large expected loss (among the biggest dollar risks in the book):** "
        f"{s.get('lifted_for_dollars', 0)}",
        f"- **Overdue renewals:** {s['overdue_renewals']}",
        f"- **Low-confidence scores (thin data):** {s['low_confidence_scores']}",
    ]
    by_window = s.get("tiers_by_window") or []
    if by_window:
        windows = list(dict.fromkeys(r["window"] for r in by_window))
        cells: dict[str, dict[str, str]] = {}
        for r in by_window:
            cells.setdefault(r["tier"], {"Tier": r["tier"]})[r["window"].capitalize()] = (
                f"{r['accounts']} ({_money(r['arr'])})" if r["accounts"] else "0"
            )
        lines += [
            "",
            "## Tiers by renewal window",
            "",
            "Accounts (ARR) in each tier by when they renew. Work a tier from the left: inside 90 days is "
            "negotiation time, 91 to 180 days is engagement time, later is planning.",
            "",
            _md_table(pd.DataFrame([cells[t] for t in cells], columns=["Tier", *(w.capitalize() for w in windows)])),
        ]
    if fc.get("accounts"):
        horizon = f"next {fc['horizon_days']} days" if fc.get("horizon_days") is not None else "all open renewals"
        lines += [
            "",
            f"## Gross revenue retention forecast ({horizon})",
            "",
            f"{plural(fc['accounts'], 'renewal')} worth {_money(fc['arr_up_for_renewal'])}. Expected GRR "
            f"**{fc['expected_grr']:.1%}** (P10 {fc['grr_p10']:.1%}, P50 {fc['grr_p50']:.1%}, "
            f"P90 {fc['grr_p90']:.1%}). Expected loss {_money(fc['expected_arr_loss'])}; "
            f"in a bad quarter (P90 loss) {_money(fc['arr_loss_p90'])}. "
            f"About {fc['expected_churned_logos']:.0f} logos expected to churn.",
            "",
            "_Monte Carlo over account-level churn and contraction probabilities, treated as independent, so the "
            "P10 understates correlated shocks._",
        ]
    bands = s.get("by_plan_size") or []
    if len(bands) > 1 or any("benchmark_grr" in b for b in bands):
        has_bench = any("benchmark_grr" in b for b in bands)
        table = pd.DataFrame(
            [
                {
                    "Monthly spend": b["band"],
                    "Accounts": b["accounts"],
                    "ARR": _money(b["arr"]),
                    "Exp. loss": _money(b["expected_arr_loss"]),
                    "Exp. GRR": f"{b['expected_grr']:.0%}" if b["expected_grr"] is not None else "n/a",
                    **({"AI-native median GRR": f"{b['benchmark_grr']:.0%}"} if has_bench else {}),
                }
                for b in bands
            ]
        )
        lines += ["", "## Retention by plan size", "", _md_table(table)]
        if has_bench:
            lines += [
                "",
                "_Benchmark: median GRR for AI-native products by monthly spend (ChartMogul, December 2025). "
                "Small self-serve plans churn far faster than committed spend, so read the bands separately "
                "rather than as one blended number._",
            ]
    view = a.head(top).copy()
    view["ARR"] = view["arr"].map(_money)
    view["Exp. loss"] = view["expected_arr_loss"].map(_money)
    view["Churn"] = view["churn_probability"].map(lambda p: f"{p:.0%}")
    show_downsell = s.get("downsell_modeled", True)
    view["Downsell"] = view["contraction_probability"].map(lambda p: f"{p:.0%}")
    view["Days"] = view["days_to_renewal"].map(lambda d: f"{d:.0f}")
    view["Act by"] = [
        act_by_label(w, d, s["as_of"]) for w, d in zip(view["act_by"], view["days_to_renewal"], strict=True)
    ]
    view["Health"] = [f"{s:.0f} {b}" for s, b in zip(view["health_score"], view["health_band"], strict=True)]
    view["Why"] = view["top_reason"]
    view["Play"] = view["save_play"]
    view["Account"] = [
        f"{name}{' (watermelon)' if w else ''}"
        for name, w in zip(view["account_name"].fillna(view["account_id"]), view["watermelon"], strict=True)
    ]
    lines += [
        "",
        f"## Top {len(view)} accounts by priority",
        "",
        "Ranked by expected loss, weighted by how soon each account renews. Act by is when work should start, so a "
        "large renewal later in the year can rank high before its date arrives.",
        "",
        _md_table(
            view[
                [
                    "rank",
                    "Act by",
                    "Account",
                    "ARR",
                    "Days",
                    "Health",
                    "Churn",
                    *(["Downsell"] if show_downsell else []),
                    "Exp. loss",
                    "risk_tier",
                    "Why",
                    "Play",
                ]
            ].rename(columns={"rank": "#", "risk_tier": "Tier"})
        ),
    ]
    if not show_downsell:
        lines += [
            "",
            f"_No downsell column: without a trained contraction model every account carries the same "
            f"{float(a['contraction_probability'].iloc[0]):.0%} default, which says nothing about any one account. "
            "Train on renewal history that includes renewed ARR to turn it on. Expected loss still counts the "
            "default._",
        ]
    plays = s.get("plays") or []
    if plays:
        lines += [
            "",
            "## Plays to run",
            "",
            "Primary plays for every account above the low tier, largest expected loss first. The account's risk "
            "tier sets how hard to run its play:",
            "",
            *(
                f"- **{name} ({info['motion']}):** {info['cadence']}. {info['escalation']}."
                for name, info in (s.get("play_tiers") or {}).items()
            ),
            "",
            _md_table(
                pd.DataFrame(
                    [
                        {
                            "Play": p["play"],
                            "Owner": p["owner"],
                            "Accounts": p["accounts"],
                            "By tier": ", ".join(f"{t} {n}" for t, n in p["by_tier"].items()),
                            "ARR": _money(p["arr"]),
                            "Exp. loss": _money(p["expected_arr_loss"]),
                        }
                        for p in plays
                    ]
                )
            ),
        ]
    lists = build_worklists(result) if worklists is None else worklists
    if lists:
        lines += [
            "",
            "## Work by CSM",
            "",
            "Accounts above the low tier with an act-by date in the next 30 days, plus overdue renewals. Each CSM's "
            "list, with plays and next steps, is in `worklists.md`.",
            "",
            _md_table(
                pd.DataFrame(
                    [
                        {
                            "CSM": w["csm"],
                            "Next 30 days": w["accounts"],
                            "Critical or high": w["critical_or_high"],
                            "ARR": _money(w["arr"]),
                            "Exp. loss": _money(w["expected_arr_loss"]),
                            "Later": w["later"],
                        }
                        for w in lists
                    ]
                )
            ),
        ]
    wm = a[a["watermelon"]].head(10)
    if len(wm):
        lines += [
            "",
            "## Watermelons",
            "",
            "Green on the scorecard, but the model rates them at several times the churn risk green accounts "
            "usually carry. Pressure-test these before the renewal conversation.",
            "",
        ]
        for _, r in wm.iterrows():
            drivers = _fmt_items(r["risk_drivers"]) or "see account detail"
            lines.append(
                f"- **{r.get('account_name') or r['account_id']}** ({_money(r['arr'])}, "
                f"{r['days_to_renewal']:.0f} days): {drivers}"
            )
    if len(result.drivers):
        d = result.drivers.head(8)
        lines += [
            "",
            "## What is driving risk across the book",
            "",
            _md_table(
                pd.DataFrame(
                    {
                        "Driver": d["driver"],
                        "Group": d["group_label"],
                        "Accounts": d["accounts"],
                        "Share of risk (ARR-weighted)": d["share_of_risk"].map(lambda x: f"{x:.0%}"),
                    }
                )
            ),
        ]
    if result.model_metrics.get("churn"):
        m = result.model_metrics["churn"]
        b = m.get("scorecard_baseline", {})
        bl = result.model_metrics.get("blend") or {}
        rows = [("Scorecard alone", b), ("Model alone", m)] + ([("Model + scorecard (used)", bl)] if bl else [])
        lines += [
            "",
            "## Model quality (cross-validated on training history)",
            "",
            _md_table(
                pd.DataFrame(
                    [
                        {
                            "Approach": n,
                            "ROC AUC": _r3(r.get("roc_auc")),
                            "PR AUC": _r3(r.get("pr_auc")),
                            "Brier": _r3(r.get("brier"), 4),
                            "Top-10% lift": _r3(r.get("lift_top_10pct"), 2),
                            "Churned ARR in top 20%": f"{r.get('arr_capture_top_20pct', 0):.0%}",
                        }
                        for n, r in rows
                    ]
                )
            ),
        ]
    if result.quality is not None:
        q = result.quality
        lines += ["", "## Data quality", "", f"{q.rows_in} rows read, {q.rows_out} scored."]
        lines += [f"- Left out {line}" for line in q.dropped_lines()]
        lines += [f"- {w}" for w in q.warnings]
        if q.unmapped_columns:
            lines.append("- Ignored columns: " + ", ".join(q.unmapped_columns))
    if briefs_md:
        lines += ["", "## Account briefs", "", briefs_md]
    return "\n".join(lines) + "\n"


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, float) and obj != obj:
        return None
    return obj


def write_outputs(
    result: ScoreResult,
    out_dir: str | Path,
    *,
    top: int = 15,
    briefs: list[dict[str, Any]] | None = None,
    briefs_md: str | None = None,
) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "accounts": out / "scored_accounts.csv",
        "summary": out / "summary.json",
        "report": out / "report.md",
        "worklists": out / "worklists.md",
    }
    accounts_table(result).to_csv(paths["accounts"], index=False)
    lists = build_worklists(result)
    payload: dict[str, Any] = {
        "summary": result.summary | {"worklists": worklists_summary(lists)},
        "drivers": result.drivers.to_dict(orient="records"),
        "model_metrics": result.model_metrics,
        "data_quality": result.quality.to_dict() if result.quality else None,
    }
    if briefs is not None:
        payload["briefs"] = briefs
    paths["summary"].write_text(json.dumps(_jsonable(payload), indent=2, default=str))
    paths["report"].write_text(markdown_report(result, top=top, briefs_md=briefs_md, worklists=lists))
    paths["worklists"].write_text(worklists_markdown(result, lists))
    return paths
