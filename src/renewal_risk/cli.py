"""Command-line interface: ``renewal-risk <command>``.

renewal-risk profiles                                    list industry profiles
renewal-risk inspect book.csv                            show how columns map and what data is thin
renewal-risk generate --profile ai_usage --out data/     write synthetic history and book CSVs
renewal-risk train history.csv --profile ai_usage        train and evaluate; writes model.json
renewal-risk score book.csv --model model.json           rank, explain and dollarize renewal risk
renewal-risk score book.csv --previous out/scored_accounts.csv   ...and say what changed since that run
renewal-risk demo --profile ai_usage                     all of the above on synthetic data
renewal-risk evaluate history.csv --profile saas         backtest on your history; writes evaluation.md
renewal-risk qbr book.csv --model model.json --account A-1   QBR deck and internal prep sheet for an account
renewal-risk qbr --demo                                  sample QBRs on synthetic data
renewal-risk uplift book.csv --model model.json          recommended renewal price increase per account, with why
renewal-risk uplift --demo                               a sample uplift plan on synthetic data
renewal-risk expand book.csv --model model.json          accounts ready to expand, sized, weighted and gated by risk
renewal-risk expand --demo                               sample expansion signals on synthetic data
renewal-risk forecast book.csv --model model.json        quarterly commit, most likely and best case, as GRR and NRR
renewal-risk forecast --demo                             a sample renewal forecast on synthetic data
renewal-risk reasons book.csv --notes notes.csv --history past.csv   why customers leave, in dollars, with fixes
renewal-risk reasons --demo                              sample churn reasons on synthetic notes
renewal-risk lapsed lapsed.csv                            lapsed support customers likely to return, with the quote
renewal-risk lapsed --demo                               a sample return-to-support forecast on synthetic data
renewal-risk saves tracker.csv --add out/scored_accounts.csv   track renewals, plays run and what happened to them
renewal-risk saves --demo                                a sample year of plays and outcomes on synthetic data
renewal-risk outreach book.csv --model model.json      draft the customer email behind each play; never sends
renewal-risk outreach --demo                            sample outreach drafts on synthetic data
renewal-risk sources list                                show installed data add-ons (Zendesk...)
renewal-risk sources test --sources sources.yaml         check add-on settings and credentials
renewal-risk zapier flows                                the ready-made Zapier flows and the event each uses
renewal-risk zapier send-sample --event risk.escalated   send a sample event to your Catch Hook to build a Zap
renewal-risk zapier guide --flow risk-escalation --crm HubSpot   step-by-step setup guide for one flow
renewal-risk zapier diagram                              every command, event and destination as a Mermaid chart
renewal-risk zapier check out/events.jsonl               check an events file against the shipped schemas
renewal-risk mcp                                         serve the book to Claude Desktop over MCP (read-only)
renewal-risk mcp --book book.csv --print-config          the Claude Desktop config entry for your own book
renewal-risk app                                         open the app in your browser, on this computer only
renewal-risk settings list                               the settings the app shows, their defaults and your values

Every command reads renewal-risk.settings.yaml from the current folder when there is one (the app's Settings
tab writes it), or the file named by --settings or $RENEWAL_RISK_SETTINGS. A --X-config file or flag still wins.

score, demo, uplift, outreach, expand, forecast, reasons and lapsed take --events (write events.jsonl) and
--notify (also POST them to the webhook in RENEWAL_RISK_WEBHOOK_URL). See docs/zapier.md.

Every command that reads a book takes --sources sources.yaml to pull add-on signals into it before scoring. The
--demo runs switch five simulated add-ons on, as the app does, unless --sources or --no-add-ons says otherwise.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from . import __version__, webhooks
from . import settings as rs
from .changes import headline as changes_headline
from .changes import load_previous
from .config import ConfigError, ScorecardConfig, list_profiles, load_config
from .expansion import find_expansion, load_expansion_config, write_expansion
from .forecast import (
    REP_CALL_FIELD,
    build_forecast,
    expansion_from_plan,
    load_expansion,
    load_forecast_config,
    simulated_rep_calls,
    write_forecast,
)
from .forecast import (
    headline as forecast_headline,
)
from .ingest import DataQualityReport, IngestError, ingest, load_mapping
from .lapsed import LapsedError, generate_lapsed, load_lapsed_config, plan_lapsed, read_lapsed, write_lapsed
from .lapsed import headline as lapsed_headline
from .model import RiskModel, train
from .narrate import MODEL as DEFAULT_CLAUDE_MODEL
from .narrate import narrate, to_markdown
from .outreach import TIER_ORDER as OUTREACH_TIERS
from .outreach import build_outreach, load_outreach_config, write_outreach
from .outreach import headline as outreach_headline
from .pipeline import ScoreResult, act_by_label, fmt_money, plural, score
from .playbook import load_playbook, missing_alert_plays
from .qbr import QbrError, build_qbr, default_accounts, load_history, load_qbr_config, write_qbr
from .reasons import (
    analyze_reasons,
    claude_available,
    estimate_calls,
    load_notes,
    load_reasons_config,
    lost_renewals,
    score_lost,
    write_reasons,
)
from .reasons import headline as reasons_headline
from .report import write_outputs
from .saves import (
    SAMPLE_NOTE,
    add_renewals,
    apply_outcomes,
    empty_tracker,
    generate_saves,
    load_saves_config,
    read_tracker,
    review_saves,
    tracker_csv,
    write_saves,
)
from .saves import headline as saves_headline
from .sources import SourceError, apply_sources, discover, get_source, load_sources_config
from .tables import read_table
from .uplift import load_uplift_config, plan_uplift, write_uplift


def simulated_sources() -> dict[str, dict[str, Any]]:
    """Every installed demo add-on that can simulate, switched on with simulated data: what the app opens with."""
    sources, _ = discover()
    return {
        name: {"simulate": True}
        for name, cls in sorted(sources.items())
        if cls.supports_simulation and getattr(cls, "in_demo", True)
    }


def _with_sources(
    args: argparse.Namespace, df: Any, as_of: date | None, quality: Any = None, *, simulate: bool = False
) -> Any:
    """Run the add-ons named in --sources and merge their signals; report what matched and what failed.

    With ``simulate`` and no --sources file, the demo add-ons run simulated, so the demo matches the app.
    """
    path = getattr(args, "sources", None)
    if path:
        sources = load_sources_config(path)
    elif simulate and not getattr(args, "no_add_ons", False):
        sources = simulated_sources()
    else:
        return df
    out, run = apply_sources(df, sources, as_of=as_of or date.today())
    for line in run.lines():
        print(line)
    if quality is not None:
        run.record(quality, out)
    return out


def _clip(text: str, width: int) -> str:
    """Fit text to a column at a word boundary, marking the cut with an ellipsis."""
    if len(text) <= width:
        return text
    cut = text[: width - 1].rsplit(" ", 1)[0].rstrip(" ,;:(")
    return (cut or text[: width - 1]) + "…"


def _settings(args: argparse.Namespace) -> rs.Settings:
    """The settings file for this run, read once: --settings, else $RENEWAL_RISK_SETTINGS, else ./ if present."""
    cached = getattr(args, "_settings_loaded", None)
    if cached is None:
        cached = rs.load_settings(getattr(args, "settings", None))
        args._settings_loaded = cached
        if cached.path is not None and not cached.empty:
            print(f"Using settings from {cached.path} ({len(cached.changed())} changed)", file=sys.stderr)
    return cached


def _section(args: argparse.Namespace, name: str) -> dict[str, Any] | None:
    return _settings(args).section(name) or None


def _config(args: argparse.Namespace) -> ScorecardConfig:
    return load_config(
        profile=getattr(args, "profile", None), path=getattr(args, "config", None), settings=_section(args, "scoring")
    )


def _profile_config(args: argparse.Namespace) -> ScorecardConfig:
    return load_config(args.profile, settings=_section(args, "scoring"))


def _as_of(args: argparse.Namespace) -> date | None:
    text = getattr(args, "as_of", None)
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise ValueError(f"--as-of needs a date like 2026-12-01, not {text!r}") from None


def _say_quality(report: DataQualityReport, what: str = "Your book") -> None:
    """Say on the terminal what was left out of the numbers, so a dropped renewal is never a surprise."""
    left_out = report.rows_in - report.rows_out
    if left_out:
        arr = sum(report.dropped_arr.values())
        print(
            f"{what}: {left_out} of {report.rows_in} rows left out"
            + (f", ${arr:,.0f} ARR not in the numbers below" if arr > 0 else "")
            + ". "
            + "; ".join(report.dropped_lines())
            + ".",
            file=sys.stderr,
        )
    for w in report.warnings:
        print(f"{what}: {w}", file=sys.stderr)


def _metrics_table(m: dict[str, Any], blend: dict[str, Any] | None) -> str:
    b = m.get("scorecard_baseline", {})
    rows = [("Scorecard alone", b), ("Model alone", m)] + ([("Model + scorecard", blend)] if blend else [])
    head = f"{'':22}{'ROC AUC':>9}{'PR AUC':>9}{'Brier':>9}{'Lift@10%':>10}{'ARR@20%':>9}"
    lines = [head]
    for name, r in rows:
        lines.append(
            f"{name:22}{r.get('roc_auc', float('nan')):>9.3f}{r.get('pr_auc', float('nan')):>9.3f}"
            f"{r.get('brier', float('nan')):>9.4f}{r.get('lift_top_10pct', float('nan')):>10.2f}"
            f"{r.get('arr_capture_top_20pct', float('nan')):>9.0%}"
        )
    return "\n".join(lines)


def _print_top(result: ScoreResult, n: int) -> None:
    s = result.summary
    if s.get("this_week"):
        print("\nThis week")
        for line in s["this_week"]["lines"]:
            print(f"  {line}")
    if s.get("changes"):
        print(f"  {changes_headline(s['changes'], fmt_money)}")
    print(
        f"\n{s['profile_label']}: {plural(s['accounts'], 'account')}, ${s['total_arr']:,.0f} ARR, "
        f"expected ARR loss ${s['expected_arr_loss']:,.0f}"
    )
    print(
        "Tiers: "
        + ", ".join(f"{k} {v}" for k, v in s["accounts_by_tier"].items())
        + f" | watermelons {s['watermelons']} | overdue {s['overdue_renewals']}"
    )
    watch = [r for r in s.get("tiers_by_window", []) if r["tier"] == "watch"]
    if watch and sum(r["accounts"] for r in watch):
        print("Watch by renewal window: " + ", ".join(f"{r['window']} {r['accounts']}" for r in watch))
    fc = result.forecast
    if fc.get("accounts"):
        print(
            f"GRR forecast ({plural(fc['accounts'], 'renewal')}): expected {fc['expected_grr']:.1%}, "
            f"P10 {fc['grr_p10']:.1%} to P90 {fc['grr_p90']:.1%}"
        )
    downsell = bool(s.get("downsell_modeled", True))
    print(
        f"\n{'#':>3}  {'Act by':11}{'Account':28}{'ARR':>12}{'Days':>6}{'Churn':>7}"
        + (f"{'Downsell':>9}" if downsell else "")
        + f"{'Exp. loss':>12}  {'Tier':9}Why"
    )
    for _, r in result.accounts.head(n).iterrows():
        name = _clip(str(r.get("account_name") or r["account_id"]), 26) + ("*" if r["watermelon"] else "")
        act = act_by_label(r["act_by"], r["days_to_renewal"], s["as_of"])
        print(
            f"{r['rank']:>3}  {act:11}{name:28}{r['arr']:>12,.0f}{r['days_to_renewal']:>6.0f}"
            f"{r['churn_probability']:>7.0%}"
            + (f"{r['contraction_probability']:>9.0%}" if downsell else "")
            + f"{r['expected_arr_loss']:>12,.0f}  "
            f"{r['risk_tier']:9}{_clip(str(r['top_reason']), 70)}"
        )
    if result.summary["watermelons"]:
        print("* watermelon: green on the scorecard, high risk in the model")
    if not downsell:
        print("No downsell column: every account has the same default until a contraction model is trained.")


# -- events for Zapier and other webhook tools -----------------------------------------------------------------


def _event_options(args: argparse.Namespace) -> webhooks.EventOptions:
    types = tuple(t.strip() for t in args.event_types.split(",") if t.strip()) if args.event_types else None
    for t in types or ():
        if t not in webhooks.EVENT_TYPES:
            raise ValueError(f"Unknown event type {t!r}; choose from {', '.join(webhooks.EVENT_TYPES)}")
    extra = tuple(c.strip() for c in (args.event_fields or "").split(",") if c.strip())
    return webhooks.EventOptions(
        types=types,
        escalate_tiers=tuple(t.strip() for t in args.escalate_tiers.split(",") if t.strip()),
        extra_fields=extra,
    )


def _emit(args: argparse.Namespace, events: list[dict[str, Any]], out: str | Path) -> None:
    """Write events.jsonl; with --notify, POST the first --max-events of them to the webhook."""
    if not (args.events or args.notify):
        return
    url = webhooks.url_from(args.webhook_url) if args.notify else None
    picked = webhooks.select(events, args.max_events)
    path = webhooks.write_events(events, Path(out) / "events.jsonl")
    tally = ", ".join(f"{k} {v}" for k, v in webhooks.counts(events).items()) or "none"
    print(f"\nEvents: {len(events)} ({tally}), written to {path}")
    if args.notify and url:
        if picked.held:
            print(f"Sending the first {len(picked.send)}; {len(picked.held)} held back by --max-events.")
        result = webhooks.post_events(picked.send, url, token=webhooks.token_from(None))
        print(f"Sent {result.sent} of {len(picked.send)} to {webhooks.describe_url(url)}.")
        for eid, why in result.failed[:5]:
            print(f"  not sent {eid}: {why}", file=sys.stderr)
        if result.failed:
            raise webhooks.WebhookError(f"{len(result.failed)} events were not sent; they are all in {path}.")


def _score_events(args: argparse.Namespace, result: ScoreResult, book: pd.DataFrame) -> None:
    if not (getattr(args, "events", False) or getattr(args, "notify", False)):
        return
    previous, previous_as_of = load_previous(args.previous) if args.previous else (None, None)
    opts = _event_options(args)
    if previous is None and (opts.wants("risk.escalated") or opts.wants("risk.improved")):
        print(
            "Note: risk.escalated and risk.improved events need --previous (an earlier run's scored_accounts.csv); "
            "none built."
        )
    events = webhooks.score_events(result, opts, previous=previous, previous_as_of=previous_as_of, book=book)
    _emit(args, events, args.out)


def cmd_zapier(args: argparse.Namespace) -> int:
    """The Zapier kit: list flows, print a schema or sample, send a sample to a Catch Hook to set up a Zap."""
    if args.action == "flows":
        for f in webhooks.flows():
            print(f"{f['id']:24} {f['name']} (event: {f['event_type']}; command: {f['command']})")
            print(f"{'':24} {f['summary']}")
        return 0
    if args.action == "guide":
        chosen = [webhooks.flow(args.flow)] if args.flow else webhooks.flows()
        if args.out:
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            for f in chosen:
                (out / f"zapier-{f['id']}.md").write_text(webhooks.flow_markdown(f, args.crm))
            print(f"Wrote {len(chosen)} setup guide(s) to {out}")
        else:
            print("\n\n".join(webhooks.flow_markdown(f, args.crm) for f in chosen))
        return 0
    if args.action == "events":
        for name, desc in webhooks.EVENT_TYPES.items():
            off = " (off unless named in --event-types)" if name in webhooks.DEFAULT_OFF else ""
            print(f"{name:20} {desc}{off}")
        return 0
    if args.action == "diagram":
        print(webhooks.flow_mermaid(webhooks.flow(args.flow)) if args.flow else webhooks.overview_mermaid())
        return 0
    if args.action == "check":
        if not args.file:
            raise ValueError("Give an events file: renewal-risk zapier check out/events.jsonl")
        events = webhooks.read_events(args.file)
        problems = webhooks.check_events(events)
        for line in problems[:50]:
            print(line, file=sys.stderr)
        if len(problems) > 50:
            print(f"...and {len(problems) - 50} more", file=sys.stderr)
        tally = ", ".join(f"{k} {v}" for k, v in webhooks.counts(events).items()) or "none"
        print(
            f"{webhooks._plural(len(events), 'event')} ({tally}): "
            + ("all match the schemas." if not problems else f"{webhooks._plural(len(problems), 'problem')}.")
        )
        return 1 if problems else 0
    names = [args.event] if args.event else list(webhooks.EVENT_TYPES)
    if args.action == "schema":
        if not args.event:
            raise ValueError("Name an event with --event (see: renewal-risk zapier events)")
        print(json.dumps(webhooks.schema(args.event), indent=2))
        return 0
    if args.action == "sample":
        if args.out:
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            for n in names:
                (out / f"{n}.json").write_text(json.dumps(webhooks.sample(n), indent=2) + "\n")
            print(f"Wrote {len(names)} sample events to {out}")
        else:
            shown = [webhooks.sample(n) for n in names]
            print(json.dumps(shown if len(shown) > 1 else shown[0], indent=2))
        return 0
    # send-sample: one synthetic event per type, marked test, so the Zap editor's "Test trigger" finds fields
    url = webhooks.url_from(args.webhook_url)
    events = [webhooks.sample(n) | {"test": True} for n in names]
    result = webhooks.post_events(events, url, token=webhooks.token_from(None))
    print(f"Sent {result.sent} of {len(events)} sample events to {webhooks.describe_url(url)}.")
    for eid, why in result.failed:
        print(f"  not sent {eid}: {why}", file=sys.stderr)
    return 0 if result.ok else 1


def app_command(args: argparse.Namespace) -> list[str]:
    """The streamlit command `renewal-risk app` runs: this machine only, no usage statistics."""
    from importlib import resources

    script = str(resources.files("renewal_risk").joinpath("app.py"))
    cmd = [sys.executable, "-m", "streamlit", "run", script, "--server.port", str(args.port)]
    cmd += ["--server.address", "0.0.0.0" if args.network else "localhost"]
    cmd += ["--browser.gatherUsageStats", "false", "--server.headless", "true" if args.no_browser else "false"]
    return cmd


def cmd_app(args: argparse.Namespace) -> int:
    import importlib.util
    import subprocess

    if importlib.util.find_spec("streamlit") is None:
        raise ValueError('The app needs Streamlit. Install it with: pip install "renewal-risk-scorer[app]"')
    env = dict(os.environ, RENEWAL_RISK_LOCAL="1")
    if getattr(args, "settings", None):
        env[rs.PATH_ENV] = str(Path(args.settings).expanduser().resolve())
    where = "any machine on your network" if args.network else "this computer only"
    print(f"Starting the app at http://localhost:{args.port} ({where}). Press Ctrl+C to stop.", file=sys.stderr)
    try:
        return subprocess.call(app_command(args), env=env)
    except KeyboardInterrupt:
        return 0


def cmd_settings(args: argparse.Namespace) -> int:
    if args.action == "path":
        p = rs.settings_path(args.settings)
        print(f"{p} ({'found' if p.exists() else 'not there yet; the app writes it'})")
        return 0
    if args.action == "template":
        data: dict[str, Any] = {}
        for f in rs.FIELDS:
            rs.write_path(data.setdefault(f.section, {}), f.path, rs.default_value(f, args.profile))
        print(rs.dump_settings(data), end="")
        return 0
    current = _settings(args)
    for section in rs.SECTIONS:
        print(f"{rs.SECTION_LABELS[section]} ({section})")
        mine = rs.effective(section, current, args.profile)
        for f in rs.FIELDS_BY_SECTION[section]:
            default, value = rs.default_value(f, args.profile), rs.read_path(mine, f.path)
            note = "" if value == default else f"  <- yours (default {rs.describe(f, default)})"
            print(f"  {f.path:44} {rs.describe(f, value)}{note}")
    if current.path is None:
        print(
            f"\nNo settings file: these are the built-in defaults. The app's Settings tab writes {rs.DEFAULT_FILENAME}."
        )
    return 0


def cmd_profiles(args: argparse.Namespace) -> int:
    for name, desc in list_profiles().items():
        print(f"{name:13} {desc}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    df, report = ingest(args.file, as_of=_as_of(args), mapping=load_mapping(args.mapping))
    print(report.summary())
    df = _with_sources(args, df, _as_of(args))
    cfg = _config(args)
    present = [f.name for f in cfg.model_features if f.name in df.columns and df[f.name].notna().any()]
    missing = [f.name for f in cfg.features if f.name not in present]
    print(f"\n{cfg.label}: {len(present)} of {len(cfg.model_features)} model signals present.")
    if missing:
        print("Not found (scored with reweighting): " + ", ".join(missing))
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    from .synth import (
        generate_book,
        generate_history,
        generate_quarterly_history,
        to_gainsight_export,
        to_salesforce_report,
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    as_of = _as_of(args) or date.today()
    generate_history(args.history, profile=args.profile, as_of=as_of, seed=args.seed).to_csv(
        out / f"{args.profile}_history.csv", index=False
    )
    book = generate_book(args.book, profile=args.profile, as_of=as_of, seed=args.seed + 4)
    book.to_csv(out / f"{args.profile}_book.csv", index=False)
    quarterly = generate_quarterly_history(book, profile=args.profile, as_of=as_of, seed=args.seed)
    quarterly.to_csv(out / f"{args.profile}_quarterly.csv", index=False)
    written = [f"{args.profile}_history.csv", f"{args.profile}_book.csv", f"{args.profile}_quarterly.csv"]
    if args.profile == "saas":
        to_salesforce_report(book).to_csv(out / "salesforce_report.csv", index=False)
        to_gainsight_export(book).to_csv(out / "gainsight_export.csv", index=False)
        written += ["salesforce_report.csv", "gainsight_export.csv"]
    print(f"Wrote {', '.join(written)} to {out} (as of {as_of}).")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    cfg = _config(args)
    df, report = ingest(args.history, as_of=_as_of(args), mapping=load_mapping(args.mapping), require_outcome=True)
    print(report.summary())
    model = train(df, cfg, seed=args.seed, stack_scorecard=not args.no_stack)
    m = model.churn.metrics
    print(f"\nChurn model, {m['evaluation']}, {m['n_rows']} renewals ({m['positives']} churned):")
    print(_metrics_table(m, model.blend.metrics if model.blend else None))
    if model.blend:
        print(f"Stack weights: model {model.blend.w_model:.2f}, scorecard {model.blend.w_scorecard:.2f}")
    if model.contraction:
        print(
            f"Contraction model ROC AUC {model.contraction.metrics['roc_auc']:.3f}; "
            f"typical contraction depth {model.contraction_depth:.0%}"
        )
    model.save(args.out)
    print(f"\nSaved {args.out}")
    return 0


def _previous(args: argparse.Namespace) -> dict[str, Any]:
    """score() arguments for --previous: an earlier run's scored_accounts.csv and its as-of date."""
    if not getattr(args, "previous", None):
        return {}
    previous, previous_as_of = load_previous(args.previous)
    return {"previous": previous, "previous_as_of": previous_as_of}


def _score(args: argparse.Namespace, cfg: ScorecardConfig, model: RiskModel | None) -> tuple[ScoreResult, pd.DataFrame]:
    df, report = ingest(args.book, as_of=_as_of(args), mapping=load_mapping(args.mapping))
    _say_quality(report)
    df = _with_sources(args, df, _as_of(args), report)
    return score(
        df,
        cfg,
        model,
        as_of=_as_of(args),
        horizon_days=args.horizon_days,
        quality=report,
        playbook=load_playbook(args.playbook),
        **_previous(args),
    ), df


def _write(result: ScoreResult, args: argparse.Namespace) -> None:
    model = getattr(args, "claude_model", None)
    briefs = narrate(result.accounts, top=args.narrate, model=model) if args.narrate else None
    paths = write_outputs(
        result, args.out, top=args.top, briefs=briefs, briefs_md=to_markdown(briefs) if briefs else None
    )
    _print_top(result, args.top)
    if briefs:
        sources = {b.get("source") for b in briefs}
        print(f"\nAccount briefs: {len(briefs)} ({', '.join(sorted(map(str, sources)))})")
    print("\nWrote " + ", ".join(str(p) for p in paths.values()))


def cmd_score(args: argparse.Namespace) -> int:
    model = RiskModel.load(args.model) if args.model else None
    if model is not None and not getattr(args, "profile", None) and not getattr(args, "config", None):
        args.profile = model.profile
    cfg = _config(args)
    if model is None:
        print(
            "No model given: using the scorecard's prior probability. Train on your renewal history for "
            "calibrated risk (renewal-risk train).",
            file=sys.stderr,
        )
    result, book = _score(args, cfg, model)
    _write(result, args)
    _score_events(args, result, book)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from .synth import generate_book, generate_history

    cfg = _profile_config(args)
    playbook = load_playbook(args.playbook)
    as_of = _as_of(args) or date.today()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Generating synthetic {cfg.label} data as of {as_of}...")
    hist, _ = ingest(
        generate_history(args.history, profile=args.profile, as_of=as_of), as_of=as_of, require_outcome=True
    )
    model = train(hist, cfg)
    model.save(out / "model.json")
    m = model.churn.metrics
    print(_metrics_table(m, model.blend.metrics if model.blend else None))
    book, report = ingest(generate_book(args.book, profile=args.profile, as_of=as_of), as_of=as_of)
    book = _with_sources(args, book, as_of, report, simulate=True)
    result = score(
        book,
        cfg,
        model,
        as_of=as_of,
        horizon_days=args.horizon_days,
        quality=report,
        playbook=playbook,
        **_previous(args),
    )
    _write(result, args)
    _score_events(args, result, book)
    return 0


def cmd_playbook(args: argparse.Namespace) -> int:
    """Validate a playbook and show which alerts, in which profiles, have no play behind them."""
    pb = load_playbook(args.playbook)
    cfgs = [_config(args)] if args.config else [load_config(p) for p in list_profiles()]
    print(f"Playbook OK: {len(pb.alerts)} alert plays, {len(pb.groups)} group plays, tiers {', '.join(pb.tiers)}")
    gaps = 0
    for cfg in cfgs:
        no_group = sorted(g.name for g in cfg.groups if g.name not in pb.groups)
        missing = missing_alert_plays((a.id for a in cfg.alerts), pb)
        if missing or no_group:
            gaps += 1
            print(
                f"  {cfg.profile}: alerts with no play: {', '.join(missing) or 'none'}; "
                f"groups with no play: {', '.join(no_group) or 'none'}"
            )
        else:
            print(f"  {cfg.profile}: every alert and group has a play")
    return 1 if gaps else 0


DEMO_QBR_ACCOUNTS = ("A-90001", "A-90004")  # Halcyon Freight (the watermelon) and Ironleaf (healthy)


def cmd_qbr(args: argparse.Namespace) -> int:
    qbr_config = load_qbr_config(args.qbr_config)
    note = ""
    history: pd.DataFrame | None
    if args.demo:
        from .synth import generate_book, generate_history, generate_quarterly_history

        args.profile = args.profile or "ai_usage"
        cfg = _profile_config(args)
        as_of = _as_of(args) or date.today()
        print(f"Generating synthetic {cfg.label} data as of {as_of}...")
        hist, _ = ingest(generate_history(4000, profile=args.profile, as_of=as_of), as_of=as_of, require_outcome=True)
        model: RiskModel | None = train(hist, cfg)
        raw = generate_book(600, profile=args.profile, as_of=as_of)
        book, report = ingest(raw, as_of=as_of)
        book = _with_sources(args, book, as_of, report, simulate=True)
        history = generate_quarterly_history(book, profile=args.profile, as_of=as_of)
        Path(args.out).mkdir(parents=True, exist_ok=True)
        history.to_csv(Path(args.out) / "sample_quarterly_history.csv", index=False)
        result = score(
            book,
            cfg,
            model,
            as_of=as_of,
            horizon_days=args.horizon_days,
            quality=report,
            playbook=load_playbook(args.playbook),
        )
        accounts = args.account or [*default_accounts(result, 1), *DEMO_QBR_ACCOUNTS]
        note = "Prepared from synthetic sample data"
    else:
        if not args.book:
            raise QbrError("Give a book CSV to score, or use --demo")
        model = RiskModel.load(args.model) if args.model else None
        if model is not None and not args.profile and not args.config:
            args.profile = model.profile
        cfg = _config(args)
        book, report = ingest(args.book, as_of=_as_of(args), mapping=load_mapping(args.mapping))
        _say_quality(report)
        book = _with_sources(args, book, _as_of(args), report)
        result = score(
            book,
            cfg,
            model,
            as_of=_as_of(args),
            horizon_days=args.horizon_days,
            quality=report,
            playbook=load_playbook(args.playbook),
        )
        history = load_history(args.history) if args.history else None
        accounts = list(args.account or []) + default_accounts(result, args.top)
        if not accounts:
            raise QbrError("Name an account with --account (ID or name), or use --top N")
    seen: set[str] = set()
    for key in accounts:
        q = build_qbr(result, book, key, history=history, config=qbr_config, note=note)
        if q.account_id in seen:
            continue
        seen.add(q.account_id)
        paths = write_qbr(q, args.out)
        tier = q.prep.get("tier", "")
        print(f"{q.account_name} ({q.account_id}, {tier}): {paths['deck_html'].parent}")
    print("\nEach folder has qbr.html and qbr.md (the customer deck) and prep.md (internal: don't share).")
    return 0


def cmd_outreach(args: argparse.Namespace) -> int:
    config = load_outreach_config(args.outreach_config, settings=_section(args, "outreach"))
    qbr_config = load_qbr_config(args.qbr_config)
    if args.claude and not claude_available():
        raise ValueError("--claude needs the anthropic package and ANTHROPIC_API_KEY set")
    note = ""
    as_of: date | None
    if args.demo:
        from .synth import generate_book, generate_history

        args.profile = args.profile or "ai_usage"
        cfg = _profile_config(args)
        as_of = _as_of(args) or date.today()
        print(f"Generating synthetic {cfg.label} data as of {as_of}...")
        hist, _ = ingest(generate_history(4000, profile=args.profile, as_of=as_of), as_of=as_of, require_outcome=True)
        model: RiskModel | None = train(hist, cfg)
        book, report = ingest(generate_book(600, profile=args.profile, as_of=as_of), as_of=as_of)
        book = _with_sources(args, book, as_of, report, simulate=True)
        note = "Drafted from synthetic sample data"
    else:
        if not args.book:
            raise QbrError("Give a book CSV to score, or use --demo")
        model = RiskModel.load(args.model) if args.model else None
        if model is not None and not args.profile and not args.config:
            args.profile = model.profile
        cfg = _config(args)
        as_of = _as_of(args)
        book, report = ingest(args.book, as_of=as_of, mapping=load_mapping(args.mapping))
        _say_quality(report)
        book = _with_sources(args, book, as_of, report)
    result = score(
        book,
        cfg,
        model,
        as_of=as_of,
        horizon_days=args.horizon_days,
        quality=report,
        playbook=load_playbook(args.playbook),
    )
    tiers = [t.strip() for t in args.tiers.split(",")] if args.tiers else None
    plan = build_outreach(
        result,
        book,
        accounts=args.account,
        top=args.top,
        tiers=tiers,
        config=config,
        qbr_config=qbr_config,
        claude=args.claude,
        model=args.claude_model,
        note=note,
    )
    paths = write_outreach(plan, args.out)
    print(outreach_headline(plan))
    print(f"Wrote {paths['markdown']}, {paths['csv']} and {paths['json']}.")
    print("Nothing was sent. Each draft has an internal section (don't share) under the customer-facing text.")
    if args.events or args.notify:
        # Events carry the drafts to a webhook (for a draft in the CSM's mailbox); nothing goes to a customer.
        _emit(args, webhooks.outreach_events(plan, _event_options(args), book=book), args.out)
    return 0


def cmd_uplift(args: argparse.Namespace) -> int:
    rules = load_uplift_config(args.uplift_config, index_pct=args.index_pct, settings=_section(args, "uplift"))
    model: RiskModel | None
    as_of: date | None
    if args.demo:
        from .synth import generate_book, generate_history

        args.profile = args.profile or "saas"
        cfg = _profile_config(args)
        as_of = _as_of(args) or date.today()
        print(f"Generating synthetic {cfg.label} data as of {as_of}...")
        hist, _ = ingest(generate_history(4000, profile=args.profile, as_of=as_of), as_of=as_of, require_outcome=True)
        model = train(hist, cfg)
        book, report = ingest(generate_book(600, profile=args.profile, as_of=as_of), as_of=as_of)
        book = _with_sources(args, book, as_of, report, simulate=True)
    else:
        if not args.book:
            raise ValueError("Give a book CSV to plan, or use --demo")
        model = RiskModel.load(args.model) if args.model else None
        if model is not None and not args.profile and not args.config:
            args.profile = model.profile
        args.profile = args.profile or "saas"
        cfg = _config(args)
        as_of = _as_of(args)
        book, report = ingest(args.book, as_of=as_of, mapping=load_mapping(args.mapping))
        _say_quality(report)
        book = _with_sources(args, book, as_of, report)
    result = score(book, cfg, model, as_of=as_of, quality=report, playbook=load_playbook(args.playbook))
    plan = plan_uplift(result, book, rules, model)
    paths = write_uplift(plan, args.out, top=args.top)
    s, ba = plan.summary, plan.summary["by_action"]
    print(
        f"\n{fmt_money(s['arr_added'])} ARR added across {s['accounts_raised']} increases "
        f"(average {s['avg_uplift_raised_pct']:.1f}%), {fmt_money(s['risk_adjusted_arr_added'])} after churn risk."
    )
    print(
        f"Raise {ba['full']['accounts']}, index only {ba['index_only']['accounts']}, "
        f"hold flat {ba['hold']['accounts']}, price locked {ba['locked']['accounts']}."
    )
    mc = s["model_check"]
    check = f"lowered {mc['lowered']} increases" if mc["used"] else f"not run, {mc['why_not']}"
    print(f"Model check: {check}.")
    for p in paths.values():
        print(f"  wrote {p}")
    if args.events or args.notify:
        opts = dataclasses.replace(_event_options(args), notice_window_days=args.notice_window_days)
        _emit(args, webhooks.uplift_events(plan, opts, book=book), args.out)
    return 0


def cmd_expand(args: argparse.Namespace) -> int:
    rules = load_expansion_config(args.expansion_config, settings=_section(args, "expansion"))
    model: RiskModel | None
    as_of: date | None
    if args.demo:
        from .synth import generate_book, generate_history

        args.profile = args.profile or "ai_usage"
        cfg = _profile_config(args)
        as_of = _as_of(args) or date.today()
        print(f"Generating synthetic {cfg.label} data as of {as_of}...")
        hist, _ = ingest(generate_history(4000, profile=args.profile, as_of=as_of), as_of=as_of, require_outcome=True)
        model = train(hist, cfg)
        book, report = ingest(generate_book(600, profile=args.profile, as_of=as_of), as_of=as_of)
        book = _with_sources(args, book, as_of, report, simulate=True)
    else:
        if not args.book:
            raise ValueError("Give a book CSV to read, or use --demo")
        model = RiskModel.load(args.model) if args.model else None
        if model is not None and not args.profile and not args.config:
            args.profile = model.profile
        args.profile = args.profile or "saas"
        cfg = _config(args)
        as_of = _as_of(args)
        book, report = ingest(args.book, as_of=as_of, mapping=load_mapping(args.mapping))
        _say_quality(report)
        book = _with_sources(args, book, as_of, report)
    result = score(book, cfg, model, as_of=as_of, quality=report, playbook=load_playbook(args.playbook))
    plan = find_expansion(result, book, rules)
    paths = write_expansion(plan, args.out, top=args.top)
    if args.events or args.notify:
        opts = _event_options(args)
        if args.include_care:
            opts = dataclasses.replace(opts, expansion_statuses=("target", "care"))
        expansion_events = webhooks.expansion_events(plan, opts, book=book)
    s, bs = plan.summary, plan.summary["by_status"]
    print(
        f"\n{fmt_money(s['expected_arr'])} expected expansion ({fmt_money(s['potential_arr'])} potential) across "
        f"{bs['target']['accounts'] + bs['care']['accounts']} accounts."
    )
    print(
        f"Targets {bs['target']['accounts']}, expand with care {bs['care']['accounts']}, "
        f"fix first {bs['fix_first']['accounts']} ({fmt_money(s['held_back_potential_arr'])} potential held back)."
    )
    if s["nrr"]["expected_nrr"] is not None:
        print(
            f"Expected GRR {s['nrr']['expected_grr']:.1%}; with expected expansion, NRR {s['nrr']['expected_nrr']:.1%} "
            "(before price increases)."
        )
    for p in paths.values():
        print(f"  wrote {p}")
    if args.events or args.notify:
        _emit(args, expansion_events, args.out)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from .evaluate import backtest
    from .evaluate import to_markdown as backtest_markdown

    results = []
    if args.demo:
        from .synth import generate_history

        as_of = _as_of(args) or date.today()
        for profile in list_profiles():
            print(f"Backtesting {profile} on synthetic history...")
            hist, _ = ingest(
                generate_history(args.history, profile=profile, as_of=as_of, seed=args.seed),
                as_of=as_of,
                require_outcome=True,
            )
            results.append(backtest(hist, load_config(profile), source="synthetic data", seed=args.seed))
        intro = (
            "These numbers come from the bundled synthetic data, so they show the method works end to end; they are "
            "not a benchmark. Run the same backtest on your own history with "
            "`renewal-risk evaluate past_renewals.csv --profile saas`."
        )
    else:
        if not args.history_file:
            print("error: pass a history CSV, or --demo for synthetic data", file=sys.stderr)
            return 2
        cfg = _config(args)
        hist, report = ingest(
            args.history_file, as_of=_as_of(args), mapping=load_mapping(args.mapping), require_outcome=True
        )
        print(report.summary())
        results.append(backtest(hist, cfg, test_share=args.test_share, source=Path(args.history_file).name))
        intro = ""
    md = backtest_markdown(results, intro=intro)
    Path(args.out).write_text(md)
    for r in results:
        m = r.methods["blend"]
        print(
            f"{r.profile_label}: ROC AUC {m.get('roc_auc')} (scorecard alone {r.methods['scorecard'].get('roc_auc')}), "
            f"actual GRR {r.grr['actual']:.1%} vs forecast {r.grr['p10']:.1%} to {r.grr['p90']:.1%}"
        )
    print(f"Wrote {args.out}")
    return 0


def cmd_sources(args: argparse.Namespace) -> int:
    if args.action == "list":
        sources, problems = discover()
        for name, cls in sorted(sources.items()):
            print(f"{name:12} {cls.label}: {cls.description}")
            print(f"{'':12} settings: {', '.join(f.name for f in cls.fields)}")
        for p in problems:
            print(f"warning: {p}", file=sys.stderr)
        return 0
    if not args.sources:
        print("error: pass --sources sources.yaml (see examples/sources.yaml)", file=sys.stderr)
        return 2
    failed = 0
    for name, cfg in load_sources_config(args.sources).items():
        try:
            print(get_source(name).test_connection(cfg))
        except SourceError as err:
            failed += 1
            print(f"{name}: {err}", file=sys.stderr)
    return 1 if failed else 0


def cmd_forecast(args: argparse.Namespace) -> int:
    rules = load_forecast_config(
        args.forecast_config, fiscal_year_start_month=args.fiscal_year_start, settings=_section(args, "forecast")
    )
    model: RiskModel | None
    as_of: date | None
    if args.demo:
        from .synth import generate_book, generate_history

        args.profile = args.profile or "saas"
        cfg = _profile_config(args)
        as_of = _as_of(args) or date.today()
        print(f"Generating synthetic {cfg.label} data as of {as_of}...")
        hist, _ = ingest(generate_history(4000, profile=args.profile, as_of=as_of), as_of=as_of, require_outcome=True)
        model = train(hist, cfg)
        book, report = ingest(generate_book(600, profile=args.profile, as_of=as_of), as_of=as_of)
        book = _with_sources(args, book, as_of, report, simulate=True)
    else:
        if not args.book:
            raise ValueError("Give a book CSV to forecast, or use --demo")
        model = RiskModel.load(args.model) if args.model else None
        if model is not None and not args.profile and not args.config:
            args.profile = model.profile
        args.profile = args.profile or "saas"
        cfg = _config(args)
        as_of = _as_of(args)
        book, report = ingest(args.book, as_of=as_of, mapping=load_mapping(args.mapping))
        _say_quality(report)
        book = _with_sources(args, book, as_of, report)
    result = score(book, cfg, model, as_of=as_of, quality=report, playbook=load_playbook(args.playbook))
    if args.demo and REP_CALL_FIELD not in book.columns:
        calls = simulated_rep_calls(result.accounts)
        book = book.merge(
            pd.DataFrame({"account_id": result.accounts["account_id"], REP_CALL_FIELD: calls.to_numpy()}),
            on="account_id",
            how="left",
        )
        print("Rep forecast calls simulated for the demo.")
    plan = (
        None
        if args.no_uplift
        else plan_uplift(result, book, load_uplift_config(args.uplift_config, settings=_section(args, "uplift")), model)
    )
    if args.expansion and args.with_expansion:
        raise ValueError("Use --expansion or --with-expansion, not both")
    expansion = load_expansion(args.expansion) if args.expansion else None
    if args.with_expansion:
        xplan = find_expansion(
            result, book, load_expansion_config(args.expansion_config, settings=_section(args, "expansion"))
        )
        expansion = expansion_from_plan(xplan)
        print(
            f"Expansion from the expansion finder: {fmt_money(xplan.summary['expected_arr'])} expected across "
            f"{len(expansion)} accounts (fix-first accounts left out)."
        )
    fc = build_forecast(result, book, uplift=plan, model=model, expansion=expansion, config=rules)
    paths = write_forecast(fc, args.out)
    print()
    for line in forecast_headline(fc):
        print(line)
    for p in paths.values():
        print(f"  wrote {p}")
    if args.events or args.notify:
        ev = webhooks.forecast_event(fc, _event_options(args))
        _emit(args, [ev] if ev else [], args.out)
    return 0


def cmd_reasons(args: argparse.Namespace) -> int:
    rules = load_reasons_config(args.reasons_config, settings=_section(args, "reasons"))
    playbook = load_playbook(args.playbook)
    open_result: ScoreResult | None = None
    lost: pd.DataFrame | None = None
    as_of: date | None
    if args.demo:
        from .notes_synth import generate_notes
        from .synth import generate_book, generate_history

        args.profile = args.profile or "ai_usage"
        cfg = _profile_config(args)
        as_of = _as_of(args) or date.today()
        print(f"Generating synthetic {cfg.label} data and notes as of {as_of}...")
        hist, _ = ingest(generate_history(4000, profile=args.profile, as_of=as_of), as_of=as_of, require_outcome=True)
        model = train(hist, cfg)
        book, report = ingest(generate_book(600, profile=args.profile, as_of=as_of), as_of=as_of)
        book = _with_sources(args, book, as_of, report, simulate=True)
        open_result = score(book, cfg, model, as_of=as_of, quality=report, playbook=playbook)
        lost = score_lost(lost_renewals(hist, as_of, args.lookback_days), cfg, playbook=playbook)
        notes = generate_notes(open_result.accounts, lost, profile=args.profile, as_of=as_of)
    else:
        if not args.notes:
            raise ValueError("Give a notes CSV with --notes (account_id, date, source, text), or use --demo")
        if not args.book and not args.history:
            raise ValueError("Give past renewals with --history, open renewals as a book CSV, or both")
        model_obj = RiskModel.load(args.model) if args.model else None
        if model_obj is not None and not args.profile and not args.config:
            args.profile = model_obj.profile
        args.profile = args.profile or "saas"
        cfg = _config(args)
        as_of = _as_of(args)
        mapping = load_mapping(args.mapping)
        notes = load_notes(args.notes)
        if args.history:
            hist, hist_report = ingest(args.history, as_of=as_of, mapping=mapping, require_outcome=True)
            _say_quality(hist_report, "Past renewals")
            lost = score_lost(lost_renewals(hist, as_of or date.today(), args.lookback_days), cfg, playbook=playbook)
        if args.book:
            book, report = ingest(args.book, as_of=as_of, mapping=mapping)
            _say_quality(report)
            book = _with_sources(args, book, as_of, report)
            open_result = score(book, cfg, model_obj, as_of=as_of, quality=report, playbook=playbook)
    if args.classifier == "claude":
        if not claude_available():
            raise ValueError("--classifier claude needs the anthropic package and ANTHROPIC_API_KEY set")
        print(f"Asking Claude to label {len(notes)} notes in about {estimate_calls(len(notes))} calls...")
    rep = analyze_reasons(
        notes,
        open_result=open_result,
        lost=lost,
        config=rules,
        classifier=args.classifier,
        model=args.claude_model,
        playbook=playbook,
        lookback_days=args.lookback_days,
    )
    paths = write_reasons(rep, args.out, top=args.top)
    print()
    for line in reasons_headline(rep.summary, rep.config):
        print(line)
    c = rep.summary["classifier"]
    if c.get("method") == "claude":
        print(f"Claude labels kept after checks: {c['accepted']} of {rep.summary['notes']}; the rest used the rules.")
    elif args.classifier == "rules":
        print(
            f"Notes labeled by keyword rules. --classifier claude would read them in about "
            f"{estimate_calls(rep.summary['notes'])} Claude calls."
        )
    for p in paths.values():
        print(f"  wrote {p}")
    if args.events or args.notify:
        as_of_day = as_of or date.today()
        lines = reasons_headline(rep.summary, rep.config)
        rs = rep.summary | {"profile": args.profile, "profile_label": cfg.label}
        ev = webhooks.reasons_event(rs, _event_options(args), as_of=as_of_day, headline=lines)
        _emit(args, [ev] if ev else [], args.out)
    return 0


def cmd_lapsed(args: argparse.Namespace) -> int:
    rules = load_lapsed_config(args.lapsed_config, settings=_section(args, "lapsed"))
    as_of = _as_of(args) or date.today()
    if args.demo:
        print(f"Generating {args.accounts_n} synthetic lapsed support customers as of {as_of}...")
        accounts = generate_lapsed(args.accounts_n, as_of=as_of)
    else:
        if not args.accounts:
            raise ValueError("Give a CSV of lapsed support customers, or use --demo")
        accounts = read_lapsed(args.accounts)
    plan = plan_lapsed(accounts, rules, as_of=as_of)
    paths = write_lapsed(plan, args.out, top=args.top)
    print()
    for line in lapsed_headline(plan):
        print(line)
    for p in paths.values():
        print(f"  wrote {p}")
    if args.events or args.notify:
        _emit(args, webhooks.winback_events(plan, _event_options(args)), args.out)
    return 0


def _keep_tracker(path: Path, text: str) -> None:
    """Write the tracker, keeping the last version beside it: the team's own notes live in this file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.with_name(f"{path.stem}.previous{path.suffix}").write_bytes(path.read_bytes())
    fresh = path.with_name(f".{path.name}.new")
    fresh.write_text(text, encoding="utf-8")
    fresh.replace(path)


def cmd_saves(args: argparse.Namespace) -> int:
    rules = load_saves_config(args.saves_config, settings=_section(args, "saves"))
    fiscal = load_forecast_config(settings=_section(args, "forecast")).fiscal_year_start_month
    as_of = _as_of(args) or date.today()
    warnings: list[str] = []
    if args.demo:
        if args.tracker or args.add or args.forecast or args.outcomes:
            raise ValueError("--demo builds its own tracker: leave out the files, or leave out --demo")
        from .synth import generate_book, generate_history

        print(f"Building a synthetic year of plays and renewals as of {as_of}...")
        cfg = _profile_config(args)
        hist, _ = ingest(generate_history(4000, profile=args.profile, as_of=as_of), as_of=as_of, require_outcome=True)
        book, _ = ingest(generate_book(600, profile=args.profile, as_of=as_of), as_of=as_of)
        tracker = generate_saves(
            hist, cfg, as_of=as_of, open_book=score(book, cfg, train(hist, cfg), as_of=as_of).accounts
        )
        path = Path(args.out) / "save_tracker.csv"
        _keep_tracker(path, tracker_csv(tracker))
        print(f"{SAMPLE_NOTE}\n  wrote {path}")
    else:
        if not args.tracker:
            raise ValueError("Name your tracker file, such as save_tracker.csv, or use --demo")
        path = Path(args.tracker)
        if args.forecast and not args.add:
            raise ValueError("--forecast goes with --add: it holds the forecast call for the renewals being added")
        if path.exists():
            tracker, warnings = read_tracker(path)
        elif args.add:
            tracker = empty_tracker()
        else:
            raise FileNotFoundError(
                f"No tracker at {path} yet. Start one from a scored book: "
                f"renewal-risk saves {path} --add out/scored_accounts.csv"
            )
        before = tracker_csv(tracker)
        if args.add:
            scored, scored_on = load_previous(args.add)
            day = date.fromisoformat(scored_on[:10]) if scored_on else as_of
            calls = read_table(args.forecast, dtype={"account_id": str}) if args.forecast else None
            tracker, added = add_renewals(tracker, scored, as_of=day, forecast=calls, config=rules)
            print(f"Added {plural(added, 'renewal')} from {args.add}. Ones already tracked keep their first call.")
        if args.outcomes:
            closed, report = ingest(
                args.outcomes, as_of=as_of, mapping=load_mapping(args.mapping), require_outcome=True
            )
            _say_quality(report, "Closed renewals")
            tracker, n = apply_outcomes(tracker, closed, config=rules)
            print(f"Filled in {plural(n['filled'], 'outcome')} from {args.outcomes}.")
            if n["unmatched"]:
                print(f"  {plural(n['unmatched'], 'closed renewal')} in that file not in the tracker, skipped.")
            if n["disagree"]:
                print(
                    f"  {plural(n['disagree'], 'outcome')} there differ from the tracker, which was kept. Check them."
                )
        if tracker_csv(tracker) != before or not path.exists():
            _keep_tracker(path, tracker_csv(tracker))
            print(f"  wrote {path}")
    result = review_saves(tracker, rules, as_of=as_of, warnings=warnings, fiscal_year_start_month=fiscal)
    paths = write_saves(result, args.out)
    print()
    for line in saves_headline(result):
        print(line)
    for w in result.summary["warnings"]:
        print(f"Check: {w}", file=sys.stderr)
    if not result.summary["closed"]:
        print(
            f"\nNext: open {path} in a spreadsheet. Write yes in play_run when the recommended play was run (or name "
            "another play), with the date in play_started. When a renewal closes, write renewed, contracted or "
            "churned in outcome, and what it renewed at in renewed_arr. Then run this again."
        )
    for p in paths.values():
        print(f"  wrote {p}")
    return 0


def cmd_claude_eval(args: argparse.Namespace) -> int:
    from . import claude_eval as ce
    from .narrate import default_model

    features = [f.strip() for f in args.features.split(",") if f.strip()] if args.features else list(ce.FEATURES)
    bad = [f for f in features if f not in ce.FEATURES]
    if bad:
        raise ValueError(f"Unknown feature {', '.join(bad)}; choose from {', '.join(ce.FEATURES)}")
    if args.rebuild:
        cases = ce.build_cases()
        ce.write_data(cases, ce.build_fixtures(cases), args.rebuild)
        print(f"wrote cases.json and fixtures.json to {args.rebuild}")
        return 0
    model = args.claude_model or default_model()
    est = ce.estimate(features=features, model=model, price_in=args.price_in, price_out=args.price_out)
    if args.estimate:
        print("\n".join(ce.estimate_markdown(est)))
        return 0
    if args.live:
        from .narrate import _client

        client = _client()
        if client is None:
            raise ValueError(
                "--live needs the anthropic package and ANTHROPIC_API_KEY set in your environment; "
                "nothing was sent. Run without --live to replay the saved responses for free."
            )
        print(
            f"Live run on {model}: {est['calls']} Claude calls, about ${est['typical_usd']:.2f} "
            f"(at most ${est['ceiling_usd']:.2f})."
        )
        if est["ceiling_usd"] > args.max_cost:
            raise ValueError(
                f"The most this run could cost (${est['ceiling_usd']:.2f}) is above --max-cost "
                f"${args.max_cost:.2f}; nothing was sent. Raise --max-cost or pick fewer --features."
            )
        result, recording = ce.live(client, features=features, model=model)
        paths = ce.write_report(result, args.out, est=est, recording=recording)
    else:
        result = ce.replay(args.recording, features=features)
        paths = ce.write_report(result, args.out, est=est)
    summary = ce.summarize(result)
    if result.source == "fixtures":
        print("Replayed the bundled fixtures: rules output with planted mistakes, not Claude. Free, no API call.")
    for f, s in summary["features"].items():
        k = s["kept_by_tool"]
        print(
            f"{ce.FEATURE_LABELS[f]}: tool kept {k['kept']} of {k['of']}"
            + (f", {s['stale']} stale" if s["stale"] else "")
        )
    if summary.get("actual_cost_usd") is not None and result.source == "live":
        print(f"This run cost ${summary['actual_cost_usd']:.2f} by the API's token counts.")
    for path in paths.values():
        print(f"  wrote {path}")
    return 0


MCP_FILE_ARGS = (
    "book",
    "model",
    "history",
    "notes",
    "quarterly_history",
    "lapsed",
    "saves",
    "mapping",
    "sources",
    "playbook",
)


def _mcp_loader(args: argparse.Namespace) -> Any:
    """What `renewal-risk mcp` serves: the book named by --book, or the synthetic sample."""
    from .ask import DEFAULT_PROFILE, BookSession

    as_of = _as_of(args)
    if args.book:
        return lambda: BookSession.from_files(
            args.book,
            profile=args.profile,
            model=args.model,
            history=args.history,
            notes=args.notes,
            quarterly=args.quarterly_history,
            lapsed=args.lapsed,
            saves=args.saves,
            mapping=args.mapping,
            sources=args.sources,
            settings=args.settings,
            playbook=args.playbook,
            as_of=as_of,
        )
    if any(getattr(args, k) for k in MCP_FILE_ARGS):
        raise ValueError("Give your open renewals with --book; the other files go with it")
    return lambda: BookSession.sample(
        args.profile or DEFAULT_PROFILE, as_of=as_of, settings=args.settings, add_ons=not args.no_add_ons
    )


def mcp_client_config(args: argparse.Namespace) -> dict[str, Any]:
    """The entry for claude_desktop_config.json that starts this server with these options, full paths included."""
    cmd = ["-m", "renewal_risk.cli", "mcp"]
    for name in MCP_FILE_ARGS:
        value = getattr(args, name)
        if value:
            path = Path(value).expanduser().resolve()
            if not path.exists():
                raise ValueError(f"--{name.replace('_', '-')} {value}: no such file")
            cmd += [f"--{name.replace('_', '-')}", str(path)]
    for name in ("profile", "as_of"):
        value = getattr(args, name)
        if value:
            cmd += [f"--{name.replace('_', '-')}", str(value)]
    if args.no_add_ons:
        cmd.append("--no-add-ons")
    found = rs.load_settings(args.settings)
    if found.path is not None and not found.empty:  # Claude Desktop starts servers in another folder
        cmd += ["--settings", str(Path(found.path).resolve())]
    # Keep the venv path as is: resolving the symlink would point at the system Python, without this package.
    return {"mcpServers": {"renewal-risk": {"command": str(Path(sys.executable).absolute()), "args": cmd}}}


def cmd_mcp(args: argparse.Namespace) -> int:
    """Serve the book over MCP (stdio), or with --check / --print-config, test the setup and stop."""
    if args.print_config:
        print(json.dumps(mcp_client_config(args), indent=2))
        return 0
    loader = _mcp_loader(args)
    if args.check:
        session = loader()
        info = session.describe()
        print(f"Book: {info['source']} ({info['accounts']} accounts, {info['profile_label']}, as of {info['as_of']})")
        print(f"Risk source: {info['risk_source']}")
        for line in session.overview()["this_week"]:
            print(f"  {line}")
        ready = [k for k, v in info["can_answer"].items() if v]
        missing = [k for k, v in info["can_answer"].items() if not v]
        print("Can answer: " + ", ".join(ready))
        if missing:
            print("Needs more files for: " + ", ".join(missing))
        for note in info["notes"]:
            print(f"Note: {note}")
        try:
            import mcp  # noqa: F401
        except ImportError:
            print('The MCP package is missing: pip install -e ".[mcp]"', file=sys.stderr)
            return 2
        print("Ready. `renewal-risk mcp --print-config` prints the entry for Claude Desktop.")
        return 0
    try:
        from .mcp_server import run
    except ImportError as exc:
        raise ValueError(f'The MCP server needs the mcp package: pip install -e ".[mcp]" ({exc})') from exc
    run(loader)
    return 0


def build_parser() -> argparse.ArgumentParser:
    profiles = list(list_profiles())  # read once: every subcommand offers the same choices
    p = argparse.ArgumentParser(
        prog="renewal-risk", description="Explainable renewal risk scoring for CS and renewals teams."
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser, profile_default: str | None = "saas") -> None:
        sp.add_argument(
            "--profile",
            default=profile_default,
            choices=profiles,
            help="industry profile (default: %(default)s)",
        )
        sp.add_argument("--config", help="custom scorecard YAML (overrides --profile)")
        sp.add_argument("--mapping", help="YAML file mapping your column names to canonical fields")
        sp.add_argument("--as-of", help="score as of this date (YYYY-MM-DD); default today")
        sp.add_argument("--sources", help="YAML file of data add-ons to pull in (see examples/sources.yaml)")

    def event_args(sp: argparse.ArgumentParser, kinds: tuple[str, ...]) -> None:
        g = sp.add_argument_group("events for Zapier and other webhook tools (see docs/zapier.md)")
        g.add_argument("--events", action="store_true", help="write events.jsonl to --out (nothing is sent)")
        g.add_argument(
            "--notify",
            action="store_true",
            help=f"also POST the events to a webhook: --webhook-url, or the {webhooks.URL_ENV} environment variable",
        )
        g.add_argument(
            "--webhook-url",
            metavar="URL",
            help=f"Zapier Catch Hook URL (a secret: prefer {webhooks.URL_ENV} so it stays out of shell history)",
        )
        g.add_argument(
            "--event-types",
            metavar="LIST",
            help=f"comma-separated subset of: {', '.join(kinds)} (default: all"
            + (
                f" but {', '.join(k for k in kinds if k in webhooks.DEFAULT_OFF)}, which is sent only when named)"
                if any(k in webhooks.DEFAULT_OFF for k in kinds)
                else " of them)"
            ),
        )
        g.add_argument(
            "--max-events",
            type=int,
            default=webhooks.DEFAULT_MAX_EVENTS,
            metavar="N",
            help="send at most N events per run, summaries first, then the largest losses (default %(default)s)",
        )
        g.add_argument("--event-fields", metavar="COLUMNS", help="extra book columns to copy onto account events")
        g.add_argument(
            "--escalate-tiers",
            default="critical,high",
            metavar="TIERS",
            help="tiers that count as escalated for risk.escalated (default %(default)s)",
        )

    sp = sub.add_parser("profiles", help="list industry profiles")
    sp.set_defaults(func=cmd_profiles)

    sp = sub.add_parser("inspect", help="show column mapping and data coverage for a CSV")
    sp.add_argument("file")
    common(sp)
    sp.set_defaults(func=cmd_inspect)

    sp = sub.add_parser("generate", help="write synthetic history and book CSVs")
    sp.add_argument("--profile", default="saas", choices=profiles)
    sp.add_argument("--out", default="data")
    sp.add_argument("--history", type=int, default=4000, help="past renewals to generate")
    sp.add_argument("--book", type=int, default=600, help="open renewals to generate")
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--as-of")
    sp.set_defaults(func=cmd_generate)

    sp = sub.add_parser("train", help="train and evaluate on renewal history")
    sp.add_argument("history")
    common(sp)
    sp.add_argument("--out", default="model.json")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--no-stack", action="store_true", help="use the model alone, without the scorecard stack")
    sp.set_defaults(func=cmd_train)

    def outputs(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--out", default="out", help="output directory")
        sp.add_argument("--top", type=int, default=15, help="accounts to show")
        sp.add_argument("--horizon-days", type=int, default=180, help="GRR forecast window (default 180)")
        sp.add_argument(
            "--narrate",
            type=int,
            default=0,
            metavar="N",
            help="write briefs for the top N accounts (uses Claude if ANTHROPIC_API_KEY is set)",
        )
        sp.add_argument(
            "--claude-model",
            metavar="ID",
            help=f"Claude model for --narrate briefs (default {DEFAULT_CLAUDE_MODEL}, or RENEWAL_RISK_CLAUDE_MODEL)",
        )
        sp.add_argument("--playbook", help="your playbook YAML, layered on the built-in plays (see docs/playbooks.md)")
        sp.add_argument(
            "--previous",
            metavar="SCORED_CSV",
            help="an earlier run's scored_accounts.csv: the report then says what changed since that run",
        )

    sp = sub.add_parser("score", help="score a book of open renewals")
    sp.add_argument("book")
    common(sp, profile_default=None)
    sp.add_argument("--model", help="model.json from `train`; without it the scorecard prior is used")
    outputs(sp)
    event_args(sp, webhooks.SCORE_EVENTS)
    sp.set_defaults(func=cmd_score)

    sp = sub.add_parser("demo", help="generate, train and score synthetic data end to end")
    sp.add_argument("--profile", default="ai_usage", choices=profiles)
    sp.add_argument("--history", type=int, default=4000)
    sp.add_argument("--book", type=int, default=600)
    sp.add_argument("--as-of")
    sp.add_argument("--sources", help="YAML file of data add-ons (default: every add-on simulated, as in the app)")
    sp.add_argument("--no-add-ons", action="store_true", help="score the synthetic book without any data add-ons")
    outputs(sp)
    event_args(sp, webhooks.SCORE_EVENTS)
    sp.set_defaults(func=cmd_demo, out="demo_out")

    sp = sub.add_parser("evaluate", help="backtest: train on earlier renewals, test on later ones")
    sp.add_argument("history_file", nargs="?", help="renewal history CSV with outcomes")
    common(sp)
    sp.add_argument("--demo", action="store_true", help="backtest every profile on synthetic history")
    sp.add_argument("--history", type=int, default=4000, help="synthetic renewals per profile (with --demo)")
    sp.add_argument("--test-share", type=float, default=0.25, help="latest share of renewals held out (0.25)")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--out", default="evaluation.md")
    sp.set_defaults(func=cmd_evaluate)

    sp = sub.add_parser("qbr", help="build a QBR deck and an internal prep sheet for accounts")
    sp.add_argument("book", nargs="?", help="book of open renewals to score (omit with --demo)")
    common(sp, profile_default=None)
    sp.add_argument("--model", help="model.json from `train`; without it the scorecard prior is used")
    sp.add_argument("--account", action="append", help="account ID or exact name; repeat for more accounts")
    sp.add_argument("--top", type=int, default=0, metavar="N", help="also build for the top N accounts by priority")
    sp.add_argument("--history", help="quarterly history CSV: account_id, quarter (2026-Q3), metric, value")
    sp.add_argument("--qbr-config", help="your QBR wording YAML, layered on the built-in one (see docs/qbr.md)")
    sp.add_argument("--playbook", help="your playbook YAML, layered on the built-in plays")
    sp.add_argument("--horizon-days", type=int, default=180, help=argparse.SUPPRESS)
    sp.add_argument("--out", default="qbr_out", help="output directory (default: %(default)s)")
    sp.add_argument("--demo", action="store_true", help="build sample QBRs on synthetic data")
    sp.add_argument("--no-add-ons", action="store_true", help="with --demo: leave the simulated add-ons off")
    sp.set_defaults(func=cmd_qbr)

    sp = sub.add_parser("outreach", help="draft the customer email behind each play, with follow-ups; never sends")
    sp.add_argument("book", nargs="?", help="book of open renewals to score (omit with --demo)")
    common(sp, profile_default=None)
    sp.add_argument("--model", help="model.json from `train`; without it the scorecard prior is used")
    sp.add_argument("--account", action="append", help="account ID or exact name; repeat for more accounts")
    sp.add_argument("--top", type=int, default=20, metavar="N", help="top N accounts by priority (default: 20)")
    sp.add_argument(
        "--tiers",
        help=f"comma-separated tiers for --top, from {','.join(OUTREACH_TIERS)} (default: all but low)",
    )
    sp.add_argument(
        "--outreach-config", help="your email wording YAML, layered on the built-in one (see docs/outreach.md)"
    )
    sp.add_argument("--qbr-config", help="your QBR wording YAML; the proof line in each email comes from it")
    sp.add_argument("--playbook", help="your playbook YAML, layered on the built-in plays")
    sp.add_argument(
        "--claude",
        action="store_true",
        help="have Claude rewrite each first email (paid API calls; needs ANTHROPIC_API_KEY). Off by default",
    )
    sp.add_argument("--claude-model", help="Claude model id (default: RENEWAL_RISK_CLAUDE_MODEL or the built-in one)")
    sp.add_argument("--horizon-days", type=int, default=180, help=argparse.SUPPRESS)
    sp.add_argument("--out", default="outreach_out", help="output directory (default: %(default)s)")
    sp.add_argument("--demo", action="store_true", help="draft on synthetic data (ai_usage profile by default)")
    sp.add_argument("--no-add-ons", action="store_true", help="with --demo: leave the simulated add-ons off")
    event_args(sp, webhooks.OUTREACH_EVENTS)
    sp.set_defaults(func=cmd_outreach)

    sp = sub.add_parser("uplift", help="recommend a renewal price increase per account, with the reasoning")
    sp.add_argument("book", nargs="?", help="book of open renewals (omit with --demo)")
    common(sp, profile_default=None)
    sp.add_argument("--model", help="model.json from `train`; turns on the check that an increase still pays")
    sp.add_argument("--uplift-config", help="your uplift rules YAML, layered on the built-in one (see docs/uplift.md)")
    sp.add_argument("--index-pct", type=float, help="inflation index for the base, e.g. 2.9 (default: the rules file)")
    sp.add_argument("--playbook", help="your playbook YAML, layered on the built-in plays")
    sp.add_argument("--top", type=int, default=15, metavar="N", help="accounts listed in uplift_plan.md")
    sp.add_argument("--out", default="uplift_out", help="output directory (default: %(default)s)")
    sp.add_argument("--demo", action="store_true", help="plan uplifts on synthetic data (saas profile by default)")
    sp.add_argument("--no-add-ons", action="store_true", help="with --demo: leave the simulated add-ons off")
    event_args(sp, webhooks.UPLIFT_EVENTS)
    sp.add_argument(
        "--notice-window-days",
        type=int,
        default=30,
        metavar="N",
        help="uplift.ready covers increases whose notice date is within N days of --as-of, either side "
        "(default %(default)s; match it to how often you run)",
    )
    sp.set_defaults(func=cmd_uplift)

    sp = sub.add_parser("expand", help="find accounts ready to expand, sized, weighted and gated by renewal risk")
    sp.add_argument("book", nargs="?", help="book of accounts (omit with --demo)")
    common(sp, profile_default=None)
    sp.add_argument("--model", help="model.json from `train`; without it the scorecard prior sets the risk gate")
    sp.add_argument(
        "--expansion-config", help="your expansion rules YAML, layered on the built-in one (see docs/expansion.md)"
    )
    sp.add_argument("--playbook", help="your playbook YAML, layered on the built-in plays")
    sp.add_argument("--top", type=int, default=15, metavar="N", help="accounts listed in expansion_plan.md")
    sp.add_argument("--out", default="expansion_out", help="output directory (default: %(default)s)")
    sp.add_argument(
        "--demo", action="store_true", help="find expansion on synthetic data (ai_usage profile by default)"
    )
    sp.add_argument("--no-add-ons", action="store_true", help="with --demo: leave the simulated add-ons off")
    event_args(sp, webhooks.EXPAND_EVENTS)
    sp.add_argument(
        "--include-care",
        action="store_true",
        help="send 'expand with care' accounts as expansion.ready too (default: targets only)",
    )
    sp.set_defaults(func=cmd_expand)
    sp = sub.add_parser("forecast", help="quarterly renewal forecast: commit, most likely, best case, GRR and NRR")
    sp.add_argument("book", nargs="?", help="book of open renewals (omit with --demo)")
    common(sp, profile_default=None)
    sp.add_argument("--model", help="model.json from `train`; without it the scorecard prior is used")
    sp.add_argument("--forecast-config", help="your forecast rules YAML, layered on the built-in one (see docs)")
    sp.add_argument(
        "--fiscal-year-start", type=int, choices=range(1, 13), metavar="MONTH", help="first month of the fiscal year"
    )
    sp.add_argument(
        "--expansion",
        help="CSV of expected expansion: the expansion finder's expansion_plan.csv, or account_id, expansion_arr "
        "and an optional probability",
    )
    sp.add_argument(
        "--with-expansion",
        action="store_true",
        help="run the expansion finder on the same book and count its pipeline in most likely, best case and NRR",
    )
    sp.add_argument(
        "--expansion-config", help="your expansion rules YAML, used with --with-expansion (see docs/expansion.md)"
    )
    sp.add_argument("--uplift-config", help="uplift rules YAML for the price increases (see docs/uplift.md)")
    sp.add_argument("--no-uplift", action="store_true", help="leave price increases out of most likely and best case")
    sp.add_argument("--playbook", help="your playbook YAML, layered on the built-in plays")
    sp.add_argument("--out", default="forecast_out", help="output directory (default: %(default)s)")
    sp.add_argument("--demo", action="store_true", help="forecast synthetic data (saas profile by default)")
    sp.add_argument("--no-add-ons", action="store_true", help="with --demo: leave the simulated add-ons off")
    event_args(sp, webhooks.FORECAST_EVENTS)
    sp.set_defaults(func=cmd_forecast)

    sp = sub.add_parser("reasons", help="why customers leave: label notes with root causes, in dollars, with fixes")
    sp.add_argument("book", nargs="?", help="book of open renewals to explain (optional; omit with --demo)")
    common(sp, profile_default=None)
    sp.add_argument("--notes", help="CSV of notes: account_id, date, source (cancellation, call, ticket...), text")
    sp.add_argument("--history", help="past renewals with an outcome column; churned and contracted ones are explained")
    sp.add_argument(
        "--lookback-days", type=int, default=365, metavar="N", help="lost renewals from the last N days (default 365)"
    )
    sp.add_argument("--model", help="model.json from `train`, used to score the open book")
    sp.add_argument(
        "--classifier",
        choices=["rules", "claude"],
        default="rules",
        help="who labels the notes: keyword rules (default, free) or Claude (needs ANTHROPIC_API_KEY; paid)",
    )
    sp.add_argument("--claude-model", help="Claude model id (default: RENEWAL_RISK_CLAUDE_MODEL or the built-in one)")
    sp.add_argument(
        "--reasons-config",
        help="your root-cause taxonomy YAML, layered on the built-in one (see docs/churn-reasons.md)",
    )
    sp.add_argument("--playbook", help="your playbook YAML, layered on the built-in plays")
    sp.add_argument("--top", type=int, default=15, metavar="N", help="accounts listed in churn_reasons.md")
    sp.add_argument("--out", default="reasons_out", help="output directory (default: %(default)s)")
    sp.add_argument("--demo", action="store_true", help="explain synthetic notes (ai_usage profile by default)")
    sp.add_argument("--no-add-ons", action="store_true", help="with --demo: leave the simulated add-ons off")
    event_args(sp, webhooks.REASONS_EVENTS)
    sp.set_defaults(func=cmd_reasons)

    sp = sub.add_parser(
        "claude-eval", help="score the Claude features' output: free replay by default, --live calls Claude (paid)"
    )
    sp.add_argument(
        "--recording", help="a recording from an earlier --live run to score again (default: the bundled fixtures)"
    )
    sp.add_argument("--live", action="store_true", help="call Claude for every case (needs ANTHROPIC_API_KEY; paid)")
    sp.add_argument("--estimate", action="store_true", help="print what one --live run would cost, and stop")
    sp.add_argument("--features", metavar="LIST", help="comma-separated subset of: brief, reasons, outreach")
    sp.add_argument("--claude-model", help="Claude model id (default: RENEWAL_RISK_CLAUDE_MODEL or the built-in one)")
    sp.add_argument(
        "--max-cost",
        type=float,
        default=5.0,
        metavar="USD",
        help="with --live: refuse to start if the run could cost more than this (default %(default)s)",
    )
    sp.add_argument(
        "--price-in", type=float, metavar="USD", help="input price per million tokens, for an unlisted model"
    )
    sp.add_argument("--price-out", type=float, metavar="USD", help="output price per million tokens")
    sp.add_argument("--out", default="claude_eval_out", help="output directory (default: %(default)s)")
    sp.add_argument("--rebuild", metavar="DIR", help=argparse.SUPPRESS)  # developers: regenerate the eval set
    sp.set_defaults(func=cmd_claude_eval)

    sp = sub.add_parser(
        "lapsed", help="return-to-support forecast: lapsed customers likely to come back, the quote, cost of waiting"
    )
    sp.add_argument("accounts", nargs="?", help="CSV of lapsed support customers (omit with --demo)")
    sp.add_argument("--lapsed-config", help="your lapsed rules YAML, layered on the built-in one (see docs/lapsed.md)")
    sp.add_argument("--as-of", help="months lapsed are counted to this date (YYYY-MM-DD); default today")
    sp.add_argument("--top", type=int, default=15, metavar="N", help="accounts detailed in lapsed_plan.md")
    sp.add_argument("--out", default="lapsed_out", help="output directory (default: %(default)s)")
    sp.add_argument("--demo", action="store_true", help="forecast a synthetic book of lapsed customers")
    sp.add_argument(
        "--accounts-n", type=int, default=40, metavar="N", help="with --demo: how many accounts (default %(default)s)"
    )
    event_args(sp, webhooks.LAPSED_EVENTS)
    sp.set_defaults(func=cmd_lapsed)

    sp = sub.add_parser(
        "saves", help="save tracker: which plays were run, what renewed, and how the forecast held up against it"
    )
    sp.add_argument("tracker", nargs="?", help="your tracker CSV; --add starts it if it isn't there (omit with --demo)")
    sp.add_argument(
        "--add",
        metavar="SCORED_CSV",
        help="a run's scored_accounts.csv: tracks renewals not in the tracker yet, and leaves the others alone",
    )
    sp.add_argument(
        "--forecast", metavar="FORECAST_CSV", help="that run's forecast_accounts.csv, to grade the commit call later"
    )
    sp.add_argument(
        "--outcomes", metavar="CLOSED_CSV", help="past renewals with outcomes: fills in the tracker's blank outcomes"
    )
    sp.add_argument("--mapping", help="YAML file mapping the --outcomes columns to canonical fields")
    sp.add_argument("--saves-config", help="your save tracker rules YAML, layered on the built-in one (docs/saves.md)")
    sp.add_argument("--as-of", help="renewals before this date (YYYY-MM-DD) should have an outcome; default today")
    sp.add_argument("--profile", default="ai_usage", choices=profiles, help="with --demo: industry profile")
    sp.add_argument("--out", default="saves_out", help="output directory (default: %(default)s)")
    sp.add_argument("--demo", action="store_true", help="a synthetic year of plays and outcomes")
    sp.set_defaults(func=cmd_saves)

    sp = sub.add_parser("playbook", help="check a playbook covers every alert and group")
    sp.add_argument("--playbook", help="your playbook YAML (default: the built-in one)")
    sp.add_argument("--config", help="check against this custom profile instead of every built-in one")
    sp.add_argument("--profile", default=None, help=argparse.SUPPRESS)
    sp.set_defaults(func=cmd_playbook)

    sp = sub.add_parser("sources", help="list data add-ons or test their settings")
    sp.add_argument("action", choices=["list", "test"])
    sp.add_argument("--sources", help="YAML file of add-on settings (for test)")
    sp.set_defaults(func=cmd_sources)

    sp = sub.add_parser("zapier", help="Zapier kit: flows, event schemas and samples, send a sample to a Catch Hook")
    sp.add_argument(
        "action", choices=["flows", "events", "schema", "sample", "send-sample", "guide", "diagram", "check"]
    )
    sp.add_argument("file", nargs="?", help="with check: an events.jsonl file")
    sp.add_argument("--event", choices=list(webhooks.EVENT_TYPES), help="one event type (default: all)")
    sp.add_argument("--flow", help="with guide or diagram: one flow id (see: renewal-risk zapier flows; default: all)")
    sp.add_argument("--crm", choices=list(webhooks.crm_recipes()), help="with guide: spell out this CRM's steps")
    sp.add_argument("--out", help="with sample or guide: write one file per event type or flow to this folder")
    sp.add_argument(
        "--webhook-url", metavar="URL", help=f"with send-sample: the Catch Hook URL (default: {webhooks.URL_ENV})"
    )
    sp.set_defaults(func=cmd_zapier)

    sp = sub.add_parser("app", help="open the app in your browser; it runs on this computer only")
    sp.add_argument("--port", type=int, default=8501, help="port (default: %(default)s)")
    sp.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    sp.add_argument(
        "--network", action="store_true", help="also accept connections from other machines (off by default)"
    )
    sp.set_defaults(func=cmd_app)

    sp = sub.add_parser("settings", help="the settings the app shows, their defaults and the values in your file")
    sp.add_argument("action", choices=["list", "path", "template"])
    sp.add_argument("--profile", default="saas", choices=profiles, help="profile for risk-tier defaults")
    sp.set_defaults(func=cmd_settings)

    sp = sub.add_parser(
        "mcp",
        help="serve the book to Claude Desktop or another MCP client (read-only; sample data without --book)",
    )
    sp.add_argument("--book", help="CSV of open renewals (default: the synthetic sample book)")
    sp.add_argument("--profile", choices=profiles, help="industry profile (default: ai_usage for the sample, saas)")
    sp.add_argument("--model", help="model.json from `train`")
    sp.add_argument("--history", help="past renewals with outcomes: trains a model at start and feeds churn reasons")
    sp.add_argument("--notes", help="account notes CSV (account_id, date, source, text), for churn reasons")
    sp.add_argument("--quarterly-history", help="quarterly history CSV, for the QBR trend")
    sp.add_argument("--lapsed", help="CSV of customers who left direct support, for return to support")
    sp.add_argument("--saves", help="your save tracker CSV (from `renewal-risk saves`), for save results")
    sp.add_argument("--mapping", help="YAML file mapping your column names to canonical fields")
    sp.add_argument("--sources", help="YAML file of data add-ons to pull in before scoring")
    sp.add_argument("--playbook", help="your playbook YAML")
    sp.add_argument("--as-of", help="score as of this date (YYYY-MM-DD); default today")
    sp.add_argument("--no-add-ons", action="store_true", help="sample book without the simulated data add-ons")
    sp.add_argument("--check", action="store_true", help="load the book, print what it can answer, and stop")
    sp.add_argument(
        "--print-config", action="store_true", help="print the claude_desktop_config.json entry for these options"
    )
    sp.set_defaults(func=cmd_mcp)

    for parser in sub.choices.values():
        parser.add_argument(
            "--settings",
            metavar="FILE",
            help=f"settings file (default: ./{rs.DEFAULT_FILENAME} if present, or ${rs.PATH_ENV})",
        )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if getattr(args, "notify", False):
            webhooks.url_from(args.webhook_url)  # fail before the slow part, not after it
        return int(args.func(args))
    except (IngestError, ConfigError, SourceError, QbrError, LapsedError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
