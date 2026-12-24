"""One settings file for the numbers people most often want to change.

Every tool in the kit reads its rules from a built-in YAML file, and each tool already takes a
``--X-config`` file to override any rule. This module adds one more layer that sits under those files:
``renewal-risk.settings.yaml``, with one section per tool. The app's Settings tab writes it, and the CLI
reads it with ``--settings`` (or from the current folder, or from ``$RENEWAL_RISK_SETTINGS``).

Order, lowest to highest: built-in rules, then the settings file, then any ``--X-config`` file, then
explicit flags such as ``--index-pct``. With no settings file every number is the built-in default, so
the demo output does not change.

A section holds the same keys as that tool's rule file and is merged the same way: mappings key by key,
lists replace the built-in list. ``FIELDS`` lists the settings the app shows as form controls; any other
key in a section still works, it just has no control in the app.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from .config import deep_merge, profile_data

PATH_ENV = "RENEWAL_RISK_SETTINGS"
DEFAULT_FILENAME = "renewal-risk.settings.yaml"

SECTIONS = ("scoring", "uplift", "expansion", "forecast", "outreach", "reasons", "lapsed", "saves")

RULES_FILES = {
    "uplift": "uplift_rules/default.yaml",
    "expansion": "expansion_rules/default.yaml",
    "forecast": "forecast_rules/default.yaml",
    "outreach": "outreach_templates/default.yaml",
    "reasons": "reasons_rules/default.yaml",
    "lapsed": "lapsed_rules/default.yaml",
    "saves": "saves_rules/default.yaml",
}

MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)


class SettingsError(ValueError):
    """The settings file could not be read or holds something the kit does not understand."""


@dataclass(frozen=True)
class Settings:
    """What a settings file holds, by section, and where it came from (None when there is no file)."""

    data: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None

    def section(self, name: str) -> dict[str, Any]:
        if name not in SECTIONS:
            raise SettingsError(f"Unknown settings section {name!r}. Sections: {', '.join(SECTIONS)}")
        value = self.data.get(name) or {}
        return dict(value)

    @property
    def empty(self) -> bool:
        return not any(self.data.get(name) for name in SECTIONS)

    def changed(self) -> list[str]:
        """Dotted keys this file sets, in section order, for a one-line summary."""
        keys: list[str] = []
        for name in SECTIONS:
            keys.extend(f"{name}.{k}" for k in flatten(self.data.get(name) or {}))
        return keys


def settings_path(path: str | Path | None = None) -> Path:
    """Where to look: an explicit path, else $RENEWAL_RISK_SETTINGS, else the current folder."""
    if path:
        return Path(path).expanduser()
    env = os.environ.get(PATH_ENV)
    if env:
        return Path(env).expanduser()
    return Path.cwd() / DEFAULT_FILENAME


def _check(data: Any, where: str) -> dict[str, Any]:
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise SettingsError(f"{where} should be a mapping of sections, found {type(data).__name__}")
    unknown = [k for k in data if k not in SECTIONS]
    if unknown:
        raise SettingsError(
            f"{where} has unknown section(s) {', '.join(map(str, unknown))}. Sections: {', '.join(SECTIONS)}"
        )
    for name, value in data.items():
        if value is not None and not isinstance(value, dict):
            raise SettingsError(f"{where}: section {name!r} should be a mapping, found {type(value).__name__}")
    return {k: v for k, v in data.items() if v}


def parse_settings(text: str, where: str = "settings") -> dict[str, Any]:
    """Read settings from YAML text (for an uploaded file)."""
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SettingsError(f"{where} is not valid YAML: {exc}") from exc
    return _check(data, where)


def load_settings(path: str | Path | None = None, *, required: bool = False) -> Settings:
    """Load the settings file. A missing default file is fine (empty settings); a missing named file is not."""
    p = settings_path(path)
    if not p.exists():
        if required or path:
            raise SettingsError(f"Settings file not found: {p}")
        return Settings()
    return Settings(parse_settings(p.read_text(encoding="utf-8"), str(p)), p)


HEADER = """\
# Renewal risk toolkit settings. Written by the app's Settings tab; safe to edit by hand.
# Each section holds the same keys as that tool's built-in rule file and is merged key by key, so only
# the numbers you changed need to be here. Delete a line to go back to the built-in default.
# The CLI reads this file from the current folder, from $RENEWAL_RISK_SETTINGS, or from --settings.
"""


def dump_settings(data: dict[str, Any]) -> str:
    kept = {name: data[name] for name in SECTIONS if data.get(name)}
    body = yaml.safe_dump(kept, sort_keys=True, allow_unicode=True) if kept else "{}\n"
    return HEADER + body


def save_settings(data: dict[str, Any], path: str | Path | None = None) -> Path:
    p = settings_path(path)
    _check(data, "settings")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(dump_settings(data), encoding="utf-8")
    return p


def read_path(data: dict[str, Any], dotted: str) -> Any:
    node: Any = data
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            raise KeyError(dotted)
        node = node[key]
    return node


def write_path(data: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = data
    for key in keys[:-1]:
        nxt = node.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            node[key] = nxt
        node = nxt
    node[keys[-1]] = value


def drop_path(data: dict[str, Any], dotted: str) -> None:
    """Remove a dotted key, and any mapping it leaves empty."""
    keys = dotted.split(".")
    trail: list[tuple[dict[str, Any], str]] = []
    node: Any = data
    for key in keys[:-1]:
        if not isinstance(node, dict) or not isinstance(node.get(key), dict):
            return
        trail.append((node, key))
        node = node[key]
    if isinstance(node, dict):
        node.pop(keys[-1], None)
    for parent, key in reversed(trail):
        if parent[key]:
            break
        del parent[key]


def flatten(data: dict[str, Any], prefix: str = "") -> list[str]:
    keys: list[str] = []
    for key, value in data.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            keys.extend(flatten(value, dotted + "."))
        else:
            keys.append(dotted)
    return keys


@dataclass(frozen=True)
class SettingField:
    """One setting the app shows as a form control."""

    section: str
    path: str
    label: str
    help: str
    kind: str = "number"  # number, int, share, bool, choice, month
    low: float | None = None
    high: float | None = None
    step: float | None = None
    choices: tuple[str, ...] = ()
    unit: str = ""

    @property
    def key(self) -> str:
        return f"{self.section}.{self.path}"


FIELDS: tuple[SettingField, ...] = (
    # Risk tiers (scorecard profile)
    SettingField(
        "scoring",
        "dollar_lift.top_share_of_book",
        "Dollar floor: share of the book raised to high",
        "Accounts in this top share by expected dollar loss, renewing soon, are raised to at least high.",
        "share",
        0.01,
        0.5,
        0.01,
    ),
    SettingField(
        "scoring",
        "dollar_lift.max_days_to_renewal",
        "Dollar floor: renewing within",
        "The dollar floor only applies to accounts renewing within this many days.",
        "int",
        30,
        730,
        30,
        unit="days",
    ),
    SettingField(
        "scoring",
        "downsell_lift.min_contraction_probability",
        "Downsell rule: contraction odds that raise the tier",
        "An account this likely to shrink at renewal is raised one tier even if churn odds are low.",
        "share",
        0.05,
        0.95,
        0.05,
    ),
    SettingField(
        "scoring",
        "act_by_days.critical",
        "Act-by lead for critical accounts",
        "How far ahead of the renewal date a critical account's plan should start.",
        "int",
        30,
        365,
        15,
        unit="days ahead",
    ),
    # Price uplift
    SettingField(
        "uplift",
        "index.pct",
        "Inflation index (CPI)",
        "The 12-month index change every raise starts from. Update it after each CPI release.",
        "number",
        0.0,
        15.0,
        0.1,
        unit="%",
    ),
    SettingField(
        "uplift",
        "limits.max_total_pct",
        "Ceiling on any one increase",
        "No recommendation goes above this, whatever the value premium or catch-up adds.",
        "number",
        1.0,
        25.0,
        0.5,
        unit="%",
    ),
    SettingField(
        "uplift",
        "limits.min_raise_pct",
        "Smallest raise worth asking for",
        "Below this the plan holds the price flat rather than ask for a token increase.",
        "number",
        0.0,
        5.0,
        0.25,
        unit="%",
    ),
    SettingField(
        "uplift",
        "discount.target_pct",
        "Discount the step-down works toward",
        "Discounts at or below this are left alone; deeper ones are stepped down a little each renewal.",
        "number",
        0.0,
        80.0,
        1.0,
        unit="% off list",
    ),
    SettingField(
        "uplift",
        "size_lift",
        "Accounts raised to high only for their size",
        "Accounts the dollar floor lifted to high for their size alone. index_only: the index, no premiums. "
        "hold: flat, like other high accounts. full: the full build-up, capped at what the low tier gets.",
        "choice",
        choices=("full", "index_only", "hold"),
    ),
    SettingField(
        "uplift",
        "notice.days",
        "Notice before renewal",
        "How far ahead the price notice should go out.",
        "int",
        0,
        365,
        15,
        unit="days",
    ),
    # Expansion
    SettingField(
        "expansion",
        "motions.upgrade.size_share_of_arr",
        "Upgrade size as a share of ARR",
        "An edition upgrade or add-on, sized as a share of current ARR. Set it to your edition step.",
        "share",
        0.05,
        1.0,
        0.05,
    ),
    SettingField(
        "expansion",
        "motions.seats.target_utilization",
        "Seat true-up target use",
        "Seat motions add enough seats that this share is in use once current growth continues.",
        "share",
        0.5,
        1.0,
        0.05,
    ),
    SettingField(
        "expansion",
        "motions.commit_expansion.recommit_share",
        "Commit expansion: share of run rate re-committed",
        "The new commit as a share of the projected annual run rate.",
        "share",
        0.5,
        1.0,
        0.05,
    ),
    SettingField(
        "expansion",
        "motions.coverage_attach.capture_share",
        "Coverage attach: share captured",
        "Share of the uncovered installed units a coverage push realistically adds.",
        "share",
        0.1,
        1.0,
        0.05,
    ),
    SettingField(
        "expansion",
        "fix_first.min_churn_probability",
        "Fix first above this churn risk",
        "Accounts at or above this churn risk are held back as fix first, even when not tiered critical or high.",
        "share",
        0.05,
        0.95,
        0.05,
    ),
    # Forecast
    SettingField(
        "forecast",
        "fiscal_year_start_month",
        "Fiscal year starts in",
        "Quarters in the forecast follow this fiscal year.",
        "month",
    ),
    SettingField(
        "forecast",
        "categories.commit.max_churn_probability",
        "Commit: churn odds at most",
        "Accounts above this churn risk cannot be in commit.",
        "share",
        0.01,
        0.5,
        0.01,
    ),
    SettingField(
        "forecast",
        "categories.at_risk.min_churn_probability",
        "At risk: churn odds at least",
        "Accounts at or above this churn risk are counted as at risk.",
        "share",
        0.05,
        0.95,
        0.05,
    ),
    SettingField(
        "forecast",
        "amounts.commit_net_of_downsell",
        "Commit is net of expected downsell",
        "On: commit counts each account at its value after expected contraction.",
        "bool",
    ),
    SettingField(
        "forecast",
        "amounts.commit_includes_uplift",
        "Commit includes the price uplift",
        "On: commit counts the recommended price increase. Off keeps commit conservative.",
        "bool",
    ),
    # Outreach
    SettingField(
        "outreach",
        "settings.minutes",
        "Meeting length to ask for",
        "The length of the meeting each outreach email asks for.",
        "int",
        10,
        120,
        5,
        unit="minutes",
    ),
    # Churn reasons
    SettingField(
        "reasons",
        "recency_half_life_days",
        "Note recency half-life",
        "A note this old counts half as much as one written today.",
        "int",
        7,
        730,
        1,
        unit="days",
    ),
    SettingField(
        "reasons",
        "source_weights.cancellation",
        "Weight of a cancellation note",
        "How much a cancellation note counts relative to a support ticket (1.0).",
        "number",
        0.5,
        10.0,
        0.5,
        unit="x",
    ),
    # Return to support
    SettingField(
        "lapsed",
        "quote.back_share",
        "Share of the lapsed months charged as back support",
        "100% charges every month the customer was off support; 50% charges half of them.",
        "share",
        0.0,
        1.0,
        0.05,
    ),
    SettingField(
        "lapsed",
        "quote.cap_months",
        "Cap on back support",
        "The most back support charged, in months of fees. 0 means no cap.",
        "int",
        0,
        60,
        1,
        unit="months of fees",
    ),
    SettingField(
        "lapsed",
        "quote.upcharge_pct",
        "Upcharge on back support",
        "A penalty on top of the back support, as a share of it. 50% makes back support cost 150%.",
        "number",
        0.0,
        200.0,
        5.0,
        unit="%",
    ),
    SettingField(
        "lapsed",
        "quote.flat_fee_pct",
        "Flat reinstatement fee",
        "A one-time fee as a share of the last annual support fee, charged on any return.",
        "number",
        0.0,
        100.0,
        5.0,
        unit="%",
    ),
    SettingField(
        "lapsed",
        "quote.forward_uplift_pct",
        "Increase on the year going forward",
        "The forward year is quoted at the last annual fee plus this increase.",
        "number",
        0.0,
        25.0,
        0.5,
        unit="%",
    ),
    SettingField(
        "lapsed",
        "plays.work_now",
        "Return odds that make an account work now",
        "Accounts at or above these odds get a reinstatement quote now. The odds come from unvalidated weights.",
        "share",
        0.3,
        0.95,
        0.05,
    ),
    # Save tracker
    SettingField(
        "saves",
        "min_to_judge",
        "Closed renewals needed before a group is judged",
        "Groups smaller than this still show their counts, marked too few to judge.",
        "int",
        5,
        200,
        5,
        unit="renewals",
    ),
    SettingField(
        "saves",
        "match_days",
        "How far apart an outcome and a renewal date can be",
        "A closed renewal this many days or less from a tracked renewal date counts as the same renewal.",
        "int",
        0,
        180,
        10,
        unit="days",
    ),
)

FIELDS_BY_SECTION: dict[str, tuple[SettingField, ...]] = {
    name: tuple(f for f in FIELDS if f.section == name) for name in SECTIONS
}

SECTION_LABELS = {
    "scoring": "Risk tiers",
    "uplift": "Price uplift",
    "expansion": "Expansion",
    "forecast": "Renewal forecast",
    "outreach": "Outreach",
    "reasons": "Churn reasons",
    "lapsed": "Return to support",
    "saves": "Save tracker",
}

SECTION_DOCS = {
    "scoring": "docs/methodology.md",
    "uplift": "docs/uplift.md",
    "expansion": "docs/expansion.md",
    "forecast": "docs/forecast.md",
    "outreach": "docs/outreach.md",
    "reasons": "docs/churn-reasons.md",
    "lapsed": "docs/lapsed.md",
    "saves": "docs/saves.md",
}


def builtin(section: str, profile: str | None = None) -> dict[str, Any]:
    """The built-in rules for a section, before any settings file."""
    if section == "scoring":
        return profile_data(profile)
    if section not in RULES_FILES:
        raise SettingsError(f"Unknown settings section {section!r}")
    text = resources.files("renewal_risk").joinpath(RULES_FILES[section]).read_text()
    return yaml.safe_load(text) or {}


def default_value(f: SettingField, profile: str | None = None) -> Any:
    return read_path(builtin(f.section, profile), f.path)


def effective(section: str, settings: Settings | dict[str, Any] | None, profile: str | None = None) -> dict[str, Any]:
    """Built-in rules with the settings section merged in."""
    data = settings.section(section) if isinstance(settings, Settings) else dict((settings or {}).get(section) or {})
    return deep_merge(builtin(section, profile), data)


def describe(f: SettingField, value: Any) -> str:
    """A setting's value the way a person reads it."""
    if f.kind == "share":
        return f"{float(value) * 100:g}%"
    if f.kind == "bool":
        return "on" if value else "off"
    if f.kind == "month":
        return MONTHS[int(value) - 1]
    if f.unit == "%":
        return f"{float(value):g}%"
    if f.unit:
        number = f"{value:g}" if isinstance(value, (int, float)) else str(value)
        gap = "" if f.unit[0] in "%x" else " "
        return f"{number}{gap}{f.unit}"
    return str(value)
