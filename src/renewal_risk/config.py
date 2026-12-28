"""Typed loading and validation of the scorecard configuration (see config/scorecard.yaml)."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

OPS = {"<", "<=", ">", ">=", "==", "!=", "in"}
SEVERITIES = ("high", "medium", "low")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Measure:
    name: str
    weight: float
    points: tuple[tuple[float, float], ...] = ()
    if_true: float | None = None
    if_false: float | None = None

    @property
    def is_bool(self) -> bool:
        return self.if_true is not None


@dataclass(frozen=True)
class Group:
    name: str
    label: str
    weight: float
    indicator: str
    measures: tuple[Measure, ...]


@dataclass(frozen=True)
class Alert:
    id: str
    severity: str
    message: str
    when: tuple[tuple[str, str, Any], ...]


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    direction: int  # -1: higher value lowers churn risk, 1: raises it, 0: unconstrained
    group: str
    label: str
    unit: str = "number"


# Added to every profile's model: contract size and segment carry risk in every industry.
GENERIC_FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec("log_arr", 0, "commercial", "Contract size", "money"),
    FeatureSpec("segment_code", 0, "commercial", "Segment", "segment"),
)
UNITS = {
    "ratio",
    "trend",
    "pct",
    "pct1",
    "days",
    "bool",
    "count",
    "number",
    "score10",
    "score5",
    "months",
    "years",
    "money",
    "segment",
}


@dataclass(frozen=True)
class Tier:
    name: str
    min_churn_probability: float
    max_days_to_renewal: float | None = None


@dataclass(frozen=True)
class DownsellLift:
    """Raise an account to at least ``tier`` when a downsell is likely or costly, even with low churn odds."""

    tier: str
    min_contraction_probability: float | None = None
    top_share_of_book: float | None = None  # by expected downsell dollars, e.g. 0.10 = the top 10%


@dataclass(frozen=True)
class DollarLift:
    """Raise an account to at least ``tier`` when its expected ARR loss is among the largest in the book.

    Churn odds alone rank a $50k account at 46% above a $1.3M account at 13%, though the second puts four
    times the dollars at risk. This rule makes sure the biggest dollar risks are worked, inside a time window.
    """

    tier: str
    top_share_of_book: float | None = None  # by expected ARR loss, e.g. 0.05 = the top 5%
    min_expected_loss: float | None = None  # dollars
    max_days_to_renewal: float | None = None


@dataclass(frozen=True)
class ScorecardConfig:
    profile: str
    label: str
    description: str
    groups: tuple[Group, ...]
    features: tuple[FeatureSpec, ...]
    green: float
    yellow: float
    confidence_high: float
    confidence_medium: float
    urgency_points: tuple[tuple[float, float], ...]
    tiers: tuple[Tier, ...]
    watermelon_min_churn_probability: float
    watermelon_lift: float = 4.0
    alerts: tuple[Alert, ...] = field(default=())
    downsell_lift: DownsellLift | None = None
    dollar_lift: DollarLift | None = None
    act_by_days: dict[str, int] = field(default_factory=dict)  # tier -> days before renewal to start work

    @property
    def model_features(self) -> tuple[FeatureSpec, ...]:
        return self.features + GENERIC_FEATURES

    @property
    def measure_groups(self) -> dict[str, str]:
        return {m.name: g.name for g in self.groups for m in g.measures}

    @property
    def group_labels(self) -> dict[str, str]:
        return {g.name: g.label for g in self.groups}


def _points(raw: Any, where: str) -> tuple[tuple[float, float], ...]:
    try:
        pts = tuple((float(x), float(y)) for x, y in raw)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where}: points must be a list of [value, score] pairs") from exc
    if len(pts) < 2:
        raise ConfigError(f"{where}: needs at least two breakpoints")
    xs = [p[0] for p in pts]
    if xs != sorted(xs) or len(set(xs)) != len(xs):
        raise ConfigError(f"{where}: breakpoint values must be strictly increasing")
    return pts


def parse_config(data: dict[str, Any]) -> ScorecardConfig:
    groups: list[Group] = []
    for gname, g in (data.get("groups") or {}).items():
        measures: list[Measure] = []
        for mname, m in (g.get("measures") or {}).items():
            where = f"groups.{gname}.measures.{mname}"
            w = float(m.get("weight", 0))
            if w <= 0:
                raise ConfigError(f"{where}: weight must be positive")
            if "points" in m:
                measures.append(Measure(mname, w, points=_points(m["points"], where)))
            elif "if_true" in m and "if_false" in m:
                measures.append(Measure(mname, w, if_true=float(m["if_true"]), if_false=float(m["if_false"])))
            else:
                raise ConfigError(f"{where}: give either points or if_true/if_false")
        if not measures:
            raise ConfigError(f"groups.{gname}: has no measures")
        gw = float(g.get("weight", 0))
        if gw <= 0:
            raise ConfigError(f"groups.{gname}: weight must be positive")
        groups.append(Group(gname, g.get("label", gname), gw, g.get("indicator", "concurrent"), tuple(measures)))
    if not groups:
        raise ConfigError("scorecard has no groups")

    alerts: list[Alert] = []
    for a in data.get("alerts") or []:
        if a.get("severity") not in SEVERITIES:
            raise ConfigError(f"alert {a.get('id')}: severity must be one of {SEVERITIES}")
        conds = []
        for cond in a.get("when") or []:
            if len(cond) != 3 or cond[1] not in OPS:
                raise ConfigError(f"alert {a.get('id')}: each condition is [field, op, value] with op in {OPS}")
            conds.append((str(cond[0]), str(cond[1]), cond[2]))
        alerts.append(Alert(str(a["id"]), a["severity"], str(a.get("message", a["id"])), tuple(conds)))

    features: list[FeatureSpec] = []
    for item in data.get("model_features") or []:
        if len(item) not in (4, 5) or int(item[1]) not in (-1, 0, 1):
            raise ConfigError(f"model_features entry {item}: use [field, direction(-1|0|1), group, label, unit]")
        unit = str(item[4]) if len(item) == 5 else "number"
        if unit not in UNITS:
            raise ConfigError(f"model_features {item[0]}: unknown unit {unit}")
        features.append(FeatureSpec(str(item[0]), int(item[1]), str(item[2]), str(item[3]), unit))
    if not features:
        raise ConfigError("profile defines no model_features")
    names = [f.name for f in features]
    if len(set(names)) != len(names) or set(names) & {g.name for g in GENERIC_FEATURES}:
        raise ConfigError("model_features must be unique and must not repeat log_arr or segment_code")

    tiers_raw = data.get("tiers") or {}
    tiers = tuple(
        Tier(name, float(t["min_churn_probability"]), t.get("max_days_to_renewal")) for name, t in tiers_raw.items()
    )
    downsell = _downsell_lift(data.get("downsell_lift"), [t.name for t in tiers])
    dollars = _dollar_lift(data.get("dollar_lift"), [t.name for t in tiers])
    bands = data.get("bands") or {}
    conf = data.get("confidence") or {}
    return ScorecardConfig(
        profile=str(data.get("profile", "custom")),
        label=str(data.get("label", data.get("profile", "Custom profile"))),
        description=str(data.get("description", "")),
        groups=tuple(groups),
        features=tuple(features),
        green=float(bands.get("green", 75)),
        yellow=float(bands.get("yellow", 50)),
        confidence_high=float(conf.get("high", 0.8)),
        confidence_medium=float(conf.get("medium", 0.55)),
        urgency_points=_points((data.get("urgency") or {}).get("points", [[0, 1], [365, 0.2]]), "urgency"),
        tiers=tiers,
        watermelon_min_churn_probability=float(data.get("watermelon_min_churn_probability", 0.08)),
        watermelon_lift=float(data.get("watermelon_lift", 4.0)),
        alerts=tuple(alerts),
        downsell_lift=downsell,
        dollar_lift=dollars,
        act_by_days=_act_by_days(data.get("act_by_days"), [*(t.name for t in tiers), "low"]),
    )


def _act_by_days(raw: Any, tier_names: list[str]) -> dict[str, int]:
    """Days before the renewal that work should start, per tier. A tier left out uses 120 days."""
    where = "act_by_days"
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: give days per tier, for example {{critical: 180, watch: 120}}")
    unknown = set(map(str, raw)) - set(tier_names)
    if unknown:
        raise ConfigError(f"{where}: unknown tier {', '.join(sorted(unknown))} (tiers: {', '.join(tier_names)})")
    out: dict[str, int] = {}
    for tier, days in raw.items():
        try:
            n = int(days)
        except (TypeError, ValueError):
            raise ConfigError(f"{where}.{tier}: must be a whole number of days") from None
        if not 0 <= n <= 730:
            raise ConfigError(f"{where}.{tier}: must be between 0 and 730 days")
        out[str(tier)] = n
    return out


def _downsell_lift(raw: Any, tier_names: list[str]) -> DownsellLift | None:
    if not raw:
        return None
    where = "downsell_lift"
    if not isinstance(raw, dict) or set(raw) - {"tier", "min_contraction_probability", "top_share_of_book"}:
        raise ConfigError(f"{where}: use tier, min_contraction_probability and top_share_of_book")
    tier = str(raw.get("tier", ""))
    if tier not in tier_names:
        raise ConfigError(f"{where}.tier: must be one of the profile's tiers ({', '.join(tier_names)})")
    prob = raw.get("min_contraction_probability")
    share = raw.get("top_share_of_book")
    if prob is None and share is None:
        raise ConfigError(f"{where}: give min_contraction_probability, top_share_of_book or both")
    if prob is not None and not 0 < float(prob) <= 1:
        raise ConfigError(f"{where}.min_contraction_probability: must be above 0 and at most 1")
    if share is not None and not 0 < float(share) < 1:
        raise ConfigError(f"{where}.top_share_of_book: must be between 0 and 1")
    return DownsellLift(tier, float(prob) if prob is not None else None, float(share) if share is not None else None)


def _dollar_lift(raw: Any, tier_names: list[str]) -> DollarLift | None:
    if not raw:
        return None
    where = "dollar_lift"
    keys = {"tier", "top_share_of_book", "min_expected_loss", "max_days_to_renewal"}
    if not isinstance(raw, dict) or set(raw) - keys:
        raise ConfigError(f"{where}: use tier, top_share_of_book, min_expected_loss and max_days_to_renewal")
    tier = str(raw.get("tier", ""))
    if tier not in tier_names:
        raise ConfigError(f"{where}.tier: must be one of the profile's tiers ({', '.join(tier_names)})")
    share = raw.get("top_share_of_book")
    floor = raw.get("min_expected_loss")
    days = raw.get("max_days_to_renewal")
    if share is None and floor is None:
        raise ConfigError(f"{where}: give top_share_of_book, min_expected_loss or both")
    if share is not None and not 0 < float(share) < 1:
        raise ConfigError(f"{where}.top_share_of_book: must be between 0 and 1")
    if floor is not None and float(floor) <= 0:
        raise ConfigError(f"{where}.min_expected_loss: must be above 0")
    if days is not None and not 0 < float(days) <= 730:
        raise ConfigError(f"{where}.max_days_to_renewal: must be between 0 and 730 days")
    return DollarLift(
        tier,
        float(share) if share is not None else None,
        float(floor) if floor is not None else None,
        float(days) if days is not None else None,
    )


PROFILE_DIR = "profiles"


def builtin_yaml(text: str) -> Any:
    """Parse a YAML file shipped with the package, with the faster C parser where PyYAML has it.

    Only for our own files: the Python parser words its errors differently, and people see those for theirs.
    """
    return yaml.load(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def list_profiles() -> dict[str, str]:
    """Built-in industry profiles: {name: label}."""
    out: dict[str, str] = {}
    for entry in sorted(resources.files("renewal_risk").joinpath(PROFILE_DIR).iterdir(), key=lambda e: e.name):
        if entry.name.endswith(".yaml") and not entry.name.startswith("_"):
            data = builtin_yaml(entry.read_text()) or {}
            out[entry.name[:-5]] = str(data.get("label", entry.name[:-5]))
    return out


def _read_builtin(name: str) -> dict[str, Any]:
    entry = resources.files("renewal_risk").joinpath(PROFILE_DIR).joinpath(name)
    if not entry.is_file():
        raise ConfigError(f"Unknown profile file {name}. Built-in profiles: {', '.join(list_profiles())}")
    return builtin_yaml(entry.read_text()) or {}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = {**base, **{k: v for k, v in override.items() if k not in {"alerts", "base"}}}
    merged["alerts"] = list(base.get("alerts") or []) + list(override.get("alerts") or [])
    return merged


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """Mappings merge key by key; anything else (numbers, lists) replaces the value underneath."""
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def profile_data(profile: str | None = None, path: str | Path | None = None) -> dict[str, Any]:
    """A profile's raw settings with its ``base`` file folded in, before validation."""
    if path is not None:
        p = Path(path)
        data = yaml.safe_load(p.read_text()) or {}
        base_name = data.get("base")
        if base_name:
            local = p.parent / str(base_name)
            base = yaml.safe_load(local.read_text()) if local.is_file() else _read_builtin(str(base_name))
            data = _merge(base or {}, data)
        return data
    data = _read_builtin(f"{profile or 'saas'}.yaml")
    if data.get("base"):
        data = _merge(_read_builtin(str(data["base"])), data)
    return data


def load_config(
    profile: str | None = None, path: str | Path | None = None, *, settings: dict[str, Any] | None = None
) -> ScorecardConfig:
    """Load a built-in industry profile by name (default: saas), or a custom profile YAML by path.

    A profile may name a ``base`` file (built-in name such as ``_common.yaml``, or a path relative to the
    profile) whose settings it inherits; alerts from the base and the profile are combined. ``settings`` is
    the ``scoring`` section of a settings file (see settings.py), layered on top key by key.
    """
    data = profile_data(profile, path)
    if settings:
        data = deep_merge(data, settings)
    return parse_config(data)
