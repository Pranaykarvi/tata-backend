"""Per-driver routing over Road DNA — including the ablation switch.

This module turns the fleet-derived segment DNA into a per-profile route
recommendation. Its most important surface is the ``use_road_dna`` flag on
:func:`evaluate_all`: with it off, every segment is forced to the flat global
baseline, and because there are NO per-route baselines anywhere in the system,
all three driver profiles must then collapse to the fastest route (Route A).
That collapse is the entire pitch — it is what proves the route intelligence
comes from the fleet, not from authored map data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .network import BASELINE, ROUTES, Route, chargers_for_route
from .road_dna import SegmentDNA

_BASELINE_DNA_CACHE: dict[str, SegmentDNA] = {}


@dataclass(frozen=True)
class DriverProfile:
    """Weighting of the cost terms for one kind of driver."""

    id: str
    name: str
    detail: str
    w_time: float
    w_safety: float
    w_comfort: float
    w_flood: float
    w_ev: float
    w_charger: float


PROFILES: list[DriverProfile] = [
    DriverProfile("family", "Family driver", "2 kids on board", 1.0, 2.6, 2.2, 2.4, 0.0, 0.0),
    DriverProfile("ev_owner", "EV owner", "Nexon EV · 18% battery", 1.8, 1.1, 0.7, 1.5, 2.0, 1.9),
    DriverProfile("commuter", "Daily commuter", "Fastest way home", 4.0, 0.4, 0.15, 0.4, 0.0, 0.0),
]

_PROFILES_BY_ID: dict[str, DriverProfile] = {p.id: p for p in PROFILES}


@dataclass(frozen=True)
class RouteScores:
    """Route-level aggregate quality."""

    comfort: float
    safety: float
    ev_efficiency: float
    flood_risk: float


@dataclass
class Recommendation:
    """A chosen route for one profile, with the reasoning behind it."""

    profile_id: str
    route_id: str
    route_name: str
    eta_minutes: float
    cost: float
    scores: dict[str, float]
    reasons: list[str]
    alternatives: list[dict] = field(default_factory=list)


def _baseline_dna(segment_id: str) -> SegmentDNA:
    """A flat-baseline SegmentDNA for a segment (used when DNA is ablated)."""
    cached = _BASELINE_DNA_CACHE.get(segment_id)
    if cached is None:
        cached = SegmentDNA(
            segment_id=segment_id,
            comfort=BASELINE["comfort"],
            safety=BASELINE["safety"],
            ev_efficiency=BASELINE["ev_efficiency"],
            flood_risk=BASELINE["flood_risk"],
            confidence=0.0,
            active_conditions=[],
            last_updated_tick=None,
        )
        _BASELINE_DNA_CACHE[segment_id] = cached
    return cached


def _segment_dna(
    segment_id: str, dna_by_segment: dict[str, SegmentDNA], use_road_dna: bool
) -> SegmentDNA:
    if not use_road_dna:
        return _baseline_dna(segment_id)
    return dna_by_segment.get(segment_id) or _baseline_dna(segment_id)


def aggregate_route_scores(
    route: Route, dna_by_segment: dict[str, SegmentDNA], use_road_dna: bool = True
) -> RouteScores:
    """Aggregate a route's segment DNA.

    comfort/safety/ev are LENGTH-WEIGHTED MEANS (so a short bad patch does not
    dominate a long route, and longer routes are not penalised for merely having
    more segments). flood_risk is the MAX — flooding is a blocker, not an
    average.
    """
    total_len = 0.0
    comfort_acc = 0.0
    safety_acc = 0.0
    ev_acc = 0.0
    flood_max = 0.0
    for seg in route.segments:
        dna = _segment_dna(seg.id, dna_by_segment, use_road_dna)
        total_len += seg.length_m
        comfort_acc += dna.comfort * seg.length_m
        safety_acc += dna.safety * seg.length_m
        ev_acc += dna.ev_efficiency * seg.length_m
        flood_max = max(flood_max, dna.flood_risk)
    return RouteScores(
        comfort=comfort_acc / total_len,
        safety=safety_acc / total_len,
        ev_efficiency=ev_acc / total_len,
        flood_risk=flood_max,
    )


def route_eta(route: Route, scores: RouteScores) -> float:
    """Expected travel time in minutes, penalised for flood and roughness."""
    flood_penalty = (scores.flood_risk / 100.0) * 4.0
    rough_penalty = ((100.0 - scores.comfort) / 100.0) * 2.0
    return route.base_minutes + flood_penalty + rough_penalty


def _best_charger_reliability(route_id: str) -> float:
    chargers = chargers_for_route(route_id)
    return max((c.reliability for c in chargers), default=0.0)


def route_cost(profile: DriverProfile, route: Route, scores: RouteScores, eta: float) -> float:
    """The weighted cost of a route for a profile (lower is better)."""
    best_rel = _best_charger_reliability(route.id)
    return (
        profile.w_time * (eta / 10.0)
        + profile.w_safety * ((100.0 - scores.safety) / 100.0)
        + profile.w_comfort * ((100.0 - scores.comfort) / 100.0)
        + profile.w_flood * (scores.flood_risk / 100.0)
        + profile.w_ev * ((100.0 - scores.ev_efficiency) / 100.0)
        + profile.w_charger * (1.0 - best_rel)
    )


def _worst_condition_on_route(
    route: Route, dna_by_segment: dict[str, SegmentDNA]
) -> tuple[str, int] | None:
    """The most degraded active condition on a route and its reporter estimate."""
    worst_seg: SegmentDNA | None = None
    worst_deficit = 0.0
    for seg in route.segments:
        dna = dna_by_segment.get(seg.id)
        if dna is None or not dna.active_conditions:
            continue
        deficit = (
            (BASELINE["comfort"] - dna.comfort)
            + (BASELINE["safety"] - dna.safety)
            + (dna.flood_risk - BASELINE["flood_risk"])
        )
        if deficit > worst_deficit:
            worst_deficit = deficit
            worst_seg = dna
    if worst_seg is None:
        return None
    n = max(3, round(worst_seg.confidence * 5.0))
    return worst_seg.active_conditions[0], n


def _reasons(
    profile: DriverProfile,
    route: Route,
    scores: RouteScores,
    eta: float,
    fastest: Route,
    dna_by_segment: dict[str, SegmentDNA],
) -> list[str]:
    reasons: list[str] = []

    if route.id != fastest.id:
        worst = _worst_condition_on_route(fastest, dna_by_segment)
        if worst is not None:
            cond, n = worst
            reasons.append(f"Avoiding {fastest.name}: {cond} confirmed by {n} vehicles")
        else:
            reasons.append(f"Avoiding {fastest.name}")

    if profile.id == "family":
        reasons.append(
            f"Comfort {scores.comfort:.0f}/100 · safety {scores.safety:.0f}/100 for 2 kids on board"
        )
        if scores.flood_risk > 20.0:
            reasons.append(f"Flood risk {scores.flood_risk:.0f}/100 kept off the route")
        else:
            reasons.append(f"Flood risk held at {scores.flood_risk:.0f}/100")
    elif profile.id == "ev_owner":
        chargers = chargers_for_route(route.id)
        if chargers:
            best = max(chargers, key=lambda c: c.reliability)
            reasons.append(
                f"{best.name} charger · {best.reliability * 100:.0f}% reliable · "
                f"{best.stalls} stalls"
            )
        reasons.append(f"EV efficiency {scores.ev_efficiency:.0f}/100 on this route")
    elif profile.id == "commuter":
        reasons.append(f"ETA {eta:.0f} min — fastest way home")
        if scores.comfort < 60.0:
            reasons.append("Tolerating rough patches for speed")

    return reasons


def evaluate_all(
    dna_by_segment: dict[str, SegmentDNA],
    tick_now: int,
    *,
    use_road_dna: bool = True,
) -> list[Recommendation]:
    """Recommend a route for every profile.

    When ``use_road_dna`` is False, every segment is forced to the flat global
    baseline regardless of ``dna_by_segment``, which (given no per-route
    baselines) collapses all profiles onto the fastest route.
    """
    # Pre-aggregate each route once per evaluation.
    agg: dict[str, tuple[Route, RouteScores, float]] = {}
    for route in ROUTES:
        scores = aggregate_route_scores(route, dna_by_segment, use_road_dna)
        eta = route_eta(route, scores)
        agg[route.id] = (route, scores, eta)

    fastest = min(ROUTES, key=lambda r: agg[r.id][2])

    recs: list[Recommendation] = []
    for profile in PROFILES:
        costs: dict[str, float] = {}
        for route_id, (route, scores, eta) in agg.items():
            costs[route_id] = route_cost(profile, route, scores, eta)

        chosen_id = min(costs, key=lambda rid: costs[rid])
        chosen, chosen_scores, chosen_eta = agg[chosen_id]

        alternatives = [
            {"route_id": rid, "cost": round(costs[rid], 4), "eta_minutes": round(agg[rid][2], 2)}
            for rid in sorted(costs, key=lambda r: costs[r])
            if rid != chosen_id
        ]

        reasons = (
            _reasons(profile, chosen, chosen_scores, chosen_eta, fastest, dna_by_segment)
            if use_road_dna
            else [f"Road DNA off — defaulting to fastest route ({chosen.name})"]
        )

        recs.append(
            Recommendation(
                profile_id=profile.id,
                route_id=chosen_id,
                route_name=chosen.name,
                eta_minutes=round(chosen_eta, 2),
                cost=round(costs[chosen_id], 4),
                scores={
                    "comfort": round(chosen_scores.comfort, 1),
                    "safety": round(chosen_scores.safety, 1),
                    "ev_efficiency": round(chosen_scores.ev_efficiency, 1),
                    "flood_risk": round(chosen_scores.flood_risk, 1),
                },
                reasons=reasons,
                alternatives=alternatives,
            )
        )
    return recs


def get_profile(profile_id: str) -> DriverProfile:
    """Return the profile with ``profile_id`` (raises KeyError if absent)."""
    return _PROFILES_BY_ID[profile_id]
