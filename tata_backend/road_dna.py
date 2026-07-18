"""Road DNA: fleet consensus, time decay, and self-healing.

Edge events are noisy and individually untrustworthy. This layer only lets a
segment's quality change once a *quorum* of distinct vehicles confirm the same
condition across distinct time windows (Sybil resistance), and it lets that
change *decay* back toward baseline over time unless the fleet keeps confirming
it (self-healing). Stored scores are never mutated — the current score is always
computed on read from the confirmed conditions and the current tick.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .events import EdgeEvent, EventType
from .network import BASELINE

CONSENSUS_THRESHOLD: int = 3
WINDOW_TICKS: int = 90
DECAY_HALFLIFE_TICKS: int = 400
DISTINCT_WINDOWS_REQUIRED: int = 2
WINDOW_BUCKET_TICKS: int = 30

_DECAY_DROP_FLOOR: float = 0.05

# Impact on the global baseline, per unit severity, at full (decay=1) strength.
IMPACT: dict[str, dict[str, float]] = {
    "suspension_shock": {"comfort": -55.0, "safety": -20.0, "ev_efficiency": -15.0, "flood_risk": 0.0},
    "hard_braking": {"comfort": -25.0, "safety": -45.0, "ev_efficiency": -10.0, "flood_risk": 0.0},
    "wheel_slip": {"comfort": -20.0, "safety": -40.0, "ev_efficiency": -10.0, "flood_risk": 25.0},
    "sustained_slow": {"comfort": -15.0, "safety": -30.0, "ev_efficiency": -35.0, "flood_risk": 60.0},
}

_CONDITION_LABELS: dict[str, str] = {
    "suspension_shock": "rough surface",
    "hard_braking": "hard braking zone",
    "wheel_slip": "low traction",
    "sustained_slow": "congestion / waterlogging",
}


@dataclass
class SegmentDNA:
    """A read-time snapshot of a segment's current quality."""

    segment_id: str
    comfort: float
    safety: float
    ev_efficiency: float
    flood_risk: float
    confidence: float
    active_conditions: list[str]
    last_updated_tick: int | None


@dataclass(frozen=True)
class Confirmation:
    """A newly reached fleet consensus for (segment, event_type)."""

    segment_id: str
    event_type: EventType
    tick: int
    reporter_count: int
    confidence: float
    label: str


@dataclass
class _Report:
    pseudonym: str
    tick: int
    severity: float


@dataclass
class _Condition:
    """Confirmed, decaying state for one (segment, event_type)."""

    event_type: EventType
    last_confirm_tick: int
    mean_severity: float
    reporter_count: int


@dataclass
class _Tracker:
    """Rolling report window + confirmation state for one (segment, event_type)."""

    reports: list[_Report] = field(default_factory=list)
    fired_for_session: bool = False
    last_confirm_tick: int | None = None
    confirmed_pseudonyms: set[str] = field(default_factory=set)


def _clamp(x: float) -> float:
    return max(0.0, min(100.0, x))


class RoadDNANetwork:
    """Aggregates edge events into decaying, consensus-gated segment DNA."""

    def __init__(self) -> None:
        self._trackers: dict[tuple[str, str], _Tracker] = {}
        self._conditions: dict[str, dict[str, _Condition]] = {}
        self._confirmations: list[Confirmation] = []

    # -- ingestion ---------------------------------------------------------
    def ingest(self, event: EdgeEvent) -> Confirmation | None:
        """Fold an edge event in. Returns a Confirmation only on a NEW consensus."""
        key = (event.segment_id, event.event_type)
        tracker = self._trackers.setdefault(key, _Tracker())

        cutoff = event.tick - WINDOW_TICKS
        # Prune reports that fell out of the sliding window. If the window empties
        # before we add the new report, the previous consensus session has ended
        # and a fresh one may re-confirm.
        pruned = [r for r in tracker.reports if r.tick >= cutoff]
        if not pruned and tracker.reports:
            tracker.fired_for_session = False
        tracker.reports = pruned
        tracker.reports.append(_Report(event.pseudonym, event.tick, event.severity))

        distinct_pseudonyms = {r.pseudonym for r in tracker.reports}
        distinct_buckets = {r.tick // WINDOW_BUCKET_TICKS for r in tracker.reports}

        # A persistent hazard genuinely re-reaches consensus when a FRESH quorum
        # of vehicles — pseudonyms not part of the previous confirmation — passes
        # and re-reports. That is what re-fires a confirmation (and refreshes the
        # decay clock). A one-off noise burst never recurs, so it never re-fires;
        # this is what keeps the false-confirm rate low while a real hazard racks
        # up many confirmations over its lifetime.
        fresh = distinct_pseudonyms - tracker.confirmed_pseudonyms
        if tracker.fired_for_session and len(fresh) >= CONSENSUS_THRESHOLD:
            tracker.fired_for_session = False

        criteria_met = (
            len(distinct_pseudonyms) >= CONSENSUS_THRESHOLD
            and len(distinct_buckets) >= DISTINCT_WINDOWS_REQUIRED
        )
        if not criteria_met:
            return None

        reporter_count = len(distinct_pseudonyms)
        mean_sev = sum(r.severity for r in tracker.reports) / len(tracker.reports)
        confidence = min(1.0, reporter_count / 5.0)
        # Anchor decay at the earliest report of the current window: the condition
        # has been observed since then. A later session (after the window empties)
        # re-anchors, which is what resets the decay clock on a persistent hazard.
        anchor_tick = min(r.tick for r in tracker.reports)

        cond = _Condition(
            event_type=event.event_type,
            last_confirm_tick=anchor_tick,
            mean_severity=mean_sev,
            reporter_count=reporter_count,
        )
        self._conditions.setdefault(event.segment_id, {})[event.event_type] = cond

        if tracker.fired_for_session:
            # Persistently bad road: refresh the decay clock, but not a NEW confirm.
            return None

        tracker.fired_for_session = True
        tracker.last_confirm_tick = event.tick
        tracker.confirmed_pseudonyms = set(distinct_pseudonyms)
        confirmation = Confirmation(
            segment_id=event.segment_id,
            event_type=event.event_type,
            tick=event.tick,
            reporter_count=reporter_count,
            confidence=confidence,
            label=_CONDITION_LABELS[event.event_type],
        )
        self._confirmations.append(confirmation)
        return confirmation

    # -- read model --------------------------------------------------------
    def dna_for(self, segment_id: str, tick_now: int) -> SegmentDNA:
        """Compute the current DNA for a segment at ``tick_now``."""
        comfort = BASELINE["comfort"]
        safety = BASELINE["safety"]
        ev = BASELINE["ev_efficiency"]
        flood = BASELINE["flood_risk"]

        active: list[str] = []
        confidence = 0.0
        last_updated: int | None = None

        for cond in self._conditions.get(segment_id, {}).values():
            age = tick_now - cond.last_confirm_tick
            decay = 0.5 ** (age / DECAY_HALFLIFE_TICKS)
            if decay < _DECAY_DROP_FLOOR:
                continue  # fully healed — no longer an active condition
            impact = IMPACT[cond.event_type]
            weight = cond.mean_severity * decay
            comfort += impact["comfort"] * weight
            safety += impact["safety"] * weight
            ev += impact["ev_efficiency"] * weight
            flood += impact["flood_risk"] * weight
            active.append(_CONDITION_LABELS[cond.event_type])
            confidence = max(confidence, min(1.0, cond.reporter_count / 5.0))
            last_updated = (
                cond.last_confirm_tick
                if last_updated is None
                else max(last_updated, cond.last_confirm_tick)
            )

        return SegmentDNA(
            segment_id=segment_id,
            comfort=_clamp(comfort),
            safety=_clamp(safety),
            ev_efficiency=_clamp(ev),
            flood_risk=_clamp(flood),
            confidence=confidence,
            active_conditions=active,
            last_updated_tick=last_updated,
        )

    def all_dna(self, tick_now: int) -> dict[str, SegmentDNA]:
        """DNA for every segment that has ever been confirmed."""
        return {sid: self.dna_for(sid, tick_now) for sid in self._conditions}

    def confirmations(self) -> list[Confirmation]:
        """All confirmations reached so far, oldest first."""
        return list(self._confirmations)

    def reset(self) -> None:
        """Forget all reports, conditions and confirmations."""
        self._trackers.clear()
        self._conditions.clear()
        self._confirmations.clear()
