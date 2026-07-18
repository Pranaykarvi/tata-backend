"""The live simulation: vehicles, runtime hazards, consensus and metrics.

Eight vehicles are distributed uniformly across the three routes (3/3/2) — NOT
weighted toward Route A. They drive the corridor, trip over hazards, emit edge
events under rotating pseudonyms, and the consensus/decay engine turns those
into live Road DNA. Everything the demo shows is derived here each ``step``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Literal

from .events import PseudonymBroker, RawSample, detect
from .geometry import (
    LatLng,
    bearing_deg,
    cumulative_distances,
    densify,
    haversine_m,
    point_at_distance,
)
from .network import (
    ROUTES,
    SEGMENTS,
    get_route,
    get_segment,
    nearest_segment,
)
from .road_dna import RoadDNANetwork
from .routing import PROFILES, evaluate_all

_STEP_M: float = 320.0
_JITTER: float = 0.15
_TRIGGER_M: float = 160.0
_NOISE_DEFAULT: float = 0.02

# Exactly three of the eight vehicles are "ego" cars — one per driver profile,
# whose own private data we may show. The other five are anonymous fleet
# contributors: they share only public road observations, never identity.
_EV_START_BATTERY: float = 18.0
_EV_DRAIN_PER_TICK: float = 0.02
_EV_MIN_BATTERY: float = 5.0


@dataclass(frozen=True)
class _VehiclePlan:
    route_id: str
    kind: Literal["ego", "fleet"]
    profile_id: str | None
    model: str | None


_VEHICLE_PLAN: list[_VehiclePlan] = [
    _VehiclePlan("A", "ego", "commuter", "Altroz"),
    _VehiclePlan("A", "fleet", None, None),
    _VehiclePlan("A", "fleet", None, None),
    _VehiclePlan("B", "ego", "family", "Harrier"),
    _VehiclePlan("B", "fleet", None, None),
    _VehiclePlan("B", "fleet", None, None),
    _VehiclePlan("C", "ego", "ev_owner", "Nexon EV"),
    _VehiclePlan("C", "fleet", None, None),
]

HazardKind = Literal["waterlogging", "pothole_cluster", "blind_curve", "loose_gravel"]

_KIND_TO_EVENT: dict[str, str] = {
    "waterlogging": "sustained_slow",
    "pothole_cluster": "suspension_shock",
    "blind_curve": "hard_braking",
    "loose_gravel": "wheel_slip",
}

_KIND_LABEL: dict[str, str] = {
    "waterlogging": "Waterlogging",
    "pothole_cluster": "Pothole cluster",
    "blind_curve": "Blind curve",
    "loose_gravel": "Loose gravel",
}

# Above-threshold synthetic sensor values per event type.
_EVENT_SIGNAL: dict[str, dict[str, float]] = {
    "hard_braking": {"brake_decel_ms2": 5.5},
    "suspension_shock": {"vert_accel_g": 0.72},
    "wheel_slip": {"wheel_slip_ratio": 0.30},
    "sustained_slow": {"speed_kmh": 6.0},
}

_CONDITION_LABELS: dict[str, str] = {
    "suspension_shock": "rough surface",
    "hard_braking": "hard braking zone",
    "wheel_slip": "low traction",
    "sustained_slow": "congestion / waterlogging",
}


@dataclass
class Vehicle:
    """A moving vehicle on a fixed route.

    ``kind`` is "ego" (a known driver we may show private data for) or "fleet"
    (an anonymous contributor). ``profile_id``/``model``/``battery_pct`` are only
    populated for ego cars and must never surface on a fleet snapshot entry.
    """

    id: str
    kind: Literal["ego", "fleet"]
    route_id: str
    distance_m: float
    trip_id: str
    profile_id: str | None = None
    model: str | None = None
    battery_pct: float | None = None
    fired_hazards: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class Hazard:
    """A runtime hazard placed on the corridor (seeded or judge-placed)."""

    id: str
    kind: str
    event_type: str
    lat: float
    lng: float
    segment_id: str
    label: str
    placed_by: Literal["seed", "judge"]


class Metrics:
    """Aggregate telemetry, recomputed every step."""

    def __init__(self) -> None:
        self.ticks_elapsed: int = 0
        self.edge_events_total: int = 0
        self.spurious_events_total: int = 0
        self.confirmations_total: int = 0
        self._latency_sum: float = 0.0
        self._latency_count: int = 0
        self._false_confirms: int = 0
        self.hazard_exposure_by_profile: dict[str, int] = {p.id: 0 for p in PROFILES}
        self.ablation_delta: dict[str, dict] = {}

    @property
    def mean_confirmation_latency_ticks(self) -> float:
        if self._latency_count == 0:
            return 0.0
        return self._latency_sum / self._latency_count

    @property
    def false_confirm_rate(self) -> float:
        if self.confirmations_total == 0:
            return 0.0
        return self._false_confirms / self.confirmations_total

    def as_dict(self, noise: float) -> dict:
        return {
            "ticks_elapsed": self.ticks_elapsed,
            "edge_events_total": self.edge_events_total,
            "spurious_events_total": self.spurious_events_total,
            "confirmations_total": self.confirmations_total,
            "mean_confirmation_latency_ticks": round(self.mean_confirmation_latency_ticks, 2),
            "false_confirm_rate": round(self.false_confirm_rate, 4),
            "noise_level": round(noise, 4),
            "hazard_exposure_by_profile": dict(self.hazard_exposure_by_profile),
            "ablation_delta": {k: dict(v) for k, v in self.ablation_delta.items()},
        }


class Simulation:
    """Owns all runtime state and advances the world one tick at a time."""

    def __init__(self, seed: int | None = 7) -> None:
        self._route_points: dict[str, list[LatLng]] = {}
        self._route_length: dict[str, float] = {}
        for route in ROUTES:
            pts = densify(route.anchors, 120.0)
            self._route_points[route.id] = pts
            self._route_length[route.id] = cumulative_distances(pts)[-1]
        self.reset(seed)

    # -- lifecycle ---------------------------------------------------------
    def reset(self, seed: int | None = None) -> None:
        """Rebuild the world. Optionally reseed the RNG for reproducibility."""
        self._rng = random.Random(seed if seed is not None else 7)
        self.dna = RoadDNANetwork()
        self.broker = PseudonymBroker()
        self.tick = 0
        self.running = True
        self.use_road_dna = True
        self.noise = _NOISE_DEFAULT
        self.speed_interval = 0.6
        self.hazards: dict[str, Hazard] = {}
        self._hazard_counter = 0
        self.metrics = Metrics()
        self._first_report_tick: dict[tuple[str, str], int] = {}
        self._confirmed_keys: set[tuple[str, str]] = set()
        self._recent_events: list = []
        self._pseudonyms: dict[str, str] = {}
        self._trip_counter: dict[str, int] = {}

        self.vehicles = []
        per_route_index: dict[str, int] = {}
        route_ids = [p.route_id for p in _VEHICLE_PLAN]
        per_route_count = {rid: route_ids.count(rid) for rid in set(route_ids)}
        for i, plan in enumerate(_VEHICLE_PLAN):
            k = per_route_index.get(plan.route_id, 0)
            per_route_index[plan.route_id] = k + 1
            length = self._route_length[plan.route_id]
            vid = f"VH-{i + 1:02d}"
            trip_id = f"{vid}-t0"
            self._trip_counter[vid] = 0
            battery = (
                _EV_START_BATTERY if plan.profile_id == "ev_owner" else None
            )
            self.vehicles.append(
                Vehicle(
                    id=vid,
                    kind=plan.kind,
                    route_id=plan.route_id,
                    distance_m=length * (k / max(1, per_route_count[plan.route_id])),
                    trip_id=trip_id,
                    profile_id=plan.profile_id,
                    model=plan.model,
                    battery_pct=battery,
                )
            )
            self._pseudonyms[vid] = self.broker.rotate_per_trip(vid, trip_id)

        self._recompute_derived()

    # -- hazards -----------------------------------------------------------
    def add_hazard(
        self, lat: float, lng: float, kind: str, placed_by: Literal["seed", "judge"] = "judge"
    ) -> Hazard:
        """Place a hazard, snapping it to the nearest segment on any route."""
        seg = nearest_segment(lat, lng)
        event_type = _KIND_TO_EVENT[kind]
        self._hazard_counter += 1
        hazard = Hazard(
            id=f"H{self._hazard_counter}",
            kind=kind,
            event_type=event_type,
            lat=seg.center.lat,
            lng=seg.center.lng,
            segment_id=seg.id,
            label=_KIND_LABEL[kind],
            placed_by=placed_by,
        )
        self.hazards[hazard.id] = hazard
        # A newly placed hazard should be tripped afresh by passing vehicles.
        for v in self.vehicles:
            v.fired_hazards.discard(hazard.id)
        return hazard

    def remove_hazard(self, hazard_id: str) -> bool:
        """Remove a hazard by id. Returns True if it existed."""
        return self.hazards.pop(hazard_id, None) is not None

    def clear_hazards(self) -> None:
        """Remove all hazards."""
        self.hazards.clear()

    def seed_default_hazards(self) -> None:
        """Place the three demo hazards, all on Route A."""
        self.add_hazard(12.9061, 77.6339, "waterlogging", "seed")  # Bommanahalli flyover
        self.add_hazard(12.9098, 77.6448, "pothole_cluster", "seed")  # after Bommanahalli
        self.add_hazard(12.9181, 77.6602, "blind_curve", "seed")  # Silk Board merge approach

    # -- controls ----------------------------------------------------------
    def set_ablation(self, use_road_dna: bool) -> None:
        """Toggle the Road DNA layer on/off."""
        self.use_road_dna = use_road_dna
        self._recompute_derived()

    def set_noise(self, level: float) -> None:
        """Set the sensor-noise probability per vehicle per tick (0.0–1.0)."""
        self.noise = max(0.0, min(1.0, level))

    # -- simulation step ---------------------------------------------------
    def step(self) -> None:
        """Advance the world by one tick."""
        if not self.running:
            return
        self.tick += 1
        for v in self.vehicles:
            self._advance_vehicle(v)
            self._drain_battery(v)
            self._trip_hazards(v)
            self._inject_noise(v)
        self.metrics.ticks_elapsed = self.tick
        self._recompute_derived()

    def _drain_battery(self, v: Vehicle) -> None:
        if v.battery_pct is None:
            return
        v.battery_pct = max(_EV_MIN_BATTERY, v.battery_pct - _EV_DRAIN_PER_TICK)

    def _advance_vehicle(self, v: Vehicle) -> None:
        length = self._route_length[v.route_id]
        delta = _STEP_M * (1.0 + self._rng.uniform(-_JITTER, _JITTER))
        v.distance_m += delta
        if v.distance_m >= length:
            v.distance_m -= length
            self._trip_counter[v.id] += 1
            v.trip_id = f"{v.id}-t{self._trip_counter[v.id]}"
            v.fired_hazards.clear()
            self._pseudonyms[v.id] = self.broker.rotate_per_trip(v.id, v.trip_id)

    def _position(self, v: Vehicle) -> LatLng:
        return point_at_distance(self._route_points[v.route_id], v.distance_m)

    def _heading(self, v: Vehicle) -> float:
        """Compass bearing (deg) the vehicle is travelling, from the polyline."""
        pts = self._route_points[v.route_id]
        length = self._route_length[v.route_id]
        pos = point_at_distance(pts, v.distance_m)
        ahead = point_at_distance(pts, min(length, v.distance_m + 30.0))
        if ahead.lat == pos.lat and ahead.lng == pos.lng:
            behind = point_at_distance(pts, max(0.0, v.distance_m - 30.0))
            return bearing_deg(behind, pos)
        return bearing_deg(pos, ahead)

    def _fleet_contribution(self, v: Vehicle) -> dict:
        """The public road datum a fleet car is currently sharing (no identity)."""
        pos = self._position(v)
        segs = get_route(v.route_id).segments
        seg = min(segs, key=lambda s: haversine_m(s.center, pos))
        dna = self._dna_map.get(seg.id)
        condition = dna.active_conditions[0] if dna and dna.active_conditions else None
        return {"segment_id": seg.id, "condition": condition}

    def _trip_hazards(self, v: Vehicle) -> None:
        pos = self._position(v)
        for hazard in self.hazards.values():
            if hazard.id in v.fired_hazards:
                continue
            if haversine_m(pos, LatLng(hazard.lat, hazard.lng)) <= _TRIGGER_M:
                v.fired_hazards.add(hazard.id)
                self._emit(v, hazard.segment_id, hazard.event_type, pos)

    def _inject_noise(self, v: Vehicle) -> None:
        if self.noise <= 0.0:
            return
        if self._rng.random() >= self.noise:
            return
        # A spurious sensor spike at the vehicle's CURRENT position, of a random
        # type. Consensus must reject nearly all of these — that is the point the
        # false_confirm_rate metric measures.
        pos = self._position(v)
        seg = nearest_segment(pos.lat, pos.lng)
        event_type = self._rng.choice(list(_EVENT_SIGNAL.keys()))
        self.metrics.spurious_events_total += 1
        self._emit(v, seg.id, event_type, pos)

    def _emit(self, v: Vehicle, segment_id: str, event_type: str, pos: LatLng) -> None:
        seg = get_segment(segment_id)
        signal = _EVENT_SIGNAL[event_type]
        sample = RawSample(
            vehicle_id=v.id,
            route_id=seg.route_id,
            segment_id=segment_id,
            tick=self.tick,
            lat=pos.lat,
            lng=pos.lng,
            speed_kmh=signal.get("speed_kmh", 45.0),
            brake_decel_ms2=signal.get("brake_decel_ms2", 0.0),
            vert_accel_g=signal.get("vert_accel_g", 0.0),
            wheel_slip_ratio=signal.get("wheel_slip_ratio", 0.0),
        )
        event = detect(sample, self._pseudonyms[v.id])
        if event is None:
            return
        self.metrics.edge_events_total += 1
        self._recent_events.append(event)
        if len(self._recent_events) > 20:
            self._recent_events = self._recent_events[-20:]

        key = (event.segment_id, event.event_type)
        self._first_report_tick.setdefault(key, event.tick)

        conf = self.dna.ingest(event)
        if conf is not None:
            self.metrics.confirmations_total += 1
            # Latency is measured only for the FIRST time a (segment, type) reaches
            # consensus — re-confirmations of a persistent hazard must not inflate it.
            if key not in self._confirmed_keys:
                self._confirmed_keys.add(key)
                latency = conf.tick - self._first_report_tick[key]
                self.metrics._latency_sum += latency
                self.metrics._latency_count += 1
            if not self._hazard_near_segment(conf.segment_id):
                self.metrics._false_confirms += 1

    def _hazard_near_segment(self, segment_id: str) -> bool:
        center = get_segment(segment_id).center
        for hazard in self.hazards.values():
            if haversine_m(center, LatLng(hazard.lat, hazard.lng)) <= _TRIGGER_M:
                return True
        return False

    # -- derived (recommendations, ablation, exposure) ---------------------
    def _recompute_derived(self) -> None:
        dna_map = self.dna.all_dna(self.tick)
        self._dna_map = dna_map
        self._recs_on = evaluate_all(dna_map, self.tick, use_road_dna=True)
        self._recs_off = evaluate_all(dna_map, self.tick, use_road_dna=False)
        self._recommendations = self._recs_on if self.use_road_dna else self._recs_off

        on_by_profile = {r.profile_id: r.route_id for r in self._recs_on}
        off_by_profile = {r.profile_id: r.route_id for r in self._recs_off}
        self.metrics.ablation_delta = {
            pid: {
                "route_with_dna": on_by_profile[pid],
                "route_without_dna": off_by_profile[pid],
                "changed": on_by_profile[pid] != off_by_profile[pid],
            }
            for pid in on_by_profile
        }

        confirmed_segments = self._confirmed_hazard_segments()
        current_by_profile = {r.profile_id: r.route_id for r in self._recommendations}
        exposure: dict[str, int] = {}
        for pid, route_id in current_by_profile.items():
            route_seg_ids = {s.id for s in get_route(route_id).segments}
            exposure[pid] = len(confirmed_segments & route_seg_ids)
        self.metrics.hazard_exposure_by_profile = exposure

    def _confirmed_hazard_segments(self) -> set[str]:
        """Segments carrying a hazard whose condition is currently active."""
        result: set[str] = set()
        for hazard in self.hazards.values():
            dna = self._dna_map.get(hazard.segment_id)
            if dna is None:
                continue
            label = _CONDITION_LABELS[hazard.event_type]
            if label in dna.active_conditions:
                result.add(hazard.segment_id)
        return result

    def _confirmation_lookup(self) -> dict[tuple[str, str], int]:
        lookup: dict[tuple[str, str], int] = {}
        for c in self.dna.confirmations():
            lookup[(c.segment_id, c.event_type)] = c.reporter_count
        return lookup

    def _ego_status(self, v: Vehicle) -> dict:
        """The ego car's OWN data (not a privacy leak — it is that driver's car)."""
        if v.profile_id == "ev_owner":
            batt = round(v.battery_pct or 0.0, 1)
            return {"battery_pct": batt, "label": f"{round(batt)}% battery"}
        if v.profile_id == "family":
            return {"occupants": 4, "label": "4 on board"}
        return {"label": "fastest route"}

    def _vehicle_view(self, v: Vehicle) -> dict:
        """Serialise a vehicle. Fleet entries carry ONLY public road data — no
        model, no profile, no trip/pseudonym linkage."""
        pos = self._position(v)
        base = {
            "id": v.id,
            "kind": v.kind,
            "route_id": v.route_id,
            "lat": pos.lat,
            "lng": pos.lng,
            "heading": round(self._heading(v), 1),
        }
        if v.kind == "ego":
            base["profile_id"] = v.profile_id
            base["model"] = v.model
            base["status"] = self._ego_status(v)
        else:
            base["contributing"] = self._fleet_contribution(v)
        return base

    # -- snapshot ----------------------------------------------------------
    def snapshot(self) -> dict:
        """A privacy-preserving, JSON-serialisable view of the world."""
        conf_lookup = self._confirmation_lookup()
        active_segments = self._confirmed_hazard_segments()

        return {
            "tick": self.tick,
            "running": self.running,
            "use_road_dna": self.use_road_dna,
            "speed_interval": self.speed_interval,
            "vehicles": [self._vehicle_view(v) for v in self.vehicles],
            "recent_events": [
                {
                    "event_id": e.event_id,
                    "pseudonym": e.pseudonym,
                    "route_id": e.route_id,
                    "segment_id": e.segment_id,
                    "event_type": e.event_type,
                    "severity": round(e.severity, 3),
                    "lat": e.lat,
                    "lng": e.lng,
                    "tick": e.tick,
                    "label": e.label,
                }
                for e in reversed(self._recent_events)
            ],
            "road_dna": {
                sid: {
                    "comfort": round(d.comfort, 1),
                    "safety": round(d.safety, 1),
                    "ev_efficiency": round(d.ev_efficiency, 1),
                    "flood_risk": round(d.flood_risk, 1),
                    "confidence": round(d.confidence, 3),
                    "active_conditions": list(d.active_conditions),
                }
                for sid, d in self._dna_map.items()
            },
            "recommendations": [
                {
                    "profile_id": r.profile_id,
                    "route_id": r.route_id,
                    "route_name": r.route_name,
                    "eta_minutes": r.eta_minutes,
                    "cost": r.cost,
                    "scores": r.scores,
                    "reasons": r.reasons,
                    "alternatives": r.alternatives,
                }
                for r in self._recommendations
            ],
            "confirmations": [
                {
                    "segment_id": c.segment_id,
                    "event_type": c.event_type,
                    "tick": c.tick,
                    "reporter_count": c.reporter_count,
                    "confidence": round(c.confidence, 3),
                    "label": c.label,
                }
                for c in self.dna.confirmations()[-8:]
            ],
            "hazards": [
                {
                    "id": h.id,
                    "kind": h.kind,
                    "event_type": h.event_type,
                    "lat": h.lat,
                    "lng": h.lng,
                    "segment_id": h.segment_id,
                    "label": h.label,
                    "placed_by": h.placed_by,
                    "confirmed": h.segment_id in active_segments,
                    "reporter_count": conf_lookup.get((h.segment_id, h.event_type), 0),
                }
                for h in self.hazards.values()
            ],
            "metrics": self.metrics.as_dict(self.noise),
        }
