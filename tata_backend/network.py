"""Offline corridor geometry: Marathahalli -> Silk Board, Bengaluru.

Three parallel routes are defined by real-ish junction anchors, densified to a
~120 m point spacing and chunked into ~1200 m ``Segment`` objects.

CRITICAL DESIGN CONSTRAINT — NO PER-ROUTE BASELINE DNA.
There is exactly ONE global baseline for every segment on every route
(:data:`BASELINE`). Every route-quality difference the system ever shows must
emerge from fleet-confirmed events, never from authored per-route scores. This
is load-bearing for the ablation proof in Phase 4.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .geometry import (
    LatLng,
    cumulative_distances,
    densify,
    haversine_m,
    point_at_distance,
)

# The single global baseline. Do not add per-route variants anywhere.
BASELINE: dict[str, float] = {
    "comfort": 92.0,
    "safety": 90.0,
    "ev_efficiency": 88.0,
    "flood_risk": 4.0,
}

_SPACING_M: float = 120.0
_TARGET_SEGMENT_M: float = 1200.0


@dataclass(frozen=True)
class Segment:
    """A ~1200 m stretch of a single route."""

    id: str
    route_id: str
    index: int
    points: list[LatLng]
    length_m: float
    center: LatLng


@dataclass(frozen=True)
class Route:
    """A named corridor option between the fixed origin and destination."""

    id: str
    name: str
    via: str
    base_minutes: float
    anchors: list[LatLng]
    segments: list[Segment] = field(default_factory=list)


@dataclass(frozen=True)
class Charger:
    """A charging station attached to a route."""

    id: str
    name: str
    route_id: str
    reliability: float
    stalls: int
    lat: float
    lng: float


# --- Origin / destination (shared by all routes) --------------------------
ORIGIN = LatLng(12.9591, 77.6974)  # Marathahalli
DESTINATION = LatLng(12.9172, 77.6229)  # Central Silk Board


# --- Anchor definitions (approximate real junctions) ----------------------
_ROUTE_A_ANCHORS = [
    LatLng(12.9591, 77.6974),  # Marathahalli
    LatLng(12.9505, 77.6968),  # Kadubeesanahalli
    LatLng(12.9412, 77.6935),  # Bellandur ORR
    LatLng(12.9331, 77.6851),  # Bellandur lake
    LatLng(12.9256, 77.6742),  # Iblur junction
    LatLng(12.9181, 77.6602),  # Agara
    LatLng(12.9098, 77.6448),  # Bommanahalli approach
    LatLng(12.9061, 77.6339),  # Bommanahalli flyover
    LatLng(12.9120, 77.6270),  # HSR-Silk merge
    LatLng(12.9172, 77.6229),  # Central Silk Board
]

_ROUTE_B_ANCHORS = [
    LatLng(12.9591, 77.6974),  # Marathahalli
    LatLng(12.9498, 77.7010),  # Marathahalli bridge south
    LatLng(12.9402, 77.7005),  # Kaikondrahalli
    LatLng(12.9290, 77.6940),  # HSR sector 1
    LatLng(12.9160, 77.6905),  # HSR sector 2
    LatLng(12.9080, 77.6790),  # HSR sector 6
    LatLng(12.9040, 77.6640),  # HSR BDA complex
    LatLng(12.9060, 77.6490),  # Bommanahalli link
    LatLng(12.9110, 77.6360),  # Madiwala approach
    LatLng(12.9150, 77.6280),  # Silk Board east
    LatLng(12.9172, 77.6229),  # Central Silk Board
]

_ROUTE_C_ANCHORS = [
    LatLng(12.9591, 77.6974),  # Marathahalli
    LatLng(12.9612, 77.6820),  # Kartik Nagar
    LatLng(12.9600, 77.6650),  # Domlur flyover
    LatLng(12.9560, 77.6510),  # Domlur
    LatLng(12.9480, 77.6420),  # Koramangala 80ft
    LatLng(12.9380, 77.6360),  # Koramangala 5th block
    LatLng(12.9300, 77.6310),  # Koramangala Sony junction
    LatLng(12.9235, 77.6280),  # Madiwala market
    LatLng(12.9190, 77.6250),  # Silk Board north
    LatLng(12.9172, 77.6229),  # Central Silk Board
]


def _build_segments(route_id: str, anchors: list[LatLng]) -> list[Segment]:
    """Densify anchors and cut them into ~1200 m contiguous segments."""
    pts = densify(anchors, _SPACING_M)
    cum = cumulative_distances(pts)
    total = cum[-1]
    n = max(1, round(total / _TARGET_SEGMENT_M))
    seg_len = total / n

    # Bucket each densified point into a segment by cumulative distance.
    buckets: list[list[LatLng]] = [[] for _ in range(n)]
    for pt, c in zip(pts, cum):
        idx = min(n - 1, int(c / seg_len))
        buckets[idx].append(pt)

    segments: list[Segment] = []
    for i in range(n):
        seg_pts = list(buckets[i])
        # Close the gap to the next segment so map polylines stay continuous.
        if i + 1 < n and buckets[i + 1]:
            seg_pts = seg_pts + [buckets[i + 1][0]]
        length = cumulative_distances(seg_pts)[-1]
        center = point_at_distance(seg_pts, length / 2.0)
        segments.append(
            Segment(
                id=f"{route_id}-S{i:02d}",
                route_id=route_id,
                index=i,
                points=seg_pts,
                length_m=length,
                center=center,
            )
        )
    return segments


ROUTES: list[Route] = [
    Route("A", "ORR Direct", "Bellandur → Bommanahalli", 19.0, _ROUTE_A_ANCHORS),
    Route("B", "HSR Bypass", "HSR Layout", 27.0, _ROUTE_B_ANCHORS),
    Route("C", "Inner Ring", "Domlur → Koramangala", 29.0, _ROUTE_C_ANCHORS),
]

for _route in ROUTES:
    object.__setattr__(_route, "segments", _build_segments(_route.id, _route.anchors))

SEGMENTS: list[Segment] = [seg for r in ROUTES for seg in r.segments]

_SEGMENTS_BY_ID: dict[str, Segment] = {s.id: s for s in SEGMENTS}
_ROUTES_BY_ID: dict[str, Route] = {r.id: r for r in ROUTES}


CHARGERS: list[Charger] = [
    Charger("CH-A", "Bommanahalli", "A", 0.55, 2, 12.9061, 77.6339),
    Charger("CH-B", "HSR Layout", "B", 0.92, 6, 12.9080, 77.6790),
    Charger("CH-C", "Koramangala", "C", 0.80, 4, 12.9380, 77.6360),
]

_CHARGERS_BY_ROUTE: dict[str, list[Charger]] = {}
for _ch in CHARGERS:
    _CHARGERS_BY_ROUTE.setdefault(_ch.route_id, []).append(_ch)


def get_route(route_id: str) -> Route:
    """Return the route with ``route_id`` (raises KeyError if absent)."""
    return _ROUTES_BY_ID[route_id]


def get_segment(segment_id: str) -> Segment:
    """Return the segment with ``segment_id`` (raises KeyError if absent)."""
    return _SEGMENTS_BY_ID[segment_id]


def chargers_for_route(route_id: str) -> list[Charger]:
    """Chargers attached to ``route_id`` (possibly empty)."""
    return _CHARGERS_BY_ROUTE.get(route_id, [])


def nearest_segment(lat: float, lng: float) -> Segment:
    """The segment on any route whose center is closest to (lat, lng)."""
    target = LatLng(lat, lng)
    best = SEGMENTS[0]
    best_d = haversine_m(best.center, target)
    for seg in SEGMENTS[1:]:
        d = haversine_m(seg.center, target)
        if d < best_d:
            best_d = d
            best = seg
    return best


def _latlng_json(p: LatLng) -> dict[str, float]:
    return {"lat": p.lat, "lng": p.lng}


def network_json() -> dict:
    """Static network payload sent to clients on connect."""
    return {
        "origin": _latlng_json(ORIGIN),
        "destination": _latlng_json(DESTINATION),
        "baseline": dict(BASELINE),
        "routes": [
            {
                "id": r.id,
                "name": r.name,
                "via": r.via,
                "base_minutes": r.base_minutes,
                "segment_ids": [s.id for s in r.segments],
            }
            for r in ROUTES
        ],
        "segments": [
            {
                "id": s.id,
                "route_id": s.route_id,
                "index": s.index,
                "length_m": round(s.length_m, 1),
                "center": _latlng_json(s.center),
                "points": [_latlng_json(p) for p in s.points],
            }
            for s in SEGMENTS
        ],
        "chargers": [
            {
                "id": c.id,
                "name": c.name,
                "route_id": c.route_id,
                "reliability": c.reliability,
                "stalls": c.stalls,
                "lat": c.lat,
                "lng": c.lng,
            }
            for c in CHARGERS
        ],
    }
