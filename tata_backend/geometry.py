"""Pure geometry helpers for corridor construction. No mutable state.

All distances are in metres. Coordinates are WGS84 lat/lng degrees.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

_EARTH_RADIUS_M: float = 6_371_000.0


@dataclass(frozen=True)
class LatLng:
    """An immutable geographic point."""

    lat: float
    lng: float


def haversine_m(a: LatLng, b: LatLng) -> float:
    """Great-circle distance between two points, in metres."""
    lat1 = math.radians(a.lat)
    lat2 = math.radians(b.lat)
    dlat = math.radians(b.lat - a.lat)
    dlng = math.radians(b.lng - a.lng)
    h = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2.0) ** 2
    )
    return 2.0 * _EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(h)))


def bearing_deg(a: LatLng, b: LatLng) -> float:
    """Initial compass bearing from ``a`` to ``b``, in degrees [0, 360)."""
    lat1 = math.radians(a.lat)
    lat2 = math.radians(b.lat)
    dlng = math.radians(b.lng - a.lng)
    x = math.sin(dlng) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlng)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def _lerp(a: LatLng, b: LatLng, t: float) -> LatLng:
    """Linear interpolation between two points (fine at city scale)."""
    return LatLng(a.lat + (b.lat - a.lat) * t, a.lng + (b.lng - a.lng) * t)


def densify(anchors: list[LatLng], spacing_m: float = 120.0) -> list[LatLng]:
    """Resample a polyline so consecutive points sit ~spacing_m apart.

    The first and last anchors are preserved exactly. Interior spacing lands
    within a small tolerance of ``spacing_m``.
    """
    if len(anchors) < 2:
        return list(anchors)
    out: list[LatLng] = [anchors[0]]
    for i in range(len(anchors) - 1):
        a = anchors[i]
        b = anchors[i + 1]
        seg = haversine_m(a, b)
        if seg <= 0.0:
            continue
        steps = max(1, round(seg / spacing_m))
        for s in range(1, steps + 1):
            out.append(_lerp(a, b, s / steps))
    return out


def cumulative_distances(pts: list[LatLng]) -> list[float]:
    """Cumulative distance from the first point to each point, in metres."""
    cum: list[float] = [0.0]
    for i in range(1, len(pts)):
        cum.append(cum[-1] + haversine_m(pts[i - 1], pts[i]))
    return cum


def point_at_distance(pts: list[LatLng], d_m: float) -> LatLng:
    """Point located ``d_m`` metres along the polyline.

    Clamps to the first point at/below 0 and the last point at/above total.
    """
    if not pts:
        raise ValueError("point_at_distance requires at least one point")
    if len(pts) == 1:
        return pts[0]
    cum = cumulative_distances(pts)
    total = cum[-1]
    if d_m <= 0.0:
        return pts[0]
    if d_m >= total:
        return pts[-1]
    for i in range(1, len(pts)):
        if cum[i] >= d_m:
            span = cum[i] - cum[i - 1]
            t = 0.0 if span == 0.0 else (d_m - cum[i - 1]) / span
            return _lerp(pts[i - 1], pts[i], t)
    return pts[-1]


def nearest_point_index(pts: list[LatLng], p: LatLng) -> tuple[int, float]:
    """Index of the nearest point in ``pts`` to ``p`` and its distance (m)."""
    if not pts:
        raise ValueError("nearest_point_index requires at least one point")
    best_i = 0
    best_d = haversine_m(pts[0], p)
    for i in range(1, len(pts)):
        d = haversine_m(pts[i], p)
        if d < best_d:
            best_d = d
            best_i = i
    return best_i, best_d
