"""Geometry + network structural tests."""

from __future__ import annotations

from tata_backend.geometry import (
    LatLng,
    cumulative_distances,
    densify,
    haversine_m,
    nearest_point_index,
    point_at_distance,
)
from tata_backend.network import ROUTES, SEGMENTS


def test_haversine_known_distance() -> None:
    a = LatLng(12.9591, 77.6974)
    b = LatLng(12.9172, 77.6229)
    d = haversine_m(a, b)
    # Marathahalli -> Silk Board is roughly 9 km straight line.
    assert 7_000.0 < d < 11_000.0


def test_densify_spacing_within_tolerance() -> None:
    anchors = [LatLng(12.96, 77.70), LatLng(12.92, 77.62)]
    pts = densify(anchors, 120.0)
    cum = cumulative_distances(pts)
    gaps = [cum[i] - cum[i - 1] for i in range(1, len(pts))]
    for g in gaps:
        assert 0.8 * 120.0 <= g <= 1.2 * 120.0


def test_densify_preserves_endpoints() -> None:
    anchors = [LatLng(12.96, 77.70), LatLng(12.94, 77.66), LatLng(12.92, 77.62)]
    pts = densify(anchors, 120.0)
    assert pts[0] == anchors[0]
    assert pts[-1] == anchors[-1]


def test_point_at_distance_endpoints() -> None:
    anchors = [LatLng(12.96, 77.70), LatLng(12.92, 77.62)]
    pts = densify(anchors, 120.0)
    total = cumulative_distances(pts)[-1]
    assert point_at_distance(pts, 0.0) == pts[0]
    assert point_at_distance(pts, total) == pts[-1]
    assert point_at_distance(pts, -50.0) == pts[0]
    assert point_at_distance(pts, total + 500.0) == pts[-1]


def test_point_at_distance_midpoint() -> None:
    anchors = [LatLng(12.96, 77.70), LatLng(12.92, 77.62)]
    pts = densify(anchors, 120.0)
    total = cumulative_distances(pts)[-1]
    mid = point_at_distance(pts, total / 2.0)
    # Halfway point should be roughly equidistant from both ends.
    da = haversine_m(pts[0], mid)
    db = haversine_m(mid, pts[-1])
    assert abs(da - db) < 200.0


def test_nearest_point_index() -> None:
    pts = [LatLng(12.96, 77.70), LatLng(12.95, 77.68), LatLng(12.94, 77.66)]
    idx, dist = nearest_point_index(pts, LatLng(12.9505, 77.681))
    assert idx == 1
    assert dist < 300.0


def test_segment_lengths_in_range() -> None:
    for seg in SEGMENTS:
        assert 900.0 <= seg.length_m <= 1500.0, (seg.id, seg.length_m)


def test_each_route_has_enough_segments() -> None:
    for route in ROUTES:
        assert len(route.segments) >= 8, (route.id, len(route.segments))


def test_segment_centers_are_on_path() -> None:
    for seg in SEGMENTS:
        # Center should be near the segment's own points.
        _, d = nearest_point_index(seg.points, seg.center)
        assert d < 150.0
