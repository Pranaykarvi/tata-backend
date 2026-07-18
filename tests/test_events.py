"""Edge detection + privacy layer tests."""

from __future__ import annotations

from tata_backend.events import EdgeEvent, PseudonymBroker, RawSample, detect
from tata_backend.network import SEGMENTS, get_segment

_SEG = SEGMENTS[0].id
_ROUTE = SEGMENTS[0].route_id


def _sample(**overrides: float) -> RawSample:
    base = dict(
        vehicle_id="VH-01",
        route_id=_ROUTE,
        segment_id=_SEG,
        tick=17,
        lat=12.95,
        lng=77.69,
        speed_kmh=45.0,
        brake_decel_ms2=0.0,
        vert_accel_g=0.0,
        wheel_slip_ratio=0.0,
    )
    base.update(overrides)
    return RawSample(**base)  # type: ignore[arg-type]


def test_hard_braking_fires_at_threshold() -> None:
    ev = detect(_sample(brake_decel_ms2=4.0), "pseudoA")
    assert ev is not None and ev.event_type == "hard_braking"


def test_suspension_shock_fires_at_threshold() -> None:
    ev = detect(_sample(vert_accel_g=0.45), "pseudoA")
    assert ev is not None and ev.event_type == "suspension_shock"


def test_wheel_slip_fires_at_threshold() -> None:
    ev = detect(_sample(wheel_slip_ratio=0.18), "pseudoA")
    assert ev is not None and ev.event_type == "wheel_slip"


def test_sustained_slow_fires_at_threshold() -> None:
    ev = detect(_sample(speed_kmh=12.0), "pseudoA")
    assert ev is not None and ev.event_type == "sustained_slow"


def test_priority_order_braking_wins() -> None:
    ev = detect(
        _sample(brake_decel_ms2=6.0, vert_accel_g=0.9, wheel_slip_ratio=0.5, speed_kmh=2.0),
        "pseudoA",
    )
    assert ev is not None and ev.event_type == "hard_braking"


def test_nominal_returns_none() -> None:
    assert detect(_sample(), "pseudoA") is None


def test_severity_never_exceeds_one_at_extremes() -> None:
    for over in (
        _sample(brake_decel_ms2=99.0),
        _sample(vert_accel_g=9.0),
        _sample(wheel_slip_ratio=5.0),
        _sample(speed_kmh=-50.0),
    ):
        ev = detect(over, "pseudoA")
        assert ev is not None
        assert 0.0 <= ev.severity <= 1.0


def test_pseudonym_rotates_across_trips() -> None:
    broker = PseudonymBroker()
    p1 = broker.rotate_per_trip("VH-01", "trip-1")
    p2 = broker.rotate_per_trip("VH-01", "trip-2")
    assert p1 != p2
    assert len(p1) == 12 and len(p2) == 12
    # Deterministic within the same process for the same trip.
    assert broker.rotate_per_trip("VH-01", "trip-1") == p1


def test_pseudonym_not_raw_vehicle_id() -> None:
    broker = PseudonymBroker()
    p = broker.rotate_per_trip("VH-01", "trip-1")
    assert "VH-01" not in p


def test_event_coords_snap_to_segment_center() -> None:
    seg = get_segment(_SEG)
    ev = detect(_sample(brake_decel_ms2=5.0, lat=12.9999, lng=77.9999), "pseudoA")
    assert ev is not None
    assert ev.lat == seg.center.lat
    assert ev.lng == seg.center.lng
    assert (ev.lat, ev.lng) != (12.9999, 77.9999)


def test_tick_is_coarsened_to_five() -> None:
    ev = detect(_sample(brake_decel_ms2=5.0, tick=17), "pseudoA")
    assert ev is not None and ev.tick == 15


def test_no_raw_vehicle_id_on_event() -> None:
    ev = detect(_sample(brake_decel_ms2=5.0), "pseudoA")
    assert ev is not None
    assert "VH-01" not in str(vars(ev))
    assert isinstance(ev, EdgeEvent)
