"""Consensus, decay and healing tests for Road DNA."""

from __future__ import annotations

import uuid

from tata_backend.events import EdgeEvent, EventType
from tata_backend.network import BASELINE, SEGMENTS
from tata_backend.road_dna import RoadDNANetwork

_SEG = SEGMENTS[0].id


def _event(pseudonym: str, event_type: EventType, tick: int, severity: float = 1.0) -> EdgeEvent:
    return EdgeEvent(
        event_id=str(uuid.uuid4()),
        pseudonym=pseudonym,
        route_id=SEGMENTS[0].route_id,
        segment_id=_SEG,
        event_type=event_type,
        severity=severity,
        lat=SEGMENTS[0].center.lat,
        lng=SEGMENTS[0].center.lng,
        tick=tick,
        label="x",
    )


def test_two_pseudonyms_two_buckets_no_confirmation() -> None:
    net = RoadDNANetwork()
    assert net.ingest(_event("p1", "suspension_shock", 0)) is None
    assert net.ingest(_event("p2", "suspension_shock", 30)) is None
    assert net.confirmations() == []


def test_three_pseudonyms_same_bucket_no_confirmation() -> None:
    net = RoadDNANetwork()
    assert net.ingest(_event("p1", "suspension_shock", 0)) is None
    assert net.ingest(_event("p2", "suspension_shock", 5)) is None
    # tick 10 is still bucket 0 (10 // 30 == 0)
    assert net.ingest(_event("p3", "suspension_shock", 10)) is None
    assert net.confirmations() == []


def test_three_pseudonyms_two_buckets_confirms_and_flood_rises() -> None:
    net = RoadDNANetwork()
    assert net.ingest(_event("p1", "sustained_slow", 0)) is None
    assert net.ingest(_event("p2", "sustained_slow", 10)) is None
    conf = net.ingest(_event("p3", "sustained_slow", 35))
    assert conf is not None
    assert conf.reporter_count == 3
    dna = net.dna_for(_SEG, 35)
    assert dna.flood_risk > BASELINE["flood_risk"] + 20.0
    assert dna.active_conditions


def test_single_pseudonym_many_reports_never_confirms() -> None:
    net = RoadDNANetwork()
    for t in range(0, 400, 35):
        assert net.ingest(_event("solo", "suspension_shock", t)) is None
    assert net.confirmations() == []
    dna = net.dna_for(_SEG, 500)
    assert dna.comfort == BASELINE["comfort"]
    assert dna.active_conditions == []


def test_healing_over_time() -> None:
    net = RoadDNANetwork()
    net.ingest(_event("p1", "suspension_shock", 0))
    net.ingest(_event("p2", "suspension_shock", 10))
    conf = net.ingest(_event("p3", "suspension_shock", 30))
    assert conf is not None

    dna0 = net.dna_for(_SEG, 0)
    assert dna0.comfort < 45.0  # heavily degraded (92 - 55 = 37)

    dna_half = net.dna_for(_SEG, 400)
    midpoint = (BASELINE["comfort"] + dna0.comfort) / 2.0
    assert abs(dna_half.comfort - midpoint) < 4.0  # ~halfway recovered

    dna_late = net.dna_for(_SEG, 2000)
    assert abs(dna_late.comfort - BASELINE["comfort"]) < 2.0
    assert dna_late.active_conditions == []


def test_reconfirmation_resets_decay() -> None:
    net = RoadDNANetwork()
    net.ingest(_event("p1", "suspension_shock", 0))
    net.ingest(_event("p2", "suspension_shock", 10))
    net.ingest(_event("p3", "suspension_shock", 30))

    # Fresh consensus long after the first window emptied.
    net.ingest(_event("p4", "suspension_shock", 355))
    net.ingest(_event("p5", "suspension_shock", 365))
    net.ingest(_event("p6", "suspension_shock", 385))

    dna = net.dna_for(_SEG, 400)
    assert dna.comfort < 45.0  # still heavily degraded — decay clock reset
