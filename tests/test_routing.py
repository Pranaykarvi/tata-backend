"""Routing, cost function and the ablation switch — the thesis tests."""

from __future__ import annotations

import uuid

from tata_backend.events import EdgeEvent, EventType
from tata_backend.network import BASELINE, get_route
from tata_backend.road_dna import RoadDNANetwork, SegmentDNA
from tata_backend.routing import aggregate_route_scores, evaluate_all


def _confirm(
    net: RoadDNANetwork, segment_id: str, event_type: EventType, base_tick: int = 0
) -> None:
    """Drive a (segment, event_type) to consensus with 3 vehicles / 2 buckets."""
    for i, dt in enumerate((0, 10, 30)):
        net.ingest(
            EdgeEvent(
                event_id=str(uuid.uuid4()),
                pseudonym=f"{segment_id}-{event_type}-{i}",
                route_id=segment_id.split("-")[0],
                segment_id=segment_id,
                event_type=event_type,
                severity=1.0,
                lat=0.0,
                lng=0.0,
                tick=base_tick + dt,
                label="x",
            )
        )


def _recs_by_profile(recs: list) -> dict[str, str]:
    return {r.profile_id: r.route_id for r in recs}


def test_ablation_all_profiles_choose_route_a() -> None:
    net = RoadDNANetwork()  # empty DNA network
    recs = evaluate_all(net.all_dna(0), 0, use_road_dna=False)
    by_profile = _recs_by_profile(recs)
    assert by_profile["family"] == "A"
    assert by_profile["ev_owner"] == "A"
    assert by_profile["commuter"] == "A"


def test_hazards_on_a_diverge_profiles() -> None:
    net = RoadDNANetwork()
    route_a = get_route("A")
    for seg in route_a.segments[2:5]:  # three degraded segments on A
        _confirm(net, seg.id, "sustained_slow")
    recs = evaluate_all(net.all_dna(35), 35, use_road_dna=True)
    by_profile = _recs_by_profile(recs)
    assert by_profile["commuter"] == "A"
    assert by_profile["family"] != "A"
    assert len(set(by_profile.values())) >= 2


def test_ev_recommendation_has_reliable_charger() -> None:
    net = RoadDNANetwork()
    route_a = get_route("A")
    for seg in route_a.segments[2:5]:
        _confirm(net, seg.id, "sustained_slow")
    recs = evaluate_all(net.all_dna(35), 35, use_road_dna=True)
    ev = next(r for r in recs if r.profile_id == "ev_owner")
    from tata_backend.network import chargers_for_route

    best = max(c.reliability for c in chargers_for_route(ev.route_id))
    assert best >= 0.8


def _dna(segment_id: str, comfort: float) -> SegmentDNA:
    return SegmentDNA(
        segment_id=segment_id,
        comfort=comfort,
        safety=BASELINE["safety"],
        ev_efficiency=BASELINE["ev_efficiency"],
        flood_risk=BASELINE["flood_risk"],
        confidence=1.0,
        active_conditions=["rough surface"] if comfort < 60 else [],
        last_updated_tick=0,
    )


def test_length_weighted_beats_min_aggregation() -> None:
    route_a = get_route("A")
    segs = route_a.segments

    one_bad = {s.id: _dna(s.id, 92.0) for s in segs}
    one_bad[segs[0].id] = _dna(segs[0].id, 20.0)

    all_bad = {s.id: _dna(s.id, 20.0) for s in segs}

    score_one = aggregate_route_scores(route_a, one_bad).comfort
    score_all = aggregate_route_scores(route_a, all_bad).comfort
    # Under min() these would be EQUAL (both 20). Length-weighted must separate them.
    assert score_one > score_all + 30.0


def test_family_returns_to_a_after_decay() -> None:
    net = RoadDNANetwork()
    route_a = get_route("A")
    for seg in route_a.segments[2:5]:
        _confirm(net, seg.id, "sustained_slow", base_tick=0)

    # Immediately after confirmation family avoids A...
    near = _recs_by_profile(evaluate_all(net.all_dna(35), 35, use_road_dna=True))
    assert near["family"] != "A"

    # ...but with no re-confirmation the condition decays and A recovers.
    far = _recs_by_profile(evaluate_all(net.all_dna(3000), 3000, use_road_dna=True))
    assert far["family"] == "A"
