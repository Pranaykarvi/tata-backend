"""End-to-end tests over the whole engine: sim -> consensus -> routing."""

from __future__ import annotations

from tata_backend.network import get_route
from tata_backend.simulation import Simulation


def _recs(sim: Simulation) -> dict[str, str]:
    return {r.profile_id: r.route_id for r in sim._recommendations}


def _confirmed_on(sim: Simulation, route_id: str) -> list[str]:
    return [
        s
        for s in sim._confirmed_hazard_segments()
        if s.startswith(route_id)
    ]


def test_full_stack_seed_hazards() -> None:
    sim = Simulation(seed=1)
    sim.seed_default_hazards()
    for _ in range(400):
        sim.step()
    confirmed = [h for h in sim.snapshot()["hazards"] if h["confirmed"]]
    assert len(confirmed) == 3
    recs = _recs(sim)
    assert len(set(recs.values())) >= 2
    assert recs["commuter"] == "A"
    assert recs["family"] != "A"


def test_generality_route_c() -> None:
    sim = Simulation(seed=2)
    for seg in get_route("C").segments[3:6]:
        sim.add_hazard(seg.center.lat, seg.center.lng, "pothole_cluster", "judge")
    for _ in range(400):
        sim.step()
    assert _confirmed_on(sim, "C")  # C genuinely degraded — nothing authored
    recs = _recs(sim)
    assert recs["family"] != "C"
    assert recs["ev_owner"] != "C"


def test_symmetry_route_b_overrides_charger() -> None:
    sim = Simulation(seed=2)
    for seg in get_route("B").segments[3:6]:
        sim.add_hazard(seg.center.lat, seg.center.lng, "waterlogging", "judge")
    for _ in range(400):
        sim.step()
    assert _confirmed_on(sim, "B")
    # The EV owner abandons B even though B has the 92%-reliable charger.
    assert _recs(sim)["ev_owner"] != "B"


def test_ablation_under_full_load() -> None:
    sim = Simulation(seed=2)
    sim.seed_default_hazards()
    for seg in get_route("B").segments[3:5]:
        sim.add_hazard(seg.center.lat, seg.center.lng, "waterlogging", "judge")
    for seg in get_route("C").segments[3:5]:
        sim.add_hazard(seg.center.lat, seg.center.lng, "pothole_cluster", "judge")
    for _ in range(400):
        sim.step()
    sim.set_ablation(False)
    collapsed = _recs(sim)
    assert collapsed == {"family": "A", "ev_owner": "A", "commuter": "A"}


def test_healing_returns_to_a() -> None:
    sim = Simulation(seed=2)
    sim.set_noise(0.0)  # isolate healing from spurious re-confirmation
    sim.seed_default_hazards()
    for _ in range(250):
        sim.step()
    assert _recs(sim)["family"] != "A"  # A degraded and avoided

    sim.clear_hazards()
    for _ in range(2000):
        sim.step()

    assert _recs(sim)["family"] == "A"  # healed — A recommended again
    for dna in sim._dna_map.values():
        assert dna.active_conditions == []
