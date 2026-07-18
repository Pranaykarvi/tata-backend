"""Edge event detection and the privacy layer.

An on-vehicle "edge" turns raw telemetry into a small, privacy-preserving
:class:`EdgeEvent`. Two privacy guarantees are enforced here:

1. Pseudonymity — the raw ``vehicle_id`` never appears on an EdgeEvent. A
   :class:`PseudonymBroker` issues a per-trip HMAC pseudonym that is not
   reversible and not stable across trips.
2. Coarsening — an EdgeEvent's coordinates snap to the segment centre (never the
   raw sample position) and its tick is floored to the nearest 5.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import uuid
from dataclasses import dataclass
from typing import Literal

from .network import get_segment

EventType = Literal["hard_braking", "suspension_shock", "wheel_slip", "sustained_slow"]

_TICK_BUCKET: int = 5


@dataclass(frozen=True)
class RawSample:
    """Raw on-vehicle telemetry. Never leaves the edge in this form."""

    vehicle_id: str
    route_id: str
    segment_id: str
    tick: int
    lat: float
    lng: float
    speed_kmh: float
    brake_decel_ms2: float
    vert_accel_g: float
    wheel_slip_ratio: float


@dataclass(frozen=True)
class EdgeEvent:
    """A privacy-preserving observation emitted to the consensus layer."""

    event_id: str
    pseudonym: str
    route_id: str
    segment_id: str
    event_type: EventType
    severity: float
    lat: float
    lng: float
    tick: int
    label: str


_LABELS: dict[str, str] = {
    "hard_braking": "Hard braking",
    "suspension_shock": "Suspension shock",
    "wheel_slip": "Wheel slip",
    "sustained_slow": "Sustained slow",
}


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def detect(sample: RawSample, pseudonym: str) -> EdgeEvent | None:
    """Classify a raw sample into an :class:`EdgeEvent`, or ``None`` if nominal.

    Priority order, first match wins: hard_braking, suspension_shock,
    wheel_slip, sustained_slow.
    """
    event_type: EventType | None = None
    severity = 0.0

    if sample.brake_decel_ms2 >= 4.0:
        event_type = "hard_braking"
        severity = (sample.brake_decel_ms2 - 4.0) / 5.0 + 0.4
    elif sample.vert_accel_g >= 0.45:
        event_type = "suspension_shock"
        severity = (sample.vert_accel_g - 0.45) / 0.6 + 0.4
    elif sample.wheel_slip_ratio >= 0.18:
        event_type = "wheel_slip"
        severity = (sample.wheel_slip_ratio - 0.18) / 0.2 + 0.4
    elif sample.speed_kmh <= 12.0:
        event_type = "sustained_slow"
        severity = (12.0 - sample.speed_kmh) / 12.0 + 0.3

    if event_type is None:
        return None

    seg = get_segment(sample.segment_id)
    return EdgeEvent(
        event_id=str(uuid.uuid4()),
        pseudonym=pseudonym,
        route_id=sample.route_id,
        segment_id=sample.segment_id,
        event_type=event_type,
        severity=_clamp01(severity),
        lat=seg.center.lat,  # coarsened to segment centre
        lng=seg.center.lng,
        tick=(sample.tick // _TICK_BUCKET) * _TICK_BUCKET,  # coarsened
        label=_LABELS[event_type],
    )


class PseudonymBroker:
    """Issues per-trip pseudonyms via HMAC under a per-process random salt.

    The salt is generated once per process and never persisted, so pseudonyms
    are not reversible and not stable across process restarts. Combining
    ``vehicle_id`` with ``trip_id`` means the same vehicle rotates its
    pseudonym on every new trip.
    """

    def __init__(self) -> None:
        self._salt: bytes = os.urandom(32)

    def rotate_per_trip(self, vehicle_id: str, trip_id: str) -> str:
        """Return a 12-hex-char pseudonym for this (vehicle, trip)."""
        msg = f"{vehicle_id}|{trip_id}".encode()
        digest = hmac.new(self._salt, msg, hashlib.sha256).hexdigest()
        return digest[:12]
