"""FastAPI server: static network endpoint + the live WebSocket snapshot feed.

The WebSocket contract is the only seam between this engine and the Next.js
frontend. A single global :class:`Simulation` is advanced by one background
ticker; every connected client receives the same broadcast snapshots, and client
commands are serialised behind an ``asyncio.Lock``.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .network import network_json
from .simulation import Simulation

_MIN_INTERVAL = 0.15
_MAX_INTERVAL = 2.0


class Hub:
    """Owns the simulation, the connected clients and the command lock."""

    def __init__(self) -> None:
        self.sim = Simulation(seed=7)
        self.sim.seed_default_hazards()  # cold start: placed but not yet confirmed
        self.clients: set[WebSocket] = set()
        self.lock = asyncio.Lock()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.clients.add(ws)
        await ws.send_json({"type": "network", "data": network_json()})
        await ws.send_json({"type": "snapshot", "data": self.sim.snapshot()})

    def disconnect(self, ws: WebSocket) -> None:
        self.clients.discard(ws)

    async def broadcast_snapshot(self) -> None:
        snap = self.sim.snapshot()
        message = {"type": "snapshot", "data": snap}
        dead: list[WebSocket] = []
        for ws in list(self.clients):
            try:
                await ws.send_json(message)
            except (RuntimeError, WebSocketDisconnect):
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)

    async def handle_command(self, cmd: dict[str, Any]) -> dict[str, Any]:
        """Apply a client command under the lock. Returns an ack payload."""
        name = cmd.get("cmd")
        async with self.lock:
            try:
                if name == "pause":
                    self.sim.running = False
                elif name == "resume":
                    self.sim.running = True
                elif name == "reset":
                    self.sim.reset(seed=7)
                    self.sim.seed_default_hazards()
                elif name == "speed":
                    self.sim.speed_interval = max(
                        _MIN_INTERVAL, min(_MAX_INTERVAL, float(cmd["value"]))
                    )
                elif name == "ablation":
                    self.sim.set_ablation(bool(cmd["value"]))
                elif name == "noise":
                    self.sim.set_noise(float(cmd["value"]))
                elif name == "add_hazard":
                    self.sim.add_hazard(
                        float(cmd["lat"]), float(cmd["lng"]), str(cmd["kind"]), "judge"
                    )
                elif name == "remove_hazard":
                    self.sim.remove_hazard(str(cmd["id"]))
                elif name == "clear_hazards":
                    self.sim.clear_hazards()
                else:
                    return {"type": "ack", "cmd": name, "ok": False, "error": "unknown command"}
            except (KeyError, ValueError, TypeError) as exc:
                return {"type": "ack", "cmd": name, "ok": False, "error": str(exc)}
        return {"type": "ack", "cmd": name, "ok": True, "error": None}

    async def ticker(self) -> None:
        """Advance the simulation and broadcast on the current interval."""
        while True:
            interval = max(_MIN_INTERVAL, min(_MAX_INTERVAL, self.sim.speed_interval))
            await asyncio.sleep(interval)
            if not self.sim.running:
                continue
            # Always step when running so HTTP /api/snapshot stays live even
            # if WebSocket clients cannot connect (proxy / free-tier quirks).
            async with self.lock:
                self.sim.step()
            if self.clients:
                await self.broadcast_snapshot()


hub = Hub()


@contextlib.asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    task = asyncio.create_task(hub.ticker())
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


app = FastAPI(title="TATA iRA Intelligence Network", lifespan=lifespan)


def _cors_origins() -> list[str]:
    raw = os.environ.get("CORS_ORIGINS", "").strip()
    if raw:
        return [o.strip() for o in raw.split(",") if o.strip()]
    return [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/network")
async def get_network() -> dict[str, Any]:
    """Static route/segment/charger geometry."""
    return network_json()


@app.get("/api/health")
async def get_health() -> dict[str, Any]:
    """Liveness plus the current tick and client count."""
    return {"status": "ok", "tick": hub.sim.tick, "clients": len(hub.clients)}


@app.get("/api/snapshot")
async def get_snapshot() -> dict[str, Any]:
    """HTTP fallback when WebSocket is blocked (e.g. some proxies)."""
    return hub.sim.snapshot()


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await hub.connect(ws)
    try:
        while True:
            cmd = await ws.receive_json()
            ack = await hub.handle_command(cmd)
            await ws.send_json(ack)
            await hub.broadcast_snapshot()  # instant feedback for every client
    except WebSocketDisconnect:
        hub.disconnect(ws)
    except Exception:
        hub.disconnect(ws)
        raise
