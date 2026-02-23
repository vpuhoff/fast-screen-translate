from __future__ import annotations

import asyncio
from collections.abc import Iterable

from fastapi import WebSocket


class BroadcastHub:
    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self._last_payload: dict | None = None

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._clients.add(websocket)
            payload = self._last_payload
        if payload:
            await websocket.send_json(payload)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(websocket)

    async def broadcast(self, payload: dict) -> None:
        async with self._lock:
            self._last_payload = payload
            clients = list(self._clients)
        if not clients:
            return
        await asyncio.gather(*(self._safe_send(client, payload) for client in clients))

    async def _safe_send(self, websocket: WebSocket, payload: dict) -> None:
        try:
            await websocket.send_json(payload)
        except Exception:
            await self.disconnect(websocket)

    async def clients(self) -> Iterable[WebSocket]:
        async with self._lock:
            return tuple(self._clients)

