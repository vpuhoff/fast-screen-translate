from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from app.server.broadcast import BroadcastHub


def create_web_app(web_dir: Path, hub: BroadcastHub) -> FastAPI:
    app = FastAPI(title="Fast Screen Translate")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(web_dir / "index.html")

    @app.websocket("/ws")
    async def ws(websocket: WebSocket) -> None:
        await hub.connect(websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            await hub.disconnect(websocket)

    return app

