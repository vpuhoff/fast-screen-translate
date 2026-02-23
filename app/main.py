from __future__ import annotations

import asyncio
import faulthandler
import logging
from pathlib import Path

import uvicorn

from app.capture.dxcam_service import DxcamService
from app.config import Settings, project_root
from app.hotkey.global_hotkey import GlobalHotkey
from app.ocr.paddle_service import PaddleOcrService
from app.orchestrator import AppOrchestrator
from app.render.overlay_renderer import OverlayRenderer
from app.server.broadcast import BroadcastHub
from app.server.web_app import create_web_app
from app.translate.gemini_service import GeminiTranslationService
from app.ui.progress_overlay import ProgressOverlayController

_FAULT_HANDLER_STREAM = None


def configure_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    runtime_log = log_dir / "runtime.log"

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)

    file_handler = logging.FileHandler(runtime_log, encoding="utf-8")
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)


def enable_faulthandler(log_dir: Path) -> None:
    global _FAULT_HANDLER_STREAM
    log_dir.mkdir(parents=True, exist_ok=True)
    crash_log = log_dir / "crash.log"
    _FAULT_HANDLER_STREAM = open(crash_log, "a", encoding="utf-8")
    faulthandler.enable(_FAULT_HANDLER_STREAM, all_threads=True)


async def run_server(settings: Settings, hub: BroadcastHub) -> None:
    app = create_web_app(project_root() / "web", hub)
    server = uvicorn.Server(
        uvicorn.Config(
            app=app,
            host=settings.host,
            port=settings.port,
            log_level="info",
        )
    )
    await server.serve()


async def async_main() -> None:
    settings = Settings()  # pyright: ignore[reportCallIssue]
    overlay = ProgressOverlayController()
    overlay.start()

    hub = BroadcastHub()
    capture = DxcamService()
    ocr = PaddleOcrService(settings)
    translator = GeminiTranslationService(settings)
    renderer = OverlayRenderer(settings)
    orchestrator = AppOrchestrator(capture, ocr, translator, renderer, hub, overlay, settings)

    server_task = asyncio.create_task(run_server(settings, hub))

    loop = asyncio.get_running_loop()

    def on_hotkey() -> None:
        loop.call_soon_threadsafe(lambda: asyncio.create_task(orchestrator.process_once()))

    hotkey = GlobalHotkey(settings.hotkey, on_hotkey)
    hotkey.register()
    logging.getLogger(__name__).info("Hotkey registered: %s", settings.hotkey)
    logging.getLogger(__name__).info("Web client URL: http://%s:%s", settings.host, settings.port)

    try:
        await server_task
    finally:
        hotkey.unregister()
        overlay.stop()


def main() -> None:
    logs_dir = project_root() / "logs"
    configure_logging(logs_dir)
    enable_faulthandler(logs_dir)
    logging.getLogger(__name__).info("File logging enabled: %s", logs_dir / "runtime.log")
    logging.getLogger(__name__).info("Crash dump enabled: %s", logs_dir / "crash.log")
    asyncio.run(async_main())


if __name__ == "__main__":
    main()

