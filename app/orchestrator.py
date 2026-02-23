from __future__ import annotations

import asyncio
import base64
import logging
import time

from app.capture.dxcam_service import DxcamService
from app.ocr.paddle_service import PaddleOcrService
from app.render.overlay_renderer import OverlayRenderer
from app.server.broadcast import BroadcastHub
from app.translate.gemini_service import GeminiTranslationService
from app.ui.progress_overlay import ProgressOverlayController

logger = logging.getLogger(__name__)


class AppOrchestrator:
    def __init__(
        self,
        capture: DxcamService,
        ocr: PaddleOcrService,
        translator: GeminiTranslationService,
        renderer: OverlayRenderer,
        hub: BroadcastHub,
        overlay: ProgressOverlayController,
    ) -> None:
        self._capture = capture
        self._ocr = ocr
        self._translator = translator
        self._renderer = renderer
        self._hub = hub
        self._overlay = overlay
        self._busy = asyncio.Lock()

    async def process_once(self) -> None:
        if self._busy.locked():
            logger.info("Pipeline busy; skipping trigger")
            return

        async with self._busy:
            t0 = time.perf_counter()
            logger.info("Pipeline start")
            self._overlay.show()
            try:
                capture_start = time.perf_counter()
                logger.info("Step capture: begin")
                frame = await asyncio.to_thread(self._capture.capture_frame)
                capture_ms = (time.perf_counter() - capture_start) * 1000
                logger.info("Step capture: done (%.1fms)", capture_ms)

                ocr_start = time.perf_counter()
                logger.info("Step ocr: begin")
                phrases = await asyncio.to_thread(self._ocr.extract_phrases, frame)
                ocr_ms = (time.perf_counter() - ocr_start) * 1000
                logger.info("Step ocr: done (%.1fms), phrases=%d", ocr_ms, len(phrases))

                if not phrases:
                    logger.info("No text detected; pipeline finished.")
                    self._overlay.hide()
                    return

                translate_start = time.perf_counter()
                logger.info("Step translate: begin")
                translations = await self._translator.translate_batch(phrases)
                translate_ms = (time.perf_counter() - translate_start) * 1000
                logger.info("Step translate: done (%.1fms), items=%d", translate_ms, len(translations))

                render_start = time.perf_counter()
                logger.info("Step render: begin")
                rendered = await asyncio.to_thread(self._renderer.render, frame, phrases, translations)
                render_ms = (time.perf_counter() - render_start) * 1000
                logger.info("Step render: done (%.1fms), bytes=%d", render_ms, len(rendered))

                send_start = time.perf_counter()
                logger.info("Step send: begin")
                encoded = base64.b64encode(rendered).decode("ascii")
                await self._hub.broadcast({"type": "frame", "image": f"data:image/jpeg;base64,{encoded}"})
                send_ms = (time.perf_counter() - send_start) * 1000
                logger.info("Step send: done (%.1fms)", send_ms)

                total_ms = (time.perf_counter() - t0) * 1000
                logger.info(
                    "Pipeline complete total=%.1fms capture=%.1fms ocr=%.1fms translate=%.1fms render=%.1fms send=%.1fms",
                    total_ms,
                    capture_ms,
                    ocr_ms,
                    translate_ms,
                    render_ms,
                    send_ms,
                )
            except Exception as exc:
                logger.exception("Pipeline failed: %s", exc)
                await self._hub.broadcast({"type": "status", "message": f"Ошибка обработки: {exc}"})
            finally:
                logger.info("Pipeline finalize: hide overlay")
                self._overlay.hide()

