from __future__ import annotations

import asyncio
import base64
import logging
import re
import time

from app.capture.dxcam_service import DxcamService
from app.config import Settings
from app.models import OcrPhrase, TranslationItem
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
        settings: Settings,
    ) -> None:
        self._capture = capture
        self._ocr = ocr
        self._translator = translator
        self._renderer = renderer
        self._hub = hub
        self._overlay = overlay
        self._settings = settings
        self._busy = asyncio.Lock()

    @staticmethod
    def _rect_from_bbox(bbox: list[tuple[int, int]]) -> tuple[int, int, int, int]:
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        return min(xs), min(ys), max(xs), max(ys)

    @staticmethod
    def _is_near(r1: tuple[int, int, int, int], r2: tuple[int, int, int, int], gap: int) -> bool:
        l1, t1, r1x, b1 = r1
        l2, t2, r2x, b2 = r2
        dx = max(0, max(l1, l2) - min(r1x, r2x))
        dy = max(0, max(t1, t2) - min(b1, b2))
        return dx <= gap and dy <= gap

    def _merge_adjacent_phrases(self, phrases: list[OcrPhrase]) -> list[OcrPhrase]:
        if not self._settings.ocr_merge_adjacent or len(phrases) < 2:
            return phrases

        gap = max(0, self._settings.ocr_merge_gap_px)
        rects = [self._rect_from_bbox(p.bbox) for p in phrases]
        visited = [False] * len(phrases)
        merged: list[OcrPhrase] = []

        for i in range(len(phrases)):
            if visited[i]:
                continue
            stack = [i]
            group: list[int] = []
            visited[i] = True
            while stack:
                cur = stack.pop()
                group.append(cur)
                for j in range(len(phrases)):
                    if visited[j]:
                        continue
                    if self._is_near(rects[cur], rects[j], gap):
                        visited[j] = True
                        stack.append(j)

            if len(group) == 1:
                merged.append(phrases[group[0]])
                continue

            group_phrases = [phrases[idx] for idx in group]
            group_rects = [rects[idx] for idx in group]
            sorted_phrases = sorted(
                group_phrases,
                key=lambda p: (self._rect_from_bbox(p.bbox)[1], self._rect_from_bbox(p.bbox)[0]),
            )
            text = " ".join(p.text for p in sorted_phrases if p.text.strip())

            top = min(r[1] for r in group_rects)
            bottom = max(r[3] for r in group_rects)
            widest = max(group_rects, key=lambda r: r[2] - r[0])
            left, right = widest[0], widest[2]
            merged.append(
                OcrPhrase(
                    id=0,
                    text=text,
                    bbox=[(left, top), (right, top), (right, bottom), (left, bottom)],
                    confidence=min(p.confidence for p in group_phrases),
                )
            )

        for idx, phrase in enumerate(merged, start=1):
            phrase.id = idx
        return merged

    @staticmethod
    def _ensure_translation_coverage(
        phrases: list[OcrPhrase], translations: list[TranslationItem]
    ) -> list[TranslationItem]:
        by_id = {item.id: item for item in translations}
        completed: list[TranslationItem] = []
        for phrase in phrases:
            item = by_id.get(phrase.id)
            if item and item.translated_text.strip():
                completed.append(item)
            else:
                completed.append(TranslationItem(id=phrase.id, translated_text=phrase.text))
        return completed

    @staticmethod
    def _word_count(text: str) -> int:
        return len(re.findall(r"\S+", text or ""))

    def _filter_phrases_for_translation(self, phrases: list[OcrPhrase]) -> list[OcrPhrase]:
        min_words = max(1, self._settings.translate_min_words)
        if min_words <= 1:
            return phrases
        return [phrase for phrase in phrases if self._word_count(phrase.text) >= min_words]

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
                before_merge = len(phrases)
                phrases = self._merge_adjacent_phrases(phrases)
                eligible_phrases = self._filter_phrases_for_translation(phrases)
                ocr_ms = (time.perf_counter() - ocr_start) * 1000
                logger.info(
                    "Step ocr: done (%.1fms), phrases=%d (merged from %d), eligible=%d",
                    ocr_ms,
                    len(phrases),
                    before_merge,
                    len(eligible_phrases),
                )

                if not phrases:
                    logger.info("No text detected; pipeline finished.")
                    self._overlay.hide()
                    return

                if not eligible_phrases:
                    logger.info("No phrases passed min words threshold; sending frame without overlays.")
                    render_start = time.perf_counter()
                    rendered = await asyncio.to_thread(self._renderer.render, frame, [], [])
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
                        "Pipeline complete total=%.1fms capture=%.1fms ocr=%.1fms render=%.1fms send=%.1fms",
                        total_ms,
                        capture_ms,
                        ocr_ms,
                        render_ms,
                        send_ms,
                    )
                    return

                translate_start = time.perf_counter()
                logger.info("Step translate: begin")
                translations = await self._translator.translate_batch(eligible_phrases)
                translations = self._ensure_translation_coverage(eligible_phrases, translations)
                translate_ms = (time.perf_counter() - translate_start) * 1000
                logger.info(
                    "Step translate: done (%.1fms), items=%d (coverage=%d)",
                    translate_ms,
                    len(translations),
                    len(eligible_phrases),
                )

                render_start = time.perf_counter()
                logger.info("Step render: begin")
                rendered = await asyncio.to_thread(self._renderer.render, frame, eligible_phrases, translations)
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

