from __future__ import annotations

import logging
import os
from typing import Any

import cv2
import numpy as np

from app.config import Settings
from app.models import OcrPhrase

logger = logging.getLogger(__name__)


class PaddleOcrService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._ocr: Any | None = None
        self._force_cpu = False

    def _ensure_model(self) -> None:
        if self._ocr is None:
            logger.info("OCR init: start")
            self._configure_windows_dll_path()
            from paddleocr import PaddleOCR

            effective_use_gpu = self._settings.use_gpu and not self._force_cpu
            init_variants: list[dict[str, Any]] = [
                {
                    "use_angle_cls": False,
                    "lang": self._settings.ocr_language,
                    "use_gpu": effective_use_gpu,
                },
                {
                    "use_angle_cls": False,
                    "lang": self._settings.ocr_language,
                    "use_gpu": False,
                },
            ]

            last_error: Exception | None = None
            for kwargs in init_variants:
                try:
                    logger.info("OCR init: trying kwargs=%s", kwargs)
                    self._ocr = PaddleOCR(**kwargs)
                    logger.info("OCR init: success with kwargs=%s", kwargs)
                    return
                except Exception as exc:
                    last_error = exc
                    logger.warning("OCR init failed with kwargs=%s: %s", kwargs, exc)
                    continue
            raise RuntimeError(f"Не удалось инициализировать PaddleOCR: {last_error}") from last_error

    def _configure_windows_dll_path(self) -> None:
        raw_paths = (self._settings.paddle_dll_path or "").strip()
        if not raw_paths:
            return

        for raw in raw_paths.split(os.pathsep):
            dll_dir = self._normalize_windows_path(raw.strip().strip('"'))
            if not dll_dir:
                continue
            if not os.path.isdir(dll_dir):
                logger.warning("PADDLE_DLL_PATH: папка не найдена: %s", dll_dir)
                continue

            try:
                os.add_dll_directory(dll_dir)
            except (AttributeError, OSError):
                pass

            current_path = os.environ.get("PATH", "")
            if dll_dir.lower() not in current_path.lower():
                os.environ["PATH"] = f"{dll_dir}{os.pathsep}{current_path}"
            logger.info("PADDLE_DLL_PATH applied: %s", dll_dir)

    @staticmethod
    def _normalize_windows_path(path: str) -> str:
        """
        Нормализует путь из разных shell-форматов.
        Пример: /c/Program Files/... -> C:/Program Files/...
        """
        if len(path) >= 3 and path[0] == "/" and path[2] == "/":
            drive = path[1]
            if drive.isalpha():
                return f"{drive.upper()}:{path[2:]}"
        return path

    def _resize_for_ocr(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        height, width = frame.shape[:2]
        largest = max(width, height)
        if largest <= self._settings.ocr_max_dimension:
            return frame, 1.0

        scale = self._settings.ocr_max_dimension / float(largest)
        resized = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return resized, scale

    def extract_phrases(self, frame: np.ndarray) -> list[OcrPhrase]:
        logger.info("OCR extract: begin")
        self._ensure_model()
        prepared, scale = self._resize_for_ocr(frame)
        logger.info("OCR extract: prepared frame scale=%.3f shape=%s", scale, prepared.shape)
        try:
            result = self._ocr.ocr(prepared, cls=False)
        except RuntimeError as exc:
            message = str(exc).lower()
            if "cudnn64_8.dll" in message or "dynamic library" in message:
                logger.warning("CUDA/cuDNN недоступны, переключаю OCR на CPU fallback.")
                self._force_cpu = True
                self._ocr = None
                self._ensure_model()
                result = self._ocr.ocr(prepared, cls=False)
            else:
                raise
        lines = result[0] if result else []
        phrases: list[OcrPhrase] = []

        if not lines:
            return phrases

        inv_scale = 1.0 / scale
        for idx, line in enumerate(lines, start=1):
            bbox, text_meta = line
            text, confidence = text_meta
            text = (text or "").strip()
            confidence = float(confidence or 0.0)
            if not text or confidence < self._settings.ocr_confidence_threshold:
                continue

            normalized_bbox = [(int(x * inv_scale), int(y * inv_scale)) for x, y in bbox]
            phrases.append(
                OcrPhrase(
                    id=idx,
                    text=text,
                    bbox=normalized_bbox,
                    confidence=confidence,
                )
            )
        logger.info("OCR extract: done, accepted_phrases=%d", len(phrases))
        return phrases

