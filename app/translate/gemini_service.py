from __future__ import annotations

import asyncio
import json
import logging
from urllib import error as urlerror
from urllib import request
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app.config import Settings
from app.models import OcrPhrase, TranslationItem

logger = logging.getLogger(__name__)


class TranslationResultModel(BaseModel):
    id: int
    translated_text: str = Field(min_length=1)


class TranslationResponseModel(BaseModel):
    translations: list[TranslationResultModel]


class GeminiTranslationService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: Any | None = None
        self._types: Any | None = None

    def _ensure_client(self) -> None:
        if self._client is not None:
            return

        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=self._settings.gemini_api_key)
        self._types = types

    def _build_prompt(self, phrases: list[OcrPhrase]) -> str:
        payload = {
            "source_language": self._settings.source_language,
            "target_language": self._settings.target_language,
            "phrases": [{"id": p.id, "text": p.text} for p in phrases],
        }
        return (
            "Translate each phrase preserving the same id. "
            "Return JSON only using this schema: "
            '{"translations":[{"id":1,"translated_text":"..."}]}. '
            "Do not merge or split ids.\n\n"
            f"Input JSON:\n{json.dumps(payload, ensure_ascii=False)}"
        )

    def _translate_sync(self, phrases: list[OcrPhrase]) -> list[TranslationItem]:
        if self._settings.translation_provider == "deepl":
            return self._translate_with_deepl_sync(phrases)
        self._ensure_client()
        prompt = self._build_prompt(phrases)
        logger.info("Gemini translate: requested model=%s phrases=%d", self._settings.gemini_model, len(phrases))

        config = self._types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
            max_output_tokens=4096,
        )
        candidate_models = [self._settings.gemini_model, "gemini-2.5-flash", "gemini-2.5-flash-lite"]
        # Убираем дубли, сохраняя порядок.
        candidate_models = list(dict.fromkeys(candidate_models))

        last_error: Exception | None = None
        response = None
        for model_name in candidate_models:
            try:
                response = self._client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                if model_name != self._settings.gemini_model:
                    logger.warning("Gemini model fallback: %s -> %s", self._settings.gemini_model, model_name)
                break
            except Exception as exc:
                last_error = exc
                if "NOT_FOUND" in str(exc) or "not found" in str(exc).lower():
                    logger.warning("Gemini model unavailable: %s", model_name)
                    continue
                raise

        if response is None:
            raise RuntimeError(f"Не удалось вызвать Gemini models: {last_error}") from last_error
        if not response.text:
            raise RuntimeError("Gemini вернул пустой ответ.")

        parsed = TranslationResponseModel.model_validate_json(response.text)
        return [TranslationItem(id=item.id, translated_text=item.translated_text) for item in parsed.translations]

    def _normalize_deepl_lang(self, lang: str) -> str:
        code = (lang or "").strip()
        if not code:
            return ""
        if code.lower() == "auto":
            return ""
        return code.replace("_", "-").upper()

    def _translate_with_deepl_sync(self, phrases: list[OcrPhrase]) -> list[TranslationItem]:
        logger.info("DeepL translate: phrases=%d", len(phrases))
        payload: dict[str, Any] = {
            "text": [p.text for p in phrases],
            "target_lang": self._normalize_deepl_lang(self._settings.target_language),
        }
        source_lang = self._normalize_deepl_lang(self._settings.source_language)
        if source_lang:
            payload["source_lang"] = source_lang

        req = request.Request(
            self._settings.deepl_api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"DeepL-Auth-Key {self._settings.deepl_api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self._settings.translate_timeout_sec) as resp:
                body = resp.read().decode("utf-8")
        except urlerror.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"DeepL HTTP {exc.code}: {detail}") from exc
        except urlerror.URLError as exc:
            raise RuntimeError(f"DeepL connection error: {exc}") from exc

        data = json.loads(body)
        items = data.get("translations", [])
        if len(items) != len(phrases):
            logger.warning("DeepL response size mismatch: got=%d expected=%d", len(items), len(phrases))

        out: list[TranslationItem] = []
        for phrase, item in zip(phrases, items):
            translated_text = str(item.get("text", "")).strip()
            if not translated_text:
                translated_text = phrase.text
            out.append(TranslationItem(id=phrase.id, translated_text=translated_text))
        return out

    async def translate_batch(self, phrases: list[OcrPhrase]) -> list[TranslationItem]:
        if not phrases:
            return []

        errors: list[Exception] = []
        for _ in range(self._settings.translate_retries + 1):
            try:
                return await asyncio.wait_for(
                    asyncio.to_thread(self._translate_sync, phrases),
                    timeout=self._settings.translate_timeout_sec,
                )
            except (ValidationError, json.JSONDecodeError, RuntimeError, asyncio.TimeoutError) as exc:
                errors.append(exc)
        raise RuntimeError(f"Не удалось получить валидный перевод ({self._settings.translation_provider}): {errors[-1]}") from errors[-1]

