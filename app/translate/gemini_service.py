from __future__ import annotations

import asyncio
import json
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app.config import Settings
from app.models import OcrPhrase, TranslationItem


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
        self._ensure_client()
        prompt = self._build_prompt(phrases)

        config = self._types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
            max_output_tokens=4096,
        )
        response = self._client.models.generate_content(
            model=self._settings.gemini_model,
            contents=prompt,
            config=config,
        )
        if not response.text:
            raise RuntimeError("Gemini вернул пустой ответ.")

        parsed = TranslationResponseModel.model_validate_json(response.text)
        return [TranslationItem(id=item.id, translated_text=item.translated_text) for item in parsed.translations]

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
        raise RuntimeError(f"Не удалось получить валидный перевод от Gemini: {errors[-1]}") from errors[-1]

