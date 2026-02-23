from __future__ import annotations

from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    host: str = "0.0.0.0"
    port: int = 8000
    hotkey: str = "ctrl+shift+t"

    # OCR
    ocr_language: str = "en"
    ocr_confidence_threshold: float = 0.45
    ocr_max_dimension: int = 1920
    use_gpu: bool = True
    paddle_dll_path: str = Field(default="", alias="PADDLE_DLL_PATH")
    ocr_merge_adjacent: bool = True
    ocr_merge_gap_px: int = 8

    # Translation
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = "gemini-2.5-flash"
    source_language: str = "auto"
    target_language: str = "ru"
    translate_timeout_sec: float = 25.0
    translate_retries: int = 2
    translate_min_words: int = 2

    # Rendering
    font_path: str = "C:/Windows/Fonts/arial.ttf"
    min_font_size: int = 10
    max_font_size: int = 48
    text_color_rgb: tuple[int, int, int] = (255, 255, 255)
    fill_color_rgb: tuple[int, int, int] = (0, 0, 0)

    # WebSocket payload
    jpeg_quality: int = 88
    client_crop_widescreen: bool = True
    client_target_aspect_ratio: float = 16.0 / 9.0

    @model_validator(mode="after")
    def validate_required(self) -> "Settings":
        if not self.gemini_api_key.strip():
            raise ValueError("GEMINI_API_KEY не задан. Укажите его в .env или окружении.")
        return self


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent

