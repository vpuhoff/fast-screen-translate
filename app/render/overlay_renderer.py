from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.config import Settings
from app.models import OcrPhrase, TranslationItem


class OverlayRenderer:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @staticmethod
    def _bbox_rect(bbox: list[tuple[int, int]]) -> tuple[int, int, int, int]:
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        return min(xs), min(ys), max(xs), max(ys)

    @staticmethod
    def _wrap_text_by_words(text: str, rect_w: int, font: ImageFont.FreeTypeFont) -> list[str]:
        words = [w for w in text.split() if w]
        if not words:
            return [text]

        lines: list[str] = []
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            if int(font.getlength(candidate)) <= rect_w:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
        return lines

    @staticmethod
    def _fit_text(
        draw: ImageDraw.ImageDraw,
        text: str,
        rect_w: int,
        rect_h: int,
        font_path: str,
        min_size: int,
        max_size: int,
    ) -> tuple[ImageFont.FreeTypeFont, list[str], tuple[int, int]]:
        best_font = ImageFont.truetype(font_path, min_size)
        best_lines = [text]
        best_size = draw.multiline_textbbox((0, 0), text, font=best_font, align="center")
        best_wh = (best_size[2] - best_size[0], best_size[3] - best_size[1])

        low, high = min_size, max_size
        while low <= high:
            mid = (low + high) // 2
            font = ImageFont.truetype(font_path, mid)
            lines = OverlayRenderer._wrap_text_by_words(text=text, rect_w=rect_w, font=font)
            sample = "\n".join(lines)
            bbox = draw.multiline_textbbox((0, 0), sample, font=font, align="center", spacing=2)
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]

            if width <= rect_w and height <= rect_h:
                best_font = font
                best_lines = lines
                best_wh = (width, height)
                low = mid + 1
            else:
                high = mid - 1
        return best_font, best_lines, best_wh

    def _crop_for_client(self, image: Image.Image) -> Image.Image:
        if not self._settings.client_crop_widescreen:
            return image

        width, height = image.size
        if width <= 0 or height <= 0:
            return image

        target_ratio = self._settings.client_target_aspect_ratio
        if target_ratio <= 0:
            return image

        current_ratio = width / float(height)
        # Режем только слишком широкие кадры, сохраняя центральную часть.
        if current_ratio <= target_ratio:
            return image

        target_width = int(height * target_ratio)
        if target_width <= 0 or target_width >= width:
            return image

        left = (width - target_width) // 2
        right = left + target_width
        return image.crop((left, 0, right, height))

    def render(self, frame: np.ndarray, phrases: list[OcrPhrase], translations: list[TranslationItem]) -> bytes:
        id_to_translation = {item.id: item.translated_text for item in translations}
        rgb_frame = Image.fromarray(frame[..., :3])
        draw = ImageDraw.Draw(rgb_frame)

        for phrase in phrases:
            text = id_to_translation.get(phrase.id)
            if not text:
                continue

            left, top, right, bottom = self._bbox_rect(phrase.bbox)
            rect_w = max(1, right - left)
            rect_h = max(1, bottom - top)
            draw.rectangle((left, top, right, bottom), fill=self._settings.fill_color_rgb)

            font, lines, (text_w, text_h) = self._fit_text(
                draw=draw,
                text=text,
                rect_w=rect_w,
                rect_h=rect_h,
                font_path=self._settings.font_path,
                min_size=self._settings.min_font_size,
                max_size=self._settings.max_font_size,
            )
            sample = "\n".join(lines)
            text_x = left + (rect_w - text_w) // 2
            text_y = top + (rect_h - text_h) // 2
            draw.multiline_text((text_x, text_y), sample, fill=self._settings.text_color_rgb, font=font, align="center", spacing=2)

        output_image = self._crop_for_client(rgb_frame)
        out = BytesIO()
        output_image.save(out, format="JPEG", quality=self._settings.jpeg_quality)
        return out.getvalue()

