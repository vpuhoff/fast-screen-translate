# Fast Screen Translate

Десктоп-приложение для Windows: по горячей клавише делает скриншот, распознает текст через GPU OCR, переводит батчем (Gemini или DeepL) и транслирует результат в браузер по WebSocket.

## Возможности MVP

- Захват кадра через `DXcam`.
- OCR через `PaddleOCR` + `paddlepaddle-gpu`.
- Один батч-запрос перевода через Gemini JSON mode или DeepL API.
- Отрисовка перевода поверх оригинала: черная плашка + адаптивный размер шрифта.
- Прозрачный `PyQt6` индикатор прогресса (topmost, click-through).
- Локальный `FastAPI` сервер и WebSocket-трансляция кадра в LAN.

## Быстрый старт

1. Создайте окружение Python 3.10+.
2. Установите зависимости:
   ```bash
   pip install -r requirements.txt
   ```
3. Создайте `.env` из `.env.example` и выберите провайдер перевода:
   - `TRANSLATION_PROVIDER=gemini` и `GEMINI_API_KEY=...`
   - или `TRANSLATION_PROVIDER=deepl` и `DEEPL_API_KEY=...`
4. Запустите:
   ```bash
   python -m app.main
   ```
5. Откройте браузер на устройстве в локальной сети: `http://<IP_хоста>:8000`.

## Горячая клавиша

По умолчанию используется `Ctrl+Shift+T` (`HOTKEY` в `.env`).

## Конфигурация

Ключевые параметры:

- `TRANSLATION_PROVIDER` — `gemini` или `deepl`.
- `GEMINI_API_KEY` — API ключ Gemini (если выбран Gemini).
- `DEEPL_API_KEY` — API ключ DeepL (если выбран DeepL).
- `DEEPL_API_URL` — endpoint DeepL (`https://api-free.deepl.com/v2/translate` для Free).
- `HOST`/`PORT` — адрес локального сервера.
- `OCR_LANGUAGE` — язык OCR модели.
- `SOURCE_LANGUAGE` и `TARGET_LANGUAGE` — направление перевода.
- `GEMINI_MODEL` — модель Gemini (по умолчанию `gemini-2.5-flash`).

## Производительность и ограничения

- OCR и рендер выполняются в фоне (`asyncio.to_thread`), чтобы не блокировать основной цикл.
- Обрабатывается только один pipeline одновременно (новые триггеры игнорируются, пока идет обработка).
- Для 4K кадров есть downscale перед OCR с обратным масштабированием bbox.
- На Windows для hotkey может потребоваться запуск от имени администратора в зависимости от окружения.

## Структура

- `app/main.py` — запуск приложения.
- `app/orchestrator.py` — координатор этапов pipeline.
- `app/server/` — FastAPI и WebSocket.
- `app/ui/progress_overlay.py` — оверлей индикатора.
- `web/index.html` — веб-клиент.

