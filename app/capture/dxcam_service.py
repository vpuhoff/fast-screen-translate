from __future__ import annotations

from typing import Any

import numpy as np


class DxcamService:
    def __init__(self) -> None:
        self._camera: Any | None = None

    def _ensure_camera(self) -> None:
        if self._camera is None:
            import dxcam

            self._camera = dxcam.create()

    def capture_frame(self) -> np.ndarray:
        self._ensure_camera()
        frame = self._camera.grab()
        if frame is None:
            raise RuntimeError("DXcam вернул пустой кадр.")
        return frame

