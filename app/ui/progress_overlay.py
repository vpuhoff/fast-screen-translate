from __future__ import annotations

import ctypes
import multiprocessing
import queue

from PyQt6.QtCore import QPoint, QRect, QTimer, Qt
from PyQt6.QtGui import QPainter, QPen
from PyQt6.QtWidgets import QApplication, QWidget


class SpinnerWindow(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.resize(84, 84)
        self._move_to_bottom_right()
        self._enable_click_through()

    def _enable_click_through(self) -> None:
        hwnd = int(self.winId())
        g_wl_exstyle = -20
        ws_ex_layered = 0x00080000
        ws_ex_transparent = 0x00000020
        user32 = ctypes.windll.user32
        style = user32.GetWindowLongW(hwnd, g_wl_exstyle)
        user32.SetWindowLongW(hwnd, g_wl_exstyle, style | ws_ex_layered | ws_ex_transparent)

    def _move_to_bottom_right(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geo: QRect = screen.availableGeometry()
        margin = 24
        x = geo.right() - self.width() - margin
        y = geo.bottom() - self.height() - margin
        self.move(QPoint(x, y))

    def start(self) -> None:
        self._move_to_bottom_right()
        self.show()
        self._timer.start(16)

    def stop(self) -> None:
        self._timer.stop()
        self.hide()

    def _tick(self) -> None:
        self._angle = (self._angle + 9) % 360
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(Qt.GlobalColor.white, 6)
        painter.setPen(pen)
        rect = self.rect().adjusted(10, 10, -10, -10)
        span = 110 * 16
        painter.drawArc(rect, -self._angle * 16, span)
        painter.end()


def _overlay_process_main(commands: multiprocessing.Queue[str], started: multiprocessing.Event) -> None:
    app = QApplication([])
    window = SpinnerWindow()

    def process_commands() -> None:
        while True:
            try:
                command = commands.get_nowait()
            except queue.Empty:
                break
            if command == "show":
                window.start()
            elif command == "hide":
                window.stop()
            elif command == "quit":
                window.close()
                app.quit()

    ticker = QTimer()
    ticker.timeout.connect(process_commands)
    ticker.start(15)
    started.set()
    app.exec()


class ProgressOverlayController:
    def __init__(self) -> None:
        ctx = multiprocessing.get_context("spawn")
        self._commands: multiprocessing.Queue[str] = ctx.Queue()
        self._started = ctx.Event()
        self._process = ctx.Process(
            target=_overlay_process_main,
            args=(self._commands, self._started),
            daemon=True,
        )
        self._alive = False

    def start(self) -> None:
        if self._alive:
            return
        self._process.start()
        self._started.wait(timeout=3)
        self._alive = True

    def show(self) -> None:
        if self._alive:
            self._commands.put("show")

    def hide(self) -> None:
        if self._alive:
            self._commands.put("hide")

    def stop(self) -> None:
        if self._alive:
            self._commands.put("quit")
            self._process.join(timeout=2)
            if self._process.is_alive():
                self._process.terminate()
            self._alive = False

