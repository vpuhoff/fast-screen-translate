from __future__ import annotations

from collections.abc import Callable

import keyboard


class GlobalHotkey:
    def __init__(self, hotkey: str, callback: Callable[[], None]) -> None:
        self._hotkey = hotkey
        self._callback = callback
        self._registered = False

    def register(self) -> None:
        if self._registered:
            return
        keyboard.add_hotkey(self._hotkey, self._callback, suppress=False, trigger_on_release=False)
        self._registered = True

    def unregister(self) -> None:
        if not self._registered:
            return
        keyboard.unhook_all_hotkeys()
        self._registered = False

