"""Prioritized corrective feedback with hold-time + optional TTS. SRS F-06."""

import threading
import time


class FeedbackEngine:
    """Picks the highest-priority violation, holds it for >= display_min_seconds
    (FR-03.4), and optionally speaks via pyttsx3 (FR-06.3)."""

    def __init__(self, cfg: dict):
        f = cfg["feedback"]
        self.priorities = f["priorities"]
        self.messages = f["messages"]
        self.hold_seconds = float(f["display_min_seconds"])
        self.audio_enabled = bool(f["audio_enabled"])

        self._current_msg = ""
        self._current_code = ""
        self._current_severity = "good"
        self._current_set_at = 0.0
        self._last_spoken = ""
        self._tts = None
        if self.audio_enabled:
            self._init_tts()

    def _init_tts(self) -> None:
        try:
            import pyttsx3
            self._tts = pyttsx3.init()
        except Exception:
            self._tts = None

    def set_audio(self, enabled: bool) -> None:
        self.audio_enabled = enabled
        if enabled and self._tts is None:
            self._init_tts()

    def _speak(self, msg: str) -> None:
        if not self.audio_enabled or self._tts is None or msg == self._last_spoken:
            return
        self._last_spoken = msg
        threading.Thread(target=self._tts_say, args=(msg,), daemon=True).start()

    def _tts_say(self, msg: str) -> None:
        try:
            self._tts.say(msg)
            self._tts.runAndWait()
        except Exception:
            pass

    def update(self, violations):
        """Returns (message, severity) where severity in {good, warn, bad}."""
        now = time.monotonic()

        if violations:
            top = min(violations, key=lambda v: self.priorities.get(v.code, 99))
            new_msg = self.messages.get(top.message_key, top.code)
            new_priority = self.priorities.get(top.code, 99)
            current_priority = self.priorities.get(self._current_code, 99)
            held_long_enough = (now - self._current_set_at) >= self.hold_seconds

            if held_long_enough or new_priority < current_priority:
                self._current_msg = new_msg
                self._current_code = top.code
                self._current_severity = top.severity
                self._current_set_at = now
                self._speak(new_msg)
        else:
            if (now - self._current_set_at) >= self.hold_seconds:
                self._current_msg = self.messages["good_form"]
                self._current_code = "good_form"
                self._current_severity = "good"
                self._current_set_at = now

        return self._current_msg, self._current_severity

    def reset(self) -> None:
        self._current_msg = ""
        self._current_code = ""
        self._current_severity = "good"
        self._current_set_at = 0.0
        self._last_spoken = ""
