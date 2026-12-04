"""Low-light enhancement for the perception stage (spec §19 P8 "CLAHE").

Exam halls are not photographic studios: late-afternoon rooms, one window, a projector screen on.
When the image gets dark the pose model loses small and distant students first, which silently
removes them from monitoring — a seat with no detections looks exactly like an empty seat.

CLAHE (contrast-limited adaptive histogram equalisation) on the lightness channel lifts local
contrast without the blown-out look of global equalisation. It costs a few milliseconds, so the
`auto` mode measures brightness every few frames and only pays when the room is actually dim —
applying it to a well-lit frame amplifies sensor noise for nothing.
"""
from __future__ import annotations

import cv2
import numpy as np

DARK_V = 95.0          # mean lightness (0-255) below which a frame counts as dim
CHECK_EVERY = 15       # frames between brightness checks in auto mode


class Enhancer:
    """mode: 'off' | 'on' | 'auto'."""

    def __init__(self, mode: str = "off", clip_limit: float = 2.5, tile: int = 8,
                 dark_v: float = DARK_V, check_every: int = CHECK_EVERY):
        self.mode, self.dark_v, self.check_every = mode, dark_v, check_every
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
        self.n = 0
        self.active = mode == "on"
        self.last_v = float("nan")
        self.frames_enhanced = 0

    def brightness(self, frame: np.ndarray) -> float:
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        return float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        if self.mode == "off":
            return frame
        if self.mode == "auto":
            if self.n % self.check_every == 0:
                self.last_v = self.brightness(frame)
                # hysteresis: switch on below the threshold, off only once clearly brighter
                self.active = self.last_v < (self.dark_v * 1.15 if self.active else self.dark_v)
            self.n += 1
            if not self.active:
                return frame
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        self.frames_enhanced += 1
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    @property
    def status(self) -> str:
        if self.mode == "off":
            return ""
        if self.mode == "on":
            return "enhanced"
        return f"enhance {'on' if self.active else 'off'} (light {self.last_v:.0f})" \
            if self.last_v == self.last_v else "enhance auto"
