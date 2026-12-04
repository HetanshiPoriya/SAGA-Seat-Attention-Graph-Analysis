"""A camera that survives being unplugged (spec §19 P8 "edge offline buffer", §14 risk register).

`cv2.VideoCapture.read()` returning False means two completely different things: a video file has
ended, or a live camera hiccupped. The original loop treated both as "stop", so a USB camera that
dropped a single frame ended the exam session.

For a live source this retries, then reopens the device, and only gives up after `max_gap_s` of
continuous failure — a disconnected camera should degrade into a visible coverage gap, which the
risk layer already models, rather than a silent exit. Dropouts are counted so the dashboard can
show the camera's health instead of pretending everything is fine.
"""
from __future__ import annotations

import time

import cv2

from edge.ingest.sources import open_source


class FrameSource:
    def __init__(self, src: str, max_gap_s: float = 30.0, reopen_after_s: float = 1.5,
                 retry_sleep_s: float = 0.05):
        self.src = src
        self.live = src.isdigit() or "://" in src      # webcam index or a stream URL
        self.max_gap_s, self.reopen_after_s, self.retry_sleep_s = max_gap_s, reopen_after_s, retry_sleep_s
        self.cap = open_source(src)
        self.dropouts = 0            # how many times frames stopped arriving
        self.reopens = 0
        self.lost_s = 0.0            # total seconds with no frames
        self.in_dropout = False
        self.last_ok = time.perf_counter()

    def get(self, name: str, default=0.0):
        try:
            return self.cap.get(name)
        except Exception:            # noqa: BLE001 — property not supported by this backend
            return default

    def read(self):
        """(ok, frame). ok=False means the source is finished — a file ended, or a live camera has
        been gone for max_gap_s."""
        ok, frame = self.cap.read()
        if ok:
            if self.in_dropout:
                gap = time.perf_counter() - self.last_ok
                self.lost_s += gap
                self.in_dropout = False
                print(f"camera: frames resumed after {gap:.1f}s")
            self.last_ok = time.perf_counter()
            return True, frame
        if not self.live:
            return False, None       # a file that stops is simply over

        if not self.in_dropout:
            self.dropouts += 1
            self.in_dropout = True
            print("camera: no frame — retrying (seats will show a coverage gap)")
        start = time.perf_counter()
        while time.perf_counter() - self.last_ok < self.max_gap_s:
            time.sleep(self.retry_sleep_s)
            if time.perf_counter() - start > self.reopen_after_s:
                self._reopen()
                start = time.perf_counter()
            ok, frame = self.cap.read()
            if ok:
                gap = time.perf_counter() - self.last_ok
                self.lost_s += gap
                self.in_dropout = False
                self.last_ok = time.perf_counter()
                print(f"camera: frames resumed after {gap:.1f}s ({self.dropouts} dropout(s) so far)")
                return True, frame
        print(f"camera: gone for more than {self.max_gap_s:.0f}s — stopping")
        return False, None

    def _reopen(self) -> None:
        self.reopens += 1
        print(f"camera: reopening {self.src} (attempt {self.reopens})")
        try:
            self.cap.release()
        except Exception:            # noqa: BLE001 — already dead; reopening is what matters
            pass
        try:
            self.cap = open_source(self.src)
        except SystemExit:           # open_source exits on failure; keep trying until max_gap_s
            pass

    @property
    def health(self) -> dict:
        return {"dropouts": self.dropouts, "reopens": self.reopens, "lost_s": round(self.lost_s, 1)}

    def release(self) -> None:
        self.cap.release()
