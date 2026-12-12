"""Always hand out the newest webcam frame.

Webcam drivers queue several frames. When processing is slower than the camera,
reading in the main loop returns old frames and every gesture lags behind the
hand. A background thread drains the queue here; frames nobody had time for are
dropped. If the camera stalls, ``read`` fails instead of repeating a frame, so a
frozen picture can never keep the car moving.
"""

from __future__ import annotations

import threading


class LatestFrameCamera:
    def __init__(self, capture):
        self._capture = capture
        self._condition = threading.Condition()
        self._frame = None
        self._running = True
        self._failed = False
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while self._running:
            try:
                ok, frame = self._capture.read()
            except Exception as exc:  # a driver error ends the stream
                print(f"Camera error: {exc}")
                ok, frame = False, None
            with self._condition:
                if ok:
                    self._frame = frame
                else:
                    self._failed = True
                self._condition.notify_all()
            if not ok:
                return

    def read(self, timeout: float = 3.0):
        """Wait for a frame not returned before. Return ``(ok, frame)``."""
        with self._condition:
            self._condition.wait_for(lambda: self._frame is not None or self._failed, timeout)
            frame, self._frame = self._frame, None
            return frame is not None, frame

    def release(self) -> None:
        self._running = False
        self._thread.join(timeout=2.0)
        if not self._thread.is_alive():
            self._capture.release()
