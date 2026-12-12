import threading
import time
import unittest

from backend.camera import LatestFrameCamera


class FakeCapture:
    """Delivers queued frames; blocks when empty, fails after ``end``."""

    def __init__(self, frames=(), end=False):
        self.frames, self.end = list(frames), end
        self.more = threading.Condition()
        self.released = False

    def add(self, frame):
        with self.more:
            self.frames.append(frame)
            self.more.notify()

    def read(self):
        with self.more:
            self.more.wait_for(lambda: self.frames or self.end, 1.0)
            return (True, self.frames.pop(0)) if self.frames else (False, None)

    def release(self):
        self.released = True


class LatestFrameCameraTests(unittest.TestCase):
    def test_old_frames_are_skipped(self):
        capture = FakeCapture([1, 2, 3, 4])
        camera = LatestFrameCamera(capture)
        time.sleep(.1)  # slow processing while four frames arrive
        self.assertEqual(camera.read(), (True, 4))
        capture.add(5)
        self.assertEqual(camera.read(), (True, 5))
        camera.release()
        self.assertTrue(capture.released)

    def test_stalled_camera_fails_instead_of_repeating_a_frame(self):
        camera = LatestFrameCamera(FakeCapture([1]))
        self.assertEqual(camera.read(), (True, 1))
        self.assertEqual(camera.read(timeout=.05), (False, None))
        camera.release()

    def test_disconnected_camera_fails_quickly(self):
        camera = LatestFrameCamera(FakeCapture([], end=True))
        started = time.monotonic()
        self.assertEqual(camera.read(), (False, None))
        self.assertLess(time.monotonic() - started, 1)
        camera.release()


if __name__ == "__main__":
    unittest.main()
