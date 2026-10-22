"""
Threaded webcam reader.

Problem: cap.read() BLOCKS until the camera has a new frame. If we read, then
run MediaPipe, then read again, the two waits add up:
    camera wait (~20-40 ms) + MediaPipe (~60 ms) per frame  ->  ~13 FPS

Fix: a background thread keeps reading frames and stores only the newest one.
The main loop grabs whatever is newest, so camera time and MediaPipe time
overlap instead of adding up:
    FPS ~= min(camera FPS, MediaPipe FPS)

We drop old frames on purpose: for live signing, the latest frame matters
more than processing every single frame late.
"""

import threading
import time

import cv2


class ThreadedCamera:
    def __init__(self, index=0, width=640, height=480):
        # CAP_DSHOW opens the camera much faster on Windows than the default backend.
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}")

        self._frame = None
        self._frame_id = 0          # increases by 1 for every new camera frame
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = frame
                self._frame_id += 1

    def read(self, last_id=-1, timeout=2.0):
        """
        Return (frame_id, frame) for the newest frame that is newer than last_id.
        Waits briefly if no new frame has arrived yet, so we never process the
        same frame twice. Returns (last_id, None) on timeout.
        """
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            with self._lock:
                if self._frame is not None and self._frame_id != last_id:
                    return self._frame_id, self._frame.copy()
            time.sleep(0.001)
        return last_id, None

    def release(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()
