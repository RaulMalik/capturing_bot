"""Threaded camera capture.

The C920 buffers frames internally. A blocking cap.read() in the control
loop hands you whatever is at the front of that buffer, which can be 100-200ms
stale, and the loop stalls waiting on USB. This grabber runs the capture in
its own thread and always exposes the *latest* decoded frame with a timestamp,
so perception and control read fresh data without blocking.

Usage:
    from camera import Camera
    cam = Camera().start()
    frame, ts = cam.read()      # newest frame, never blocks once running
    ...
    cam.stop()
"""
import threading
import time
import config


class Camera:
    def __init__(self, index=config.CAM_INDEX):
        self.cap = config.open_camera(index)
        if not self.cap.isOpened():
            raise RuntimeError("could not open camera index {}".format(index))
        self._frame = None
        self._ts = 0.0
        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self._frames = 0
        self._t0 = time.time()

    def start(self):
        if self._running:
            return self
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        # Wait for the first real frame so callers never get None.
        deadline = time.time() + 5.0
        while self._frame is None and time.time() < deadline:
            time.sleep(0.01)
        if self._frame is None:
            self.stop()
            raise RuntimeError("camera produced no frames within 5s")
        return self

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            now = time.time()
            with self._lock:
                self._frame = frame
                self._ts = now
                self._frames += 1

    def read(self):
        """Return (frame_copy, timestamp). frame is a copy, safe to mutate."""
        with self._lock:
            if self._frame is None:
                return None, 0.0
            return self._frame.copy(), self._ts

    def read_into(self):
        """Return (frame_ref, timestamp) without copying. Read-only use."""
        with self._lock:
            return self._frame, self._ts

    def fps(self):
        dt = time.time() - self._t0
        return self._frames / dt if dt > 0 else 0.0

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.cap.release()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
