"""Fast bot-pose estimation and ball detection.

Pose estimation scans cheaply and escalates only when needed:

  1. Track the bot's last pixel location and only scan a crop (ROI) around it.
     A 400px window detects in a fraction of the time of a 1920x1080 frame.
  2. Fall back to a single full-frame gray pass when the ROI misses.
  3. Escalate to CLAHE / blur variants only when the simple pass fails.

This keeps the steady-state cost tiny while staying robust on hard frames.

Ball detection is delegated to detect_balls.find_balls (classical CV) and,
once trained, the ML detector in ml/detect_ml.py. Both return the same
dict shape: {'color', 'x', 'y', 'px', 'r'}.
"""
import cv2
import numpy as np
import config
from detect_balls import find_balls, build_field_mask, pixel_to_world, world_to_pixel

ROI_HALF = 220          # half-width of the tracking window in pixels
_clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


class PoseEstimator:
    def __init__(self):
        self.det = config.make_bot_detector()
        self.last_px = None   # (u, v) center of bot marker, full-frame coords

    def _marker_in(self, gray):
        """Run detection on a gray image, return marker corner array or None."""
        corners, ids, _ = self.det.detectMarkers(gray)
        if ids is None:
            return None
        for i, id_arr in enumerate(ids):
            if int(id_arr[0]) == config.BOT_MARKER_ID:
                return corners[i][0]
        return None

    def _find_corners(self, frame):
        """Locate the bot marker, return its 4 corners in full-frame pixels."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # 1. ROI around last known location (the fast path).
        if self.last_px is not None:
            u, v = self.last_px
            x0 = max(0, int(u) - ROI_HALF)
            y0 = max(0, int(v) - ROI_HALF)
            x1 = min(w, int(u) + ROI_HALF)
            y1 = min(h, int(v) + ROI_HALF)
            roi = gray[y0:y1, x0:x1]
            c = self._marker_in(roi)
            if c is not None:
                return c + np.array([x0, y0], dtype=np.float32)

        # 2. Full-frame single gray pass.
        c = self._marker_in(gray)
        if c is not None:
            return c

        # 3. Escalate: CLAHE then blur (handles glare / motion blur).
        for img in (_clahe.apply(gray), cv2.GaussianBlur(gray, (5, 5), 0)):
            c = self._marker_in(img)
            if c is not None:
                return c

        self.last_px = None  # lost it; next call scans full frame
        return None

    def pose_px(self, frame):
        """Return (u, v, theta_img_deg) in PIXEL space, or None.

        No homography involved: u,v is the marker centre in pixels and
        theta_img is the marker's facing direction in the image (the marker's
        top edge = bot forward), measured with image axes (u right, v down).
        This is the basis of the calibration-free, image-space controller.
        """
        c = self._find_corners(frame)
        if c is None:
            return None
        center = c.mean(axis=0)
        top_mid = (c[0] + c[1]) / 2
        self.last_px = (float(center[0]), float(center[1]))
        theta = np.degrees(np.arctan2(top_mid[1] - center[1], top_mid[0] - center[0]))
        return (float(center[0]), float(center[1]), float(theta))

    def pose(self, frame):
        """Return (x_cm, y_cm, theta_deg, center_px) or None."""
        c = self._find_corners(frame)
        if c is None:
            return None
        center = c.mean(axis=0)
        top_mid = (c[0] + c[1]) / 2
        self.last_px = (float(center[0]), float(center[1]))
        cw = pixel_to_world(center[0], center[1])
        tw = pixel_to_world(top_mid[0], top_mid[1])
        theta = np.degrees(np.arctan2(tw[1] - cw[1], tw[0] - cw[0]))
        return (float(cw[0]), float(cw[1]), float(theta), center)

    def pose_avg(self, cam, samples=3, timeout=0.4):
        """Average a few fresh frames from a threaded Camera for a stable pose."""
        import time
        poses = []
        deadline = time.time() + timeout
        last_ts = 0.0
        while len(poses) < samples and time.time() < deadline:
            frame, ts = cam.read_into()
            if frame is None or ts == last_ts:
                time.sleep(0.005)
                continue
            last_ts = ts
            p = self.pose(frame)
            if p:
                poses.append(p[:3])
        if not poses:
            return None
        xs = [p[0] for p in poses]
        ys = [p[1] for p in poses]
        sins = [np.sin(np.radians(p[2])) for p in poses]
        coss = [np.cos(np.radians(p[2])) for p in poses]
        theta = np.degrees(np.arctan2(np.mean(sins), np.mean(coss)))
        return (float(np.mean(xs)), float(np.mean(ys)), float(theta))


def detect_balls_world(frame, bot_px=None, detector='cv'):
    """Detect balls and return them in world (cm) coordinates.

    detector='cv'  -> classical HSV+blob (detect_balls.find_balls)
    detector='ml'  -> trained YOLO via ml/detect_ml.py (must be trained first)
    """
    if detector == 'ml':
        from ml.detect_ml import find_balls_ml
        return find_balls_ml(frame, bot_px)
    field_mask = build_field_mask(frame.shape, bot_px)
    balls, _, _ = find_balls(frame, field_mask)
    return balls
