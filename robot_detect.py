"""Markerless robot pose from the trained YOLO-pose model (ml/robot.pt).

Returns the robot's pixel position and SCOOP-FORWARD heading directly from the
two keypoints (front=scoop, back), so unlike the marker there is no +180 to
apply: heading = atan2(front - back).

    from robot_detect import robot_pose_ml, warmup
    warmup()                       # once at startup (first predict is slow)
    pose = robot_pose_ml(frame)    # (u, v, heading_deg, conf) or None
"""
import os
import numpy as np

WEIGHTS = os.path.join(os.path.dirname(__file__), 'ml', 'robot.pt')
CONF = 0.40
_model = None


def _load():
    global _model
    if _model is None:
        if not os.path.exists(WEIGHTS):
            raise FileNotFoundError("no robot model at {}. run ml.train_robot".format(WEIGHTS))
        from ultralytics import YOLO
        _model = YOLO(WEIGHTS)
    return _model


def warmup():
    _load().predict(np.zeros((640, 640, 3), np.uint8), device='mps', verbose=False)


def robot_pose_ml(frame, conf=CONF):
    """Return (u, v, scoop_heading_deg, conf) for the best robot detection, or None."""
    p = robot_pose_ml_full(frame, conf)
    return None if p is None else p[:4]


def robot_pose_ml_full(frame, conf=CONF, keep=None):
    """Like robot_pose_ml but also returns the front and back keypoints in px:
    (u, v, scoop_heading_deg, conf, (fx, fy), (bx, by)). The front keypoint is the
    scoop tip -- the robot's leading edge for collision checks.

    `keep(u, v) -> bool` optionally vets each detection's centre: detections are
    tried highest-confidence first and the FIRST one that passes is returned. This
    lets the caller reject off-field false positives (e.g. the model latching onto
    a spectator's shoe past the wall) instead of blindly taking the global argmax.
    Returns None if no detection qualifies."""
    res = _load().predict(frame, conf=conf, device='mps', verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
        return None
    confs = res.boxes.conf.tolist()
    for i in sorted(range(len(confs)), key=lambda j: confs[j], reverse=True):
        (fx, fy), (bx, by) = res.keypoints.xy[i].tolist()[:2]
        u, v = (fx + bx) / 2.0, (fy + by) / 2.0
        if keep is not None and not keep(u, v):
            continue                                            # off-field / vetoed -> try next
        heading = float(np.degrees(np.arctan2(fy - by, fx - bx)))
        box = tuple(float(z) for z in res.boxes.xyxy[i].tolist())   # x1,y1,x2,y2 = full extent
        return (u, v, heading, float(confs[i]),
                (float(fx), float(fy)), (float(bx), float(by)), box)
    return None
