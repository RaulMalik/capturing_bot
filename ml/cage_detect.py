"""Ball-in-cage classifier inference (empty / white / orange).

Crops the cage region from the live frame (the tuned box in cage_cls/crop.npz +
the markerless heading) and classifies it with ml/cage.pt (trained by ml.train_cage).
Used by servo.capture()'s confirm -- a real catch reads white/orange, a miss reads
empty -- no sonar.

    from ml.cage_detect import cage_state, warmup, ready
    warmup()
    label, conf = cage_state(frame, pose)     # pose = (u,v,theta) from servo.bot_pose
"""
import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import boundary

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, 'cage.pt')
CROP = os.path.join(HERE, 'cage_cls', 'crop.npz')
SIZE = 128

_model = None
_box = None


def ready():
    return os.path.exists(WEIGHTS) and os.path.exists(CROP)


def _load():
    global _model, _box
    if _model is None:
        from ultralytics import YOLO
        _model = YOLO(WEIGHTS)
        d = np.load(CROP)
        _box = (float(d['fwd']), float(d['lat']), float(d['hd']), float(d['hw']))
    return _model, _box


def warmup():
    if ready():
        _load()[0].predict(np.zeros((SIZE, SIZE, 3), np.uint8), device='mps', verbose=False)


def _forward_heading(th):
    fh = (th + 180.0) % 360.0
    return fh - 360.0 if fh > 180.0 else fh


def crop_cage(frame, pose):
    """The cage crop (robot-frame normalised), same box as collect_cage/train_cage."""
    bu, bv, th = pose
    a = np.radians(_forward_heading(th))
    c, s = np.cos(a), np.sin(a)
    fwd, lat, hd, hw = _load()[1]
    sc = boundary.camera_scale() if boundary.ready() else 1.0   # adapt crop to current camera scale
    fwd, lat, hd, hw = fwd * sc, lat * sc, hd * sc, hw * sc
    cor = np.array([(bu + (fwd + df) * c - (lat + dl) * s, bv + (fwd + df) * s + (lat + dl) * c)
                    for df, dl in ((-hd, -hw), (hd, -hw), (hd, hw), (-hd, hw))], np.float32)
    M = cv2.getPerspectiveTransform(cor, np.float32([[0, 0], [SIZE, 0], [SIZE, SIZE], [0, SIZE]]))
    return cv2.warpPerspective(frame, M, (SIZE, SIZE))


def cage_state(frame, pose):
    """(label, conf) where label is 'empty' / 'white' / 'orange'."""
    model, _ = _load()
    r = model.predict(crop_cage(frame, pose), device='mps', verbose=False)[0]
    i = int(r.probs.top1)
    return r.names[i], float(r.probs.top1conf)
