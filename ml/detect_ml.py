"""Trained-model ball detection, returning balls in world (cm) coordinates.

Drop-in for detect_balls.find_balls: returns the same dict shape
{'color', 'x', 'y', 'px', 'r'} so perception.detect_balls_world(..., 'ml')
and the rest of the pipeline do not care which detector produced them.

The YOLO model loads lazily on first call (so importing the rest of the
project stays cheap) and is cached. Weights are read from ml/golfbot.pt,
written by ml/train.py.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from detect_balls import pixel_to_world

WEIGHTS = os.path.join(os.path.dirname(__file__), 'golfbot.pt')
CLASS_NAME = {0: 'white', 1: 'orange'}
CONF = 0.35

_model = None


def _load():
    global _model
    if _model is None:
        if not os.path.exists(WEIGHTS):
            raise FileNotFoundError(
                "no trained model at {}. Run: python3 -m ml.train".format(WEIGHTS))
        from ultralytics import YOLO
        _model = YOLO(WEIGHTS)
    return _model


def warmup():
    """Load the model and run one throwaway inference.

    The first MPS predict costs ~1.7s (load + GPU warmup); after that it is
    ~20ms. Call this once at startup, BEFORE any time-budgeted detection loop
    (get_balls has a 1s deadline), or the cold start silently eats the budget
    and the loop sees no balls.
    """
    import numpy as np
    _load().predict(np.zeros((640, 640, 3), np.uint8), device='mps', verbose=False)


def find_balls_px(frame, conf=CONF):
    """Detect balls in PIXEL space (no homography). Returns dicts with
    {'color','u','v','r','conf'}. Used by the image-space controller."""
    model = _load()
    res = model.predict(frame, conf=conf, device='mps', verbose=False)[0]
    out = []
    for box in res.boxes:
        cls = int(box.cls[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        out.append({'color': CLASS_NAME.get(cls, 'white'),
                    'u': float((x1 + x2) / 2), 'v': float((y1 + y2) / 2),
                    'r': float(max(x2 - x1, y2 - y1) / 2),
                    'conf': float(box.conf[0])})
    return out


def find_balls_ml(frame, bot_px=None, conf=CONF):
    """Detect balls with the trained model, filtered to the field and off the bot."""
    model = _load()
    res = model.predict(frame, conf=conf, device='mps', verbose=False)[0]

    # Bot location in world cm, to reject detections on the marker itself.
    bot_w = None
    if bot_px is not None:
        bot_w = pixel_to_world(float(bot_px[0]), float(bot_px[1]))

    inset = config.WALL_INSET
    balls = []
    for box in res.boxes:
        cls = int(box.cls[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        r = int(max(x2 - x1, y2 - y1) / 2)
        wx, wy = pixel_to_world(cx, cy)
        # Reject anything outside the play area...
        if not (inset <= wx <= config.FIELD_W - inset and
                inset <= wy <= config.FIELD_H - inset):
            continue
        # ...or sitting on the bot.
        if bot_w is not None and np.hypot(wx - bot_w[0], wy - bot_w[1]) < config.BOT_MASK_RADIUS_CM:
            continue
        balls.append({'color': CLASS_NAME.get(cls, 'white'),
                      'x': float(wx), 'y': float(wy),
                      'px': (int(cx), int(cy)), 'r': r,
                      'conf': float(box.conf[0])})
    return balls
