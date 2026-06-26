"""Live OLD-vs-NEW pose heading bias at the CURRENT pose (bot sitting still).

Grabs N frames and runs BOTH the new model (ml/robot.pt) and the old/biased one
(ml/robot_precable_20260622.pt), reporting each one's heading bias vs the BLUE cage
(averaged over the frames -> low noise, the reliable way to resolve a few degrees).
Move the bot to a new spot/orientation and re-run to check the bias stays LOW and
POSITION-STABLE across the field.

    python3 compare_pose_bias.py
"""
import socket
socket.setdefaulttimeout(15)
import time
import numpy as np
import cv2
from camera import Camera
from ultralytics import YOLO
import autolabel_bluecage as al

NEW = 'ml/robot.pt'
OLD = 'ml/robot_precable_20260622.pt'


def _norm(a):
    return ((a + 180.0) % 360.0) - 180.0


def pose_bias(model, frame):
    res = model.predict(frame, conf=0.4, device='mps', verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return None
    i = int(res.boxes.conf.argmax())
    (fx, fy), (bx, by) = res.keypoints.xy[i].tolist()[:2]
    u, v = (fx + bx) / 2.0, (fy + by) / 2.0
    hd = np.degrees(np.arctan2(fy - by, fx - bx))               # model scoop-forward
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, *al.BLUE)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if cv2.contourArea(c) > 20]
    if not cnts:
        return None
    best, bd = None, 1e9                                        # blue blob nearest the bot centre
    for c in cnts:
        M = cv2.moments(c)
        if M['m00'] == 0:
            continue
        cu, cv_ = M['m10'] / M['m00'], M['m01'] / M['m00']
        d = np.hypot(cu - u, cv_ - v)
        if d < bd:
            bd, best = d, (cu, cv_)
    return _norm(hd - np.degrees(np.arctan2(best[1] - v, best[0] - u)))


def main():
    new, old = YOLO(NEW), YOLO(OLD)
    cam = Camera().start(); time.sleep(0.6)
    for mdl in (new, old):
        mdl.predict(np.zeros((640, 640, 3), np.uint8), device='mps', verbose=False)
    nb, ob = [], []
    for _ in range(40):
        fr, _ = cam.read()
        if fr is None:
            continue
        b = pose_bias(new, fr)
        if b is not None:
            nb.append(b)
        b = pose_bias(old, fr)
        if b is not None:
            ob.append(b)
        time.sleep(0.04)
    cam.stop()
    print("heading bias vs blue cage (model forward minus true), averaged at this pose:")
    for tag, arr in (("NEW (retrained)", nb), ("OLD (biased)   ", ob)):
        if arr:
            a = np.array(arr)
            print("  %s  n=%2d  mean=%+5.1f  std=%4.1f  mean|bias|=%4.1f" %
                  (tag, len(a), a.mean(), a.std(), np.abs(a).mean()))
        else:
            print("  %s  no reading -- is the bot + blue cage clearly in view?" % tag)


if __name__ == '__main__':
    main()
