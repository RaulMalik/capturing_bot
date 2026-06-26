"""Live test of the TRAINED 'ball in cage' classifier (ml/cage.pt).

Crops the cage region from the pose and shows the classifier's verdict
(empty / white / orange + confidence) plus the crop it sees. Put a ball in the cage
by hand -> should read white/orange; take it out -> empty; bring a second ball up
to the edge -> should stay empty. No driving, no bot connection.

    python3 test_cage_confirm.py     # q = quit, s = snapshot to cage_confirm.jpg

If this is reliable, cage_state() goes straight into capture()'s confirm.
"""
import os
import time

import numpy as np
import cv2

import boundary
import servo
import robot_detect
from camera import Camera
from perception import PoseEstimator
from ml.detect_ml import warmup as ball_warmup
from ml import cage_detect

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = {'empty': (0, 0, 255), 'white': (255, 255, 255), 'orange': (0, 165, 255)}


def main():
    if not cage_detect.ready():
        print("no ml/cage.pt or crop.npz -- train first: python3 -m ml.train_cage")
        return
    boundary.load()
    cam = Camera().start()
    pe = PoseEstimator()
    time.sleep(0.5)
    ball_warmup()
    if servo.USE_MARKERLESS:
        robot_detect.warmup()
    cage_detect.warmup()
    d = np.load(cage_detect.CROP)
    fwd, lat, hd, hw = float(d['fwd']), float(d['lat']), float(d['hd']), float(d['hw'])
    print("cage classifier test: put a ball in/out of the cage. q=quit, s=snapshot")

    while True:
        frame, _ = cam.read()
        if frame is None:
            continue
        disp = frame.copy()
        verdict, col = "NO POSE", (0, 255, 255)
        pose = servo.bot_pose(frame, pe)
        if pose:
            bu, bv, th = pose
            a = np.radians(servo.forward_heading(th))
            c, s = np.cos(a), np.sin(a)
            cor = np.array([(bu + (fwd + df) * c - (lat + dl) * s, bv + (fwd + df) * s + (lat + dl) * c)
                            for df, dl in ((-hd, -hw), (hd, -hw), (hd, hw), (-hd, hw))], np.int32)
            label, conf = cage_detect.cage_state(frame, pose)
            col = COLS.get(label, (0, 255, 255))
            verdict = "%s  %.2f" % (label.upper(), conf)
            cv2.polylines(disp, [cor], True, col, 3)
            cv2.arrowedLine(disp, (int(bu), int(bv)), (int(bu + 90 * c), int(bv + 90 * s)), (0, 255, 0), 3)
            crop = cage_detect.crop_cage(frame, pose)
            disp[10:10 + cage_detect.SIZE, disp.shape[1] - cage_detect.SIZE - 10:disp.shape[1] - 10] = crop
        cv2.putText(disp, verdict, (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 7)
        cv2.putText(disp, verdict, (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 1.5, col, 3)
        cv2.imshow('cage classifier', cv2.resize(disp, (1280, 720)))
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        if k == ord('s'):
            cv2.imwrite(os.path.join(HERE, 'cage_confirm.jpg'), disp)
            print("saved cage_confirm.jpg")
    cam.stop()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
