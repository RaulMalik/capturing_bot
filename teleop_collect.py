"""Teleop drive + auto-capture for training data.

Run in YOUR terminal (the OpenCV window must be focused for keys to register):

    source env/bin/activate
    python3 teleop_collect.py                       # marker mode (auto-labelable)
    python3 teleop_collect.py --no-marker           # MARKERLESS capture (no marker on bot)
    python3 teleop_collect.py --out ml/cage_dataset/images   # ball-in-cage set

Keys:  W forward  S back  A pivot-left  D pivot-right  SPACE stop
       +/- change speed   C toggle capture   F force-save one frame   Q quit

Marker mode (default): a frame is saved only when the marker is visible AND the
robot moved since the last save, so every image is distinct and auto-labelable
(keep the bot marker ON). The live view overlays walls (red) and the pose (green).

Markerless mode (--no-marker): for collecting frames of the robot WITHOUT the
ArUco marker (to train a marker-free detector). There is no pose, so saves are
gated on FRAME MOTION instead: a frame is kept when the scene changed enough
since the last save (i.e. the bot moved). Default out is ml/robot_nomarker/images.
Drive the bot all over the field and through every orientation; F force-saves the
current frame for tricky spots (corners, against walls, arm up vs down).
"""
import os
import sys
import time
import socket
import argparse
import cv2
import numpy as np

socket.setdefaulttimeout(8)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bot import Bot
from camera import Camera
from perception import PoseEstimator
from detect_balls import walls_mask
import servo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    ap.add_argument('--no-marker', dest='no_marker', action='store_true',
                    help='collect marker-free frames; gate saves on motion, not the marker')
    ap.add_argument('--diff', type=float, default=2.0,
                    help='[markerless] mean pixel change vs last save needed to keep a frame')
    args = ap.parse_args()
    out = args.out or os.path.join('ml', 'robot_nomarker' if args.no_marker else 'robot_dataset', 'images')
    os.makedirs(out, exist_ok=True)

    bot = Bot(); cam = Camera().start(); time.sleep(0.5)
    pe = None if args.no_marker else PoseEstimator()
    spd, turn = 25, 30
    capturing = True
    n = len([f for f in os.listdir(out) if f.endswith('.jpg')])
    last_saved = None       # (u, v, theta) of last saved frame (marker mode)
    last_small = None       # downscaled gray of last saved frame (markerless mode)
    last_save_t = 0.0
    mode = "MARKERLESS" if args.no_marker else "marker"
    print("WASD drive, SPACE stop, +/- speed, C capture toggle, F force-save, Q quit")
    print("[%s] saving to %s (had %d frames)" % (mode, out, n))

    def save(frame):
        nonlocal n
        cv2.imwrite(os.path.join(out, "r_%04d.jpg" % n), frame)
        n += 1

    try:
        while True:
            frame, _ = cam.read()
            if frame is None:
                continue
            small = cv2.cvtColor(cv2.resize(frame, (192, 108)), cv2.COLOR_BGR2GRAY)
            pose = None if args.no_marker else pe.pose_px(frame)

            # live view
            disp = cv2.resize(frame, (1280, 720))
            sx, sy = 1280.0 / frame.shape[1], 720.0 / frame.shape[0]
            wm = cv2.resize(walls_mask(frame), (1280, 720))
            disp[wm > 0] = (0, 0, 255)
            diff = 0.0 if last_small is None else float(np.mean(cv2.absdiff(small, last_small)))
            if pose:
                bu, bv, th = pose
                fh = np.radians(servo.forward_heading(th))
                p = (int(bu*sx), int(bv*sy))
                cv2.circle(disp, p, 8, (0, 255, 0), -1)
                cv2.arrowedLine(disp, p, (int((bu+130*np.cos(fh))*sx),
                                          int((bv+130*np.sin(fh))*sy)), (0, 255, 0), 3)
            status = ("saved %d  spd %d  cap %s  " % (n, spd, "ON" if capturing else "off")
                      + ("MARKERLESS diff %.1f/%.1f" % (diff, args.diff) if args.no_marker
                         else "marker %s" % ("yes" if pose else "NO")))
            cv2.putText(disp, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow('teleop', disp)

            k = cv2.waitKey(30) & 0xFF
            if k == ord('q'):
                break
            elif k == ord('w'):
                bot.drive(spd, spd)
            elif k == ord('s'):
                bot.drive(-spd, -spd)
            elif k == ord('a'):
                bot.drive(-turn, turn)
            elif k == ord('d'):
                bot.drive(turn, -turn)
            elif k == ord(' '):
                bot.stop()
            elif k in (ord('+'), ord('=')):
                spd = min(spd + 5, 60)
            elif k == ord('-'):
                spd = max(spd - 5, 10)
            elif k == ord('c'):
                capturing = not capturing
            elif k == ord('f'):                       # force-save the current frame
                save(frame); last_saved = pose; last_small = small; last_save_t = time.time()

            if capturing and time.time() - last_save_t > 0.2:
                if args.no_marker:
                    moved = last_small is None or diff > args.diff
                else:
                    moved = pose and (last_saved is None
                             or np.hypot(pose[0]-last_saved[0], pose[1]-last_saved[1]) > 20
                             or abs(((pose[2]-last_saved[2] + 180) % 360) - 180) > 10)
                if moved:
                    save(frame)
                    last_saved = pose
                    last_small = small
                    last_save_t = time.time()
    finally:
        bot.stop(); cam.stop(); bot.close(); cv2.destroyAllWindows()
        print("total frames in %s: %d" % (out, n))


if __name__ == '__main__':
    main()
