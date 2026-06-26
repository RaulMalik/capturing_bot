"""Measure the markerless pose HEADING BIAS against an independent reference.

The BLUE cage sits at the bot's FRONT, so the vector (bot-centre -> blue-cage
centroid) points along the true scoop-forward direction. Its angle should equal
servo.forward_heading(pose). The signed difference is the pose heading bias: a
biased heading makes the bot think it is aimed off, so it steers the same way
every time.

    python3 measure_heading_bias.py            # STATIC bias (bot sitting in view, no motion)
    python3 measure_heading_bias.py --drive    # also drive straight + measure path drift (motor trim)

Static needs only the camera + pose model (no bot motion). Put the bot in clear
view with the blue cage visible (arm DOWN, as during an approach).
"""
import socket
socket.setdefaulttimeout(15)
import sys
import time
import numpy as np
import cv2

from camera import Camera
from perception import PoseEstimator
import servo
import robot_detect


def _norm(a):
    return ((a + 180.0) % 360.0) - 180.0


def blue_cage_centroid(frame, near_uv, max_dist=320, min_area=40):
    """Centroid (u,v) of the largest blue blob nearest near_uv, or None. The cage
    is matte blue (~#0066FF -> OpenCV H~108, high S/V)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (95, 80, 60), (135, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, bestd = None, max_dist
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            continue
        M = cv2.moments(c)
        if M['m00'] == 0:
            continue
        cu, cv_ = M['m10'] / M['m00'], M['m01'] / M['m00']
        d = np.hypot(cu - near_uv[0], cv_ - near_uv[1])
        if d < bestd:
            best, bestd = (cu, cv_), d
    return best


def measure_static(cam, n=50):
    biases = []
    for _ in range(n):
        frame, _ = cam.read()
        pose = servo.bot_pose(frame, None)
        if pose is None:
            time.sleep(0.05); continue
        u, v, th = pose
        fh = servo.forward_heading(th)
        blue = blue_cage_centroid(frame, (u, v))
        if blue is None:
            time.sleep(0.05); continue
        blue_hd = np.degrees(np.arctan2(blue[1] - v, blue[0] - u))
        biases.append(_norm(fh - blue_hd))     # +ve == model heading CW of the true forward dir
        time.sleep(0.05)
    return np.array(biases)


def measure_drive_drift(cam):
    """Drive straight and compare the actual path direction to the reported heading."""
    from bot import Bot
    bot = Bot()
    try:
        p0 = None
        for _ in range(12):
            fr, _ = cam.read(); p0 = servo.bot_pose(fr, None)
            if p0:
                break
            time.sleep(0.1)
        if not p0:
            print("  drift: no pose before move"); return
        fh0 = servo.forward_heading(p0[2])
        bot.drive(BASE := 16, 16); time.sleep(1.2); bot.stop(); time.sleep(0.4)
        p1 = None
        for _ in range(12):
            fr, _ = cam.read(); p1 = servo.bot_pose(fr, None)
            if p1:
                break
            time.sleep(0.1)
        if not p1:
            print("  drift: lost pose after move"); return
        du, dv = p1[0] - p0[0], p1[1] - p0[1]
        dist = np.hypot(du, dv)
        move_dir = np.degrees(np.arctan2(dv, du))
        dheading = _norm(servo.forward_heading(p1[2]) - fh0)
        print("\nSTRAIGHT-DRIVE DRIFT (drive(16,16), ~%.0fpx):" % dist)
        print("  path dir vs start heading: %+.1f deg   (heading changed %+.1f deg during the 'straight' move)"
              % (_norm(move_dir - fh0), dheading))
        print("  >5 deg heading change on a straight command == motor/drive drift (a trim, not ML)")
    finally:
        bot.stop(); bot.close()


def main():
    cam = Camera().start(); time.sleep(0.6)
    if servo.USE_MARKERLESS:
        robot_detect.warmup()
    try:
        arr = measure_static(cam)
        if len(arr):
            print("POSE HEADING BIAS  (model forward_heading  -  blue-cage forward direction):")
            print("  n=%d   mean=%+.1f deg   median=%+.1f   std=%.1f   range[%+.1f, %+.1f]"
                  % (len(arr), arr.mean(), np.median(arr), arr.std(), arr.min(), arr.max()))
            print("  +ve => model reads CLOCKWISE of true scoop dir; a steady non-zero mean (low std)")
            print("         == a real, correctable heading bias. A wandering one (high std) == jitter.")
        else:
            print("no paired pose+blue-cage readings -- bot + blue cage must be clearly in view")
        if '--drive' in sys.argv:
            measure_drive_drift(cam)
    finally:
        cam.stop()


if __name__ == '__main__':
    main()
