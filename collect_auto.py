"""Autonomous data collection for the markerless pose retrain (no marker, no teleop).

Drives a GRID of waypoints across the field (via the wall/cross-aware servo_to_point)
and PIVOTS through a full rotation at each, saving a frame every ~15 deg. This gives
field-wide POSITION coverage (the heading bias is position-dependent, so the model
must see the bot everywhere) AND full ORIENTATION coverage at each spot (so the
trailing cable appears in every config -> the retrain learns to ignore it). Arm
DOWN throughout so the blue cage is visible for autolabel_bluecage.py.

    python3 collect_auto.py --out ml/robot_bluecage/images          # ~grid x rotations frames
    python3 collect_auto.py --cols 5 --rows 3 --per 22

Finger on Ctrl-C. It steers by the existing pose estimate, which is fine for
rough waypoint navigation.
"""
import os
import time
import argparse
import socket
socket.setdefaulttimeout(15)
import numpy as np
import cv2

from bot import Bot
from camera import Camera
import boundary
import servo
import robot_detect

PIVOT_SPEED = 16


def _norm(a):
    return ((a + 180.0) % 360.0) - 180.0


def order_quad(q):
    q = np.asarray(q, float).reshape(4, 2)
    s = q.sum(1); d = q[:, 0] - q[:, 1]
    return np.array([q[s.argmin()], q[d.argmax()], q[s.argmax()], q[d.argmin()]])   # TL,TR,BR,BL


def grid_points(quad, cols, rows, inset=0.16):
    tl, tr, br, bl = order_quad(quad)
    pts = []
    us = np.linspace(inset, 1 - inset, cols)
    vs = np.linspace(inset, 1 - inset, rows)
    for j, fv in enumerate(vs):
        row = range(cols) if j % 2 == 0 else range(cols - 1, -1, -1)   # boustrophedon = short hops
        for i in row:
            fu = us[i]
            top = tl * (1 - fu) + tr * fu
            bot = bl * (1 - fu) + br * fu
            pts.append(top * (1 - fv) + bot * fv)
    return pts


def pivot_capture(bot, cam, out, idx, per=22):
    saved = 0
    last_hd = None
    swept = 0.0
    t0 = time.time()
    while saved < per and swept < 375 and time.time() - t0 < 25:
        frame, _ = cam.read()
        pose = servo.bot_pose(frame, None)
        if pose is None:
            bot.drive(PIVOT_SPEED, -PIVOT_SPEED); time.sleep(0.18); bot.stop(); time.sleep(0.04)
            continue
        hd = servo.forward_heading(pose[2])
        if last_hd is None or abs(_norm(hd - last_hd)) > 14:
            cv2.imwrite(os.path.join(out, "bc_%04d.jpg" % idx[0]), frame)
            idx[0] += 1; saved += 1
            if last_hd is not None:
                swept += abs(_norm(hd - last_hd))
            last_hd = hd
        bot.drive(PIVOT_SPEED, -PIVOT_SPEED); time.sleep(0.18); bot.stop(); time.sleep(0.05)
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join('ml', 'robot_bluecage', 'images'))
    ap.add_argument('--cols', type=int, default=5)
    ap.add_argument('--rows', type=int, default=3)
    ap.add_argument('--per', type=int, default=22, help='frames per waypoint (rotation steps)')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if not boundary.load():
        print("no boundary.npz -- run calibrate_boundary.py first"); return
    quad = boundary.get_state()[0]
    if quad is None:
        print("no field quad in boundary.npz"); return
    wps = grid_points(quad, args.cols, args.rows)

    bot = Bot(); cam = Camera().start(); time.sleep(0.6)
    if servo.USE_MARKERLESS:
        robot_detect.warmup()
    bot.scoop_reset(); bot.scoop_to(0, 40); time.sleep(0.5)        # arm DOWN, cage visible
    idx = [len([f for f in os.listdir(args.out) if f.endswith('.jpg')])]   # append, don't clobber
    start_idx = idx[0]
    try:
        for k, wp in enumerate(wps):
            if boundary.on_cross(wp[0], wp[1], margin=servo.CROSS_CLEAR_PX):
                print("  wp %d/%d on the cross -- skip" % (k + 1, len(wps))); continue
            print("  waypoint %d/%d -> (%.0f,%.0f)" % (k + 1, len(wps), wp[0], wp[1]))
            servo.route_around_cross(bot, cam, pe=None, target_uv=(float(wp[0]), float(wp[1])))
            servo.servo_to_point(bot, cam, None, (float(wp[0]), float(wp[1])),
                                 stop_px=servo.POINT_TOL_PX + 30, timeout=22.0)
            n = pivot_capture(bot, cam, args.out, idx, per=args.per)
            print("    +%d frames (total this run %d)" % (n, idx[0] - start_idx))
    finally:
        bot.stop(); bot.scoop_to(0, 40); time.sleep(0.3)
        bot.close(); cam.stop()
        print("\ncollected %d frames this run -> %s (%d total on disk)"
              % (idx[0] - start_idx, args.out, idx[0]))


if __name__ == '__main__':
    main()
