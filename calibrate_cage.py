"""Measure where a ball sits when it is IN the cage, in robot-relative coords.

This is the geometry capture() uses to decide "the ball is in the cage, close
now" -- no sonar. Run it once per robot (re-run if the cage/scoop changes).

It raises the arm (so the ball sits where it would be caught, and stays visible),
gives you a few seconds to place a ball in the cage, then reads the ball's median
(forward, lateral) offset from the robot and saves cage.npz.

    python3 calibrate_cage.py            # white ball (default)
    python3 calibrate_cage.py orange

Place the robot in the field so the overhead camera sees it, with a ball sitting
in the cage under the raised arm.
"""
import sys
import socket
socket.setdefaulttimeout(15)
import time

import numpy as np

import servo
import robot_detect
from camera import Camera
from perception import PoseEstimator
from ml.detect_ml import find_balls_px, warmup


def main():
    color = sys.argv[1].lower() if len(sys.argv) > 1 else 'white'
    cam = Camera().start()
    pe = PoseEstimator()
    time.sleep(0.5)
    warmup()
    if servo.USE_MARKERLESS:
        robot_detect.warmup()

    bot = None
    try:                                    # raise the arm so the ball is at the catch spot
        from bot import Bot
        bot = Bot()
        bot.scoop_reset(); bot.scoop_to(180, speed=50)
    except Exception as e:
        print("(no bot -- raise the arm by hand: %s)" % type(e).__name__)

    for s in (3, 2, 1):
        print("place a %s ball in the cage (under the raised arm)... measuring in %ds" % (color, s))
        time.sleep(1.0)
    print("measuring -- hold still ~2.5s")

    fwds, lats = [], []
    t = time.time()
    while time.time() - t < 2.5:
        frame, _ = cam.read()
        pose = servo.bot_pose(frame, pe)
        if pose is None:
            time.sleep(0.03); continue
        bu, bv, th = pose
        fh = servo.forward_heading(th)
        cand = []
        for b in find_balls_px(frame, conf=0.15):
            if b['color'] != color:
                continue
            fwd, lat = servo._ball_offset(bu, bv, fh, b)
            if 20 < fwd < 220 and abs(lat) < 120:      # a ball in front of the bot
                cand.append((fwd, lat))
        if cand:
            fwd, lat = min(cand, key=lambda c: c[0])   # the closest one in front = the caged one
            fwds.append(fwd); lats.append(lat)
        time.sleep(0.04)

    if bot is not None:
        bot.scoop_to(0, 40); time.sleep(1.5); bot.close()   # let the arm finish LOWERING
    cam.stop()                                               # before we disconnect

    if len(fwds) < 5:
        print("only %d samples -- couldn't see a %s ball in the cage. Place it under the "
              "raised arm and retry (check it with live_view.py)." % (len(fwds), color))
        return
    cf, cl = float(np.median(fwds)), float(np.median(lats))
    np.savez(servo.CAGE_PATH, fwd=cf, lat=cl)
    print("\ncage spot: fwd=%.0fpx  lat=%.0fpx  (%d samples) -> saved %s" % (
        cf, cl, len(fwds), servo.CAGE_PATH))
    print("capture() now drives balls to this spot and closes. Re-run if you move the cage.")


if __name__ == '__main__':
    main()
