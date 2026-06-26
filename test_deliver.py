"""Live, isolated end-to-end test of goal delivery -- no ball collection.

Setup: put one ball in the cage (arm CLOSED), place the bot in the field facing
roughly toward the goal, then run. It servos to the goal standoff, runs straight
in to the gap with the ball CAGED, settles, then kicks the hatch open at the
opening. Watch it and tune the constants in servo.py (DELIVER_STANDOFF_CM,
SETTLE_S, GAP_SPEED, KICK_*).

    python3 test_deliver.py        # Goal B
    python3 test_deliver.py A      # Goal A

Saves before/after snapshots (boundary overlay + bot pose + balls) into the
project folder so the run leaves visual evidence:
    deliver_before.jpg  deliver_after.jpg
Run test_goal_approach.py FIRST to confirm the standoff/arrow look right.
"""
import os
import sys
import socket
socket.setdefaulttimeout(15)
import time

import numpy as np
import cv2

import boundary
import robot_detect
import servo
from bot import Bot
from camera import Camera
from perception import PoseEstimator
from ml.detect_ml import find_balls_px, warmup

HERE = os.path.dirname(os.path.abspath(__file__))


def snapshot(cam, pe, name, label):
    """Save boundary overlay + bot pose + ball detections to <label>.jpg."""
    frame, _ = cam.read()
    if frame is None:
        print("  snapshot %s: no frame" % label); return
    out = boundary.overlay(frame)
    appr = boundary.goal_approach(name)
    if appr:
        (sx, sy), (ax, ay), _ = appr
        cv2.circle(out, (int(sx), int(sy)), 10, (0, 255, 255), 2)
        cv2.arrowedLine(out, (int(sx), int(sy)), (int(ax), int(ay)), (0, 255, 255), 2, tipLength=0.12)
    pose = servo.bot_pose(frame, pe)
    if pose:
        bu, bv, th = pose
        fh = np.radians(servo.forward_heading(th))
        cv2.circle(out, (int(bu), int(bv)), 8, (0, 255, 0), -1)
        cv2.arrowedLine(out, (int(bu), int(bv)),
                        (int(bu + 90 * np.cos(fh)), int(bv + 90 * np.sin(fh))), (0, 255, 0), 3)
    for b in find_balls_px(frame, conf=0.15):
        col = (0, 165, 255) if b['color'] == 'orange' else (255, 255, 255)
        cv2.circle(out, (int(b['u']), int(b['v'])), 12, col, 2)
    path = os.path.join(HERE, label + '.jpg')
    print("  snapshot %s -> %s (%s)" % (label, path, "wrote" if cv2.imwrite(path, out) else "FAILED"))


def main():
    name = sys.argv[1].upper() if len(sys.argv) > 1 else 'B'
    if not boundary.load():
        print("no boundary.npz -- run calibrate_boundary.py first")
        return
    if boundary.goal_approach(name) is None:
        print("goal %s not calibrated -- place it in calibrate_boundary.py" % name)
        return

    bot = Bot(); cam = Camera().start(); pe = PoseEstimator()
    try:
        time.sleep(0.6); warmup()
        if servo.USE_MARKERLESS:
            robot_detect.warmup()
            print("pose: markerless")
        print("ping:", bot.ping(), " sonar:", bot.sonar(), "cm")
        bot.scoop_reset(); bot.scoop_to(0, 40); time.sleep(0.5)   # arm closed, ball caged
        snapshot(cam, pe, name, 'deliver_before')
        from record import Recorder
        rec = Recorder(cam, goal=name).start()                    # record the whole run
        print("=== delivering to goal %s (ball should be in the cage, recording) ===" % name)
        ok = servo.deliver_to_goal(bot, cam, pe, name)
        sheet = rec.stop()
        print("=== deliver returned: %s | sequence -> %s ===" % (ok, sheet))
        snapshot(cam, pe, name, 'deliver_after')
    finally:
        bot.stop(); bot.scoop_to(0, 40); bot.close(); cam.stop()
        print("=== stopped ===")


if __name__ == '__main__':
    main()
