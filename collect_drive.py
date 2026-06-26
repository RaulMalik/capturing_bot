"""Autonomous roaming + frame capture for training data.

Drives the robot around the field in a varied open-loop pattern (no homography
needed) while avoiding the red walls, and saves crisp camera frames after each
move. Used to gather training images for a markerless robot detector and, with
a ball in the cage, for an in-cage-ball detector.

Keep the bot ArUco marker ON while collecting: it lets us auto-label the
robot's position and heading in every frame afterwards (see ml/ tools).

    python3 collect_drive.py                 # ~90s, saves to ml/robot_dataset
    python3 collect_drive.py --seconds 30
    python3 collect_drive.py --out ml/cage_dataset   # for ball-in-cage frames
"""
import os
import sys
import time
import random
import argparse
import socket
import cv2
import numpy as np

socket.setdefaulttimeout(12)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bot import Bot
from camera import Camera
from perception import PoseEstimator
from detect_balls import walls_mask
import servo

LOOK_PX = 170      # how far ahead to watch for a wall
WALL_HITS = 60     # red pixels in the look box -> wall ahead


def wall_ahead(frame, pose):
    """True if a red wall/cross is close in front of the scoop direction."""
    if pose is None:
        return False
    bu, bv, th = pose
    fh = np.radians(servo.forward_heading(th))
    wm = walls_mask(frame)
    au = int(bu + LOOK_PX * np.cos(fh))
    av = int(bv + LOOK_PX * np.sin(fh))
    h, w = wm.shape
    if not (0 <= au < w and 0 <= av < h):
        return True
    box = wm[max(0, av-30):av+30, max(0, au-30):au+30]
    return int((box > 0).sum()) > WALL_HITS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=90)
    ap.add_argument('--out', default=os.path.join('ml', 'robot_dataset', 'images'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    start_count = len([f for f in os.listdir(args.out) if f.endswith('.jpg')])
    n = start_count

    bot = Bot(); cam = Camera().start(); time.sleep(0.6); pe = PoseEstimator()
    print("roaming for {}s, saving to {} (had {} frames)".format(
        args.seconds, args.out, start_count))
    start = time.time()
    last_turn = time.time()
    try:
        while time.time() - start < args.seconds:
            frame, _ = cam.read()
            pose = pe.pose_px(frame)

            if wall_ahead(frame, pose):
                bot.drive(-25, -25); time.sleep(0.5); bot.stop()
                d = random.choice([-1, 1])
                bot.drive(28*d, -28*d); time.sleep(random.uniform(0.5, 1.2)); bot.stop()
                last_turn = time.time()
            elif pose is None:
                # can't see our heading: back up to bring the marker into view
                bot.drive(-22, -22); time.sleep(0.4); bot.stop()
            elif time.time() - last_turn > random.uniform(2.5, 5.0):
                d = random.choice([-1, 1])
                bot.drive(28*d, -28*d); time.sleep(random.uniform(0.3, 0.9)); bot.stop()
                last_turn = time.time()
            else:
                bot.drive(25, 25); time.sleep(0.35); bot.stop()

            time.sleep(0.15)  # let the frame settle (crisp, low blur)
            frame, _ = cam.read()
            cv2.imwrite(os.path.join(args.out, "r_%04d.jpg" % n), frame)
            n += 1
    finally:
        bot.stop(); cam.stop(); bot.close()
        print("captured {} new frames ({} total) in {}".format(
            n - start_count, n, args.out))


if __name__ == '__main__':
    main()
