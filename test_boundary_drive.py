"""Drive toward the wall the bot is facing and confirm the keep-out stops it.

Validates the boundary keep-out live: the bot creeps forward (scoop-first) and
must STOP short of the wall when servo._ahead_blocked (the same check the real
controller uses) fires. Point the bot at a wall from a bit of distance, run it,
watch it stop. Repeat facing each wall to "drive the edges".

    source env/bin/activate
    python3 test_boundary_drive.py

Safety: it first does a tiny forward nudge and ABORTS if the bot didn't move
scoop-forward (i.e. the drive convention is wrong -- run test_markerless_pose.py).
Ctrl-C stops everything.
"""
import time
import socket
import numpy as np

socket.setdefaulttimeout(15)
from bot import Bot
from camera import Camera
import boundary
import servo
import robot_detect

SPEED = 14
TIMEOUT = 10.0


def _norm(a):
    return ((a + 180.0) % 360.0) - 180.0


def get_pose(cam, tries=12):
    for _ in range(tries):
        fr, _ = cam.read()
        p = servo.bot_pose(fr, None)
        if p:
            return fr, p
        time.sleep(0.08)
    return None, None


def dist_to_walls(u, v):
    """Min pixel distance from (u,v) to the field-quad edges."""
    q = boundary._quad
    if q is None:
        return -1
    pts = [np.asarray(p, float) for p in q]
    best = 1e18
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        ab = b - a
        t = np.clip(np.dot(np.array([u, v]) - a, ab) / (np.dot(ab, ab) + 1e-9), 0, 1)
        best = min(best, np.hypot(*(np.array([u, v]) - (a + t * ab))))
    return best


def main():
    if not boundary.load():
        print("no boundary.npz -- run calibrate_boundary.py first")
        return
    bot = Bot(); cam = Camera().start(); time.sleep(0.6)
    if servo.USE_MARKERLESS:
        robot_detect.warmup()
    try:
        fr, p0 = get_pose(cam)
        if p0 is None:
            print("no bot detected -- is it in view?"); return
        u0, v0, th0 = p0
        fh0 = servo.forward_heading(th0)
        if servo._ahead_blocked(fr, u0, v0, fh0):
            print("already at the keep-out -- start the bot farther from the wall"); return

        # --- safety: confirm forward is scoop-forward before driving at a wall ---
        print("safety check: small forward nudge...")
        bot.drive(12, 12); time.sleep(0.45); bot.stop(); time.sleep(0.3)
        _, p1 = get_pose(cam)
        if p1 is None:
            print("lost the bot"); return
        moved = np.hypot(p1[0] - u0, p1[1] - v0)
        move_dir = np.degrees(np.arctan2(p1[1] - v0, p1[0] - u0))
        if moved < 6 or abs(_norm(move_dir - fh0)) > 50:
            print("ABORT: forward nudge did not go scoop-forward (moved %.0fpx, dir %.0f vs %.0f)."
                  % (moved, move_dir, fh0))
            print("       Run test_markerless_pose.py -- the drive convention is off.")
            return
        print("forward OK. Creeping toward the wall; keep-out should stop it...")

        # --- drive forward until the keep-out blocks ---
        start = time.time()
        while time.time() - start < TIMEOUT:
            frame, _ = cam.read()
            pose = servo.bot_pose(frame, None)
            if pose is None:
                bot.stop(); time.sleep(0.05); continue
            u, v, th = pose
            fh = servo.forward_heading(th)
            if servo._ahead_blocked(frame, u, v, fh):
                bot.stop()
                if servo._last_box:
                    x1, y1, x2, y2 = servo._last_box
                    d = min(dist_to_walls(cx, cy) for cx, cy in
                            ((x1, y1), (x2, y1), (x2, y2), (x1, y2)))
                else:
                    d = dist_to_walls(u, v)
                print("STOPPED: leading edge %.0fpx from the nearest wall "
                      "(buffer set to %.0fcm)." % (d, boundary._clear_cm))
                break
            bot.drive(SPEED, SPEED)
            time.sleep(0.05)
        else:
            bot.stop()
            print("timeout: never hit the keep-out (was it pointed at a wall?).")
    finally:
        bot.stop(); cam.stop(); bot.close()
        print("stopped.")


if __name__ == '__main__':
    main()
