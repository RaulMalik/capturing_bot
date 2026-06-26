"""Confirm the drive conventions hold with the markerless pose source.

The markerless heading is scoop-forward (same physical quantity as the marker's
forward_heading), so drive(+,+) should move the bot toward forward_heading and
drive(left>right) should increase it -- but that was only ever measured with the
marker, so verify it on the robot before trusting autonomy.

    source env/bin/activate
    python3 test_markerless_pose.py

Put the bot in OPEN space (it nudges ~10cm forward, then pivots). Reads pose via
servo.bot_pose (the wired path), so it tests exactly what collect_all uses.
"""
import time
import socket
import numpy as np

socket.setdefaulttimeout(15)
from bot import Bot
from camera import Camera
import servo
import robot_detect


def _norm(a):
    return ((a + 180.0) % 360.0) - 180.0


def get_pose(cam, tries=12):
    for _ in range(tries):
        fr, _ = cam.read()
        p = servo.bot_pose(fr, None)
        if p:
            return p
        time.sleep(0.1)
    return None


def main():
    print("USE_MARKERLESS =", servo.USE_MARKERLESS)
    bot = Bot(); cam = Camera().start(); time.sleep(0.6)
    if servo.USE_MARKERLESS:
        robot_detect.warmup()
    try:
        p0 = get_pose(cam)
        if not p0:
            print("no detection -- is the bot in the camera view?")
            return
        u0, v0, th0 = p0
        fh0 = servo.forward_heading(th0)
        print("pose0: centre (%.0f,%.0f)  forward_heading %.0f deg" % (u0, v0, fh0))

        # --- forward test: drive(+,+) should move toward forward_heading ---
        print("\n[1] FORWARD nudge: drive(12,12)...")
        bot.drive(12, 12); time.sleep(0.7); bot.stop(); time.sleep(0.4)
        p1 = get_pose(cam)
        if not p1:
            print("lost the bot after the nudge"); return
        u1, v1, _ = p1
        dist = np.hypot(u1 - u0, v1 - v0)
        move_dir = np.degrees(np.arctan2(v1 - v0, u1 - u0))
        diff = _norm(move_dir - fh0)
        print("    moved %.0fpx, direction %.0f vs forward_heading %.0f  -> off by %.0f deg"
              % (dist, move_dir, fh0, diff))
        if dist < 8:
            print("    (barely moved -- rerun with more speed/time)")
        print("    FORWARD:", "OK -- drive(+,+) is scoop-forward" if abs(diff) < 40
              else "WRONG -- drive(+,+) is NOT +forward_heading (heading sign/offset off)")

        # --- steer test: drive(left>right) should INCREASE forward_heading ---
        print("\n[2] PIVOT: drive(18,-18) [left>right, expect heading to INCREASE]...")
        pa = get_pose(cam)
        bot.drive(18, -18); time.sleep(0.6); bot.stop(); time.sleep(0.4)
        pb = get_pose(cam)
        if pa and pb:
            dh = _norm(servo.forward_heading(pb[2]) - servo.forward_heading(pa[2]))
            print("    heading change %.0f deg  ->" % dh,
                  "OK -- increases as expected" if dh > 5
                  else ("inconclusive (turned <5 deg)" if abs(dh) <= 5
                        else "DECREASES -- steer sign is flipped for markerless"))
        print("\nIf both say OK, collect_all.py will servo correctly markerless.")
    finally:
        bot.stop(); cam.stop(); bot.close()
        print("stopped.")


if __name__ == '__main__':
    main()
