"""Show the goal-delivery approach geometry, BEFORE driving the robot.

Loads boundary.npz, grabs a frame (live camera by default, or a saved image
path), and draws on it: the keep-out, each calibrated goal opening, the computed
STANDOFF point, the approach arrow (standoff -> the gap), and prints the push
heading. Writes /tmp/goal_approach.jpg. This is the "verify perception before
driving" check -- eyeball that each standoff sits inside the field on the
approach side and the arrow points cleanly through the opening.

    python3 test_goal_approach.py            # live frame (camera must be up)
    python3 test_goal_approach.py frame.jpg  # a saved frame
"""
import os
import sys
import numpy as np
import cv2
import boundary


def main():
    if not boundary.load():
        print("no boundary.npz -- run calibrate_boundary.py first")
        return
    if len(sys.argv) > 1:
        frame = cv2.imread(sys.argv[1])
        if frame is None:
            print("could not read", sys.argv[1]); return
    else:
        import time
        from camera import Camera
        cam = Camera().start(); time.sleep(0.5)
        frame, _ = cam.read(); cam.stop()
        if frame is None:
            print("no camera frame -- pass a saved image path instead"); return

    out = boundary.overlay(frame)
    for name, col in (('A', (255, 0, 0)), ('B', (0, 165, 255))):   # A blue, B orange
        appr = boundary.goal_approach(name)
        if appr is None:
            print("goal %s: not calibrated" % name); continue
        (sx, sy), (ax, ay), hd = appr
        print("goal %s: standoff (%.0f,%.0f) -> aim (%.0f,%.0f)  push_heading %.1f deg"
              % (name, sx, sy, ax, ay, hd))
        cv2.circle(out, (int(sx), int(sy)), 10, col, 2)
        cv2.arrowedLine(out, (int(sx), int(sy)), (int(ax), int(ay)), col, 2, tipLength=0.12)
        cv2.putText(out, "standoff " + name, (int(sx) + 10, int(sy) + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'goal_approach.jpg')
    if cv2.imwrite(out_path, out):
        print("wrote", out_path, "  (view it: open '%s')" % out_path)
    else:
        print("FAILED to write", out_path)


if __name__ == '__main__':
    main()
