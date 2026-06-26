"""Live perception viewer -- see exactly what the robot sees, in real time.

Draws, every frame, on a live window:
  - every ball detection: colour, confidence, and TARGET-VALIDITY (green=would be
    chased, grey=off-field e.g. scored out the goal, red=on the cross),
  - the ball the collector would pick next (red ring = nearest valid to the bot),
  - the robot: detection box, centre, scoop-forward heading arrow, scoop front,
  - the keep-out (walls + cross + carved goal openings) and both goal approaches.

No driving and NO bot connection needed -- pose is markerless from the camera, so
just point the camera at the field (with the robot + balls in it) and run this. Use
it to check detection / heading / barriers, and press 's' to save a frame to share.

    python3 live_view.py        # q = quit, s = save snapshot to live_snapshot.jpg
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
from ml.detect_ml import find_balls_px, warmup

HERE = os.path.dirname(os.path.abspath(__file__))


def ball_status(b):
    """Mirror collect_all's reachable(): (label, colour) for this ball."""
    if boundary.ready():
        if not boundary.in_field(b['u'], b['v']):
            return 'off-field', (130, 130, 130)
        if boundary.on_cross(b['u'], b['v']):
            return 'on-cross', (0, 0, 255)
    return 'target', (0, 255, 0)


def main():
    if not boundary.load():
        print("no boundary.npz -- run calibrate_boundary.py first")
        return
    cam = Camera().start()
    pe = PoseEstimator()
    time.sleep(0.5)
    warmup()
    if servo.USE_MARKERLESS:
        robot_detect.warmup()
    print("live view: q = quit, s = save snapshot")

    n, fps, fps_t = 0, 0.0, time.time()
    while True:
        frame, _ = cam.read()
        if frame is None:
            continue
        out = boundary.overlay(frame)                       # keep-out + cross + goals

        for name in ('A', 'B'):                             # goal approaches
            appr = boundary.goal_approach(name)
            if appr:
                (sx, sy), (ax, ay), _ = appr
                cv2.circle(out, (int(sx), int(sy)), 8, (0, 255, 255), 2)
                cv2.arrowedLine(out, (int(sx), int(sy)), (int(ax), int(ay)),
                                (0, 255, 255), 2, tipLength=0.12)

        pose = servo.bot_pose(frame, pe)                    # robot pose (markerless)
        bu = bv = None
        if pose:
            bu, bv, th = pose
            fh = np.radians(servo.forward_heading(th))
            if servo._last_box is not None:
                x1, y1, x2, y2 = servo._last_box
                cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 2)
            cv2.circle(out, (int(bu), int(bv)), 8, (0, 255, 0), -1)
            cv2.arrowedLine(out, (int(bu), int(bv)),
                            (int(bu + 120 * np.cos(fh)), int(bv + 120 * np.sin(fh))),
                            (0, 255, 0), 3)
            if servo._last_front is not None:
                cv2.circle(out, (int(servo._last_front[0]), int(servo._last_front[1])), 7, (0, 255, 0), 2)

        balls = find_balls_px(frame)                        # the trained detector
        valid = []
        for b in balls:
            label, col = ball_status(b)
            if label == 'target':
                valid.append(b)
            cv2.circle(out, (int(b['u']), int(b['v'])), int(max(b['r'], 10)), col, 2)
            cv2.putText(out, "%s %.2f %s" % (b['color'][0].upper(), b['conf'], label),
                        (int(b['u']) + 12, int(b['v']) - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)

        if pose and valid:                                  # the one it'd chase next
            oranges = [b for b in valid if b['color'] == 'orange']
            pool = oranges if oranges else valid            # orange VIP first, like collect_all
            tgt = min(pool, key=lambda b: np.hypot(b['u'] - bu, b['v'] - bv))
            cv2.circle(out, (int(tgt['u']), int(tgt['v'])), 24, (0, 0, 255), 3)
            cv2.line(out, (int(bu), int(bv)), (int(tgt['u']), int(tgt['v'])), (0, 0, 255), 1)

        n += 1
        if time.time() - fps_t > 0.5:
            fps, n, fps_t = n / (time.time() - fps_t), 0, time.time()
        hud = "balls %d   target-able %d   pose %s   %.0f fps" % (
            len(balls), len(valid), 'OK' if pose else 'LOST', fps)
        cv2.putText(out, hud, (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6)
        cv2.putText(out, hud, (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

        cv2.imshow('live perception', cv2.resize(out, (1280, 720)))
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        if k == ord('s'):
            p = os.path.join(HERE, 'live_snapshot.jpg')
            cv2.imwrite(p, out)
            print("saved", p)
    cam.stop()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
