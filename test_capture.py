"""Live single-ball capture test -- verify capture in isolation.

Put ONE ball on the field, then run. It finds the ball and captures it: if the
ball is near a wall it uses the PERPENDICULAR flush approach (drive straight at
the wall, never at an angle), otherwise the normal approach + commit capture.
Either way the cage classifier (ml/cage.pt) confirms CAUGHT/MISSED. No delivery.

Every control-loop frame of the whole drive is dumped (exact frame + heading +
tracked ball + lateral-error line + the wheel command) to capture_dbg/, and a
sampled overview to capture_dbg_sheet.jpg, to diagnose approach steering --
'turn=L-R' flipping sign frame to frame means the bot is swerving. Also records
the threaded overview to capture_sequence.jpg + capture.mp4.

Place a ball pressed against a wall to exercise the wall-ball flush path.

    python3 test_capture.py          # nearest ball
    python3 test_capture.py orange   # nearest orange ball
"""
import os
import sys
import glob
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
from record import Recorder

HERE = os.path.dirname(os.path.abspath(__file__))
DBG_DIR = os.path.join(HERE, 'capture_dbg')


def _dbg_sheet(cols=6, maxcells=36, cell_w=320):
    """Tile a sample of the per-loop capture frames into one reviewable image."""
    paths = sorted(glob.glob(os.path.join(DBG_DIR, '*.jpg')))
    if not paths:
        print("no capture_dbg frames")
        return
    sel = paths if len(paths) <= maxcells else \
        [paths[int(k)] for k in np.linspace(0, len(paths) - 1, maxcells).round().astype(int)]
    cells = []
    for p in sel:
        im = cv2.imread(p)
        if im is None:
            continue
        h, w = im.shape[:2]
        cell = cv2.resize(im, (cell_w, int(h * cell_w / w)))
        cv2.putText(cell, os.path.basename(p)[:4], (8, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cells.append(cell)
    ch, cw = cells[0].shape[:2]
    rows = []
    for r in range(0, len(cells), cols):
        row = cells[r:r + cols]
        while len(row) < cols:
            row.append(np.zeros((ch, cw, 3), np.uint8))
        rows.append(np.hstack(row))
    out = os.path.join(HERE, 'capture_dbg_sheet.jpg')
    cv2.imwrite(out, np.vstack(rows))
    print("capture-dbg: %d frames in %s -> sheet %s (sampled %d)"
          % (len(paths), DBG_DIR, out, len(cells)))


def main():
    want = sys.argv[1].lower() if len(sys.argv) > 1 else None
    boundary.load()
    servo.apply_camera_scale()       # scale capture geometry + cage crop to THIS camera's px/cm
    bot = Bot(); cam = Camera().start(); pe = PoseEstimator()
    rec = None
    try:
        time.sleep(0.6); warmup()
        from ml import cage_detect
        cage_detect.warmup()
        if servo.USE_MARKERLESS:
            robot_detect.warmup()
        bot.scoop_reset(); bot.scoop_to(0, 40); time.sleep(0.5)   # arm down to start

        frame, _ = cam.read()
        pose = servo.bot_pose(frame, pe)
        if pose is None:
            print("no robot pose -- check the camera/lighting"); return
        bu, bv, _ = pose
        balls = [b for b in find_balls_px(frame)
                 if (want is None or b['color'] == want)
                 and (not boundary.ready() or boundary.in_field(b['u'], b['v']))]
        if not balls:
            print("no ball seen in the field -- place one in front of the robot"); return
        tgt = min(balls, key=lambda b: np.hypot(b['u'] - bu, b['v'] - bv))
        servo._last_target = (tgt['u'], tgt['v'], tgt['color'])
        print("target %s (%.0f,%.0f)" % (tgt['color'], tgt['u'], tgt['v']))

        rec = Recorder(cam, tag='capture').start()
        servo.capture_debug(DBG_DIR)             # dump every control-loop frame of the drive
        servo.DELIVER_PHASE = 'approach'
        # wall ball -> perpendicular flush approach; None means it isn't a wall ball
        caught = servo.capture_wall_ball(bot, cam, pe, tgt['color'], (tgt['u'], tgt['v']))
        if caught is None:
            ok, uv = servo.servo_to_ball(bot, cam, pe, tgt['color'], (tgt['u'], tgt['v']), timeout=25.0)
            if not ok:
                print("=== approach failed ==="); return
            servo.DELIVER_PHASE = 'arm-up'
            bot.scoop_to(180, speed=60); time.sleep(0.9)
            servo.DELIVER_PHASE = 'capture'
            caught = servo.capture(bot, cam, pe, tgt['color'], uv)
        servo.DELIVER_PHASE = 'done'
        print("=== capture result: %s ===" % ("CAUGHT" if caught else "MISSED"))
    finally:
        servo.capture_debug(None)                # stop dumping
        if rec is not None:
            print("recording ->", rec.stop())
        _dbg_sheet()
        bot.stop(); bot.scoop_to(0, 40); time.sleep(1.2)   # let the arm finish lowering
        bot.close(); cam.stop()


if __name__ == '__main__':
    main()
