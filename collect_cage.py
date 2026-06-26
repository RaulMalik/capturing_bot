"""Teleop collector for the 'ball in cage' classifier.

Drive the robot around (WASD) with a ball sitting in the cage and record frames,
labelled by what's in the cage. We save the FULL frame + the robot pose each time
(ml/cage_cls/frames/ + labels.csv), plus the cage-crop BOX (crop.npz), so the cage
region is cut -- and re-cut if needed -- at training time. Collect ~200 each of
white-in-cage, orange-in-cage, AND empty (no ball), in varied spots/angles/light.

FIRST: put a ball in the cage and adjust the box (f/v, +/-) until the live PREVIEW
(top-right) is centred on the ball / cage interior. Then record.

Controls (the window must have focus):
    w / x        drive forward / backward
    a / d        turn left / right
    space        stop the motors
    1 / 2 / 3    set the label: empty / white / orange
    f / v        move the cage box forward / back
    + / -        grow / shrink the cage box
    s            toggle RECORDING (autosaves ~4 frames/sec while you drive)
    q            stop + quit

    python3 collect_cage.py
"""
import os
import time
import socket
socket.setdefaulttimeout(15)

import numpy as np
import cv2

import servo
import robot_detect
from bot import Bot
from camera import Camera
from perception import PoseEstimator
from ml.detect_ml import warmup

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'ml', 'cage_cls')
FRAMES = os.path.join(OUT, 'frames')
LABELS = os.path.join(OUT, 'labels.csv')
CROP = os.path.join(OUT, 'crop.npz')
SPEED, TURN = 18, 16
SAVE_DT = 0.25                          # seconds between autosaves while recording
MOVE_GATE = 6.0                         # px: only autosave if the bot moved this much
PREVIEW = 140                           # preview crop is PREVIEW x PREVIEW px


def box_corners(bu, bv, fh, fwd, lat, hd, hw):
    """4 image-space corners of the cage box (rotated to the robot heading), in a
    fixed order: back-left, front-left, front-right, back-right."""
    a = np.radians(fh); c, s = np.cos(a), np.sin(a)
    return np.array([(bu + (fwd + df) * c - (lat + dl) * s,
                      bv + (fwd + df) * s + (lat + dl) * c)
                     for df, dl in ((-hd, -hw), (hd, -hw), (hd, hw), (-hd, hw))], np.float32)


def warp_crop(frame, corners, size=PREVIEW):
    dst = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
    M = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(frame, M, (size, size))


def main():
    os.makedirs(FRAMES, exist_ok=True)
    n = len([f for f in os.listdir(FRAMES) if f.endswith('.jpg')])
    lf = open(LABELS, 'a')
    bot = Bot(); cam = Camera().start(); pe = PoseEstimator()
    time.sleep(0.5); warmup()
    if servo.USE_MARKERLESS:
        robot_detect.warmup()
    servo.load_cage()
    # cage box (tune live). Start a bit back from the calibrated ball spot, on the cage.
    cf, lat, hd, hw = max(70.0, servo.CAGE_FWD - 25), servo.CAGE_LAT, 55.0, 50.0
    if os.path.exists(CROP):
        d = np.load(CROP); cf, lat, hd, hw = float(d['fwd']), float(d['lat']), float(d['hd']), float(d['hw'])
    print("collect_cage: position the box on the cage (f/v +/-), then s to record. q quits.")

    def save_crop():
        np.savez(CROP, fwd=cf, lat=lat, hd=hd, hw=hw)

    label, recording = 'white', False
    motion = (0, 0); last_motion = None
    last_save_t = 0.0; last_save_xy = None
    counts = {'empty': 0, 'white': 0, 'orange': 0}
    try:
        while True:
            frame, _ = cam.read()
            if frame is None:
                continue
            pose = servo.bot_pose(frame, pe)
            disp = frame.copy()
            if pose:
                bu, bv, th = pose; fh = servo.forward_heading(th)
                a = np.radians(fh)
                corners = box_corners(bu, bv, fh, cf, lat, hd, hw)
                cv2.polylines(disp, [corners.astype(np.int32)], True, (255, 180, 0), 3)
                cv2.arrowedLine(disp, (int(bu), int(bv)),
                                (int(bu + 90 * np.cos(a)), int(bv + 90 * np.sin(a))), (0, 255, 0), 3)
                crop = warp_crop(frame, corners)
                disp[10:10 + PREVIEW, disp.shape[1] - PREVIEW - 10:disp.shape[1] - 10] = crop  # preview
            hud = "label=%s REC=%s  e:%d w:%d o:%d  box fwd=%.0f hd=%.0f hw=%.0f  pose=%s" % (
                label.upper(), "ON" if recording else "off", counts['empty'], counts['white'],
                counts['orange'], cf, hd, hw, "ok" if pose else "LOST")
            cv2.putText(disp, hud, (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
            cv2.putText(disp, hud, (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255) if recording else (0, 255, 255), 2)
            cv2.imshow('collect_cage', cv2.resize(disp, (1280, 720)))

            if recording and pose:
                bu, bv, th = pose
                moved = last_save_xy is None or np.hypot(bu - last_save_xy[0], bv - last_save_xy[1]) > MOVE_GATE
                if moved and (time.time() - last_save_t) > SAVE_DT:
                    name = "%s_%05d.jpg" % (label, n)
                    cv2.imwrite(os.path.join(FRAMES, name), frame)
                    lf.write("%s,%s,%.2f,%.2f,%.2f\n" % (name, label, bu, bv, th)); lf.flush()
                    counts[label] += 1; n += 1
                    last_save_t = time.time(); last_save_xy = (bu, bv)

            k = cv2.waitKey(20) & 0xFF
            if k == ord('q'):
                break
            elif k == ord('w'):
                motion = (SPEED, SPEED)
            elif k == ord('x'):
                motion = (-SPEED, -SPEED)
            elif k == ord('a'):
                motion = (-TURN, TURN)
            elif k == ord('d'):
                motion = (TURN, -TURN)
            elif k == ord(' '):
                motion = (0, 0)
            elif k == ord('1'):
                label = 'empty'
            elif k == ord('2'):
                label = 'white'
            elif k == ord('3'):
                label = 'orange'
            elif k == ord('f'):
                cf += 5; save_crop()
            elif k == ord('v'):
                cf -= 5; save_crop()
            elif k in (ord('+'), ord('=')):
                hd += 4; hw += 4; save_crop()
            elif k == ord('-'):
                hd = max(20, hd - 4); hw = max(20, hw - 4); save_crop()
            elif k == ord('s'):
                recording = not recording
                if recording:
                    save_crop()
            if motion != last_motion:
                bot.drive(*motion); last_motion = motion
    finally:
        save_crop()
        bot.stop(); bot.close(); cam.stop(); lf.close()
        cv2.destroyAllWindows()
        print("done. totals -> empty:%d white:%d orange:%d  (frames in %s, box in %s)" % (
            counts['empty'], counts['white'], counts['orange'], FRAMES, CROP))


if __name__ == '__main__':
    main()
