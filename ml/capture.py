"""Capture training frames from the overhead camera.

Run this with the field set up the way it will be during the competition.
Move balls around between shots, vary their count and position, include the
bot in some frames and not others, and capture a few with shadows / glare so
the model learns to ignore them.

    python3 -m ml.capture                 # press SPACE to save, q to quit
    python3 -m ml.capture --interval 1.0  # auto-save one frame per second

Frames land in ml/dataset/images/ as jpgs. Next step: ml/autolabel.py
"""
import os
import sys
import time
import argparse
import cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from camera import Camera

OUT_DIR = os.path.join(os.path.dirname(__file__), 'dataset', 'images')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--interval', type=float, default=0.0,
                    help='seconds between auto-saves; 0 = manual (SPACE)')
    ap.add_argument('--prefix', default='f', help='filename prefix')
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    existing = len([f for f in os.listdir(OUT_DIR) if f.endswith('.jpg')])
    n = existing
    cam = Camera().start()
    print("saving to {} (already have {} frames)".format(OUT_DIR, existing))
    print("SPACE = save, q = quit" if args.interval == 0 else
          "auto-saving every {}s, q = quit".format(args.interval))

    last_save = 0.0
    try:
        while True:
            frame, ts = cam.read()
            if frame is None:
                continue
            disp = cv2.resize(frame, (1280, 720))
            cv2.putText(disp, "saved: {}".format(n - existing), (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow('capture', disp)

            save = False
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if args.interval == 0:
                save = key == ord(' ')
            else:
                save = (time.time() - last_save) >= args.interval

            if save:
                path = os.path.join(OUT_DIR, "{}_{:04d}.jpg".format(args.prefix, n))
                cv2.imwrite(path, frame)
                n += 1
                last_save = time.time()
                print("saved", path)
    finally:
        cam.stop()
        cv2.destroyAllWindows()
        print("captured {} new frames ({} total)".format(n - existing, n))


if __name__ == '__main__':
    main()
