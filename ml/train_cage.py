"""Train the 'ball in cage' classifier: empty / white / orange.

Crops the cage region from every collected frame (ml/cage_cls/frames + labels.csv,
using the tuned box in crop.npz and the markerless heading), splits train/val, and
trains a YOLO11n classifier on the crops. Copies the best weights to ml/cage.pt,
which servo's capture confirm loads.

    python3 -m ml.train_cage                 # 60 epochs, imgsz 128
"""
import os
import sys
import shutil
import argparse

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import servo

HERE = os.path.dirname(os.path.abspath(__file__))
CAGE = os.path.join(HERE, 'cage_cls')
FRAMES = os.path.join(CAGE, 'frames')
DATA = os.path.join(CAGE, 'dataset')
SIZE = 128


def crop_region(frame, bu, bv, th, fwd, lat, hd, hw, size=SIZE):
    """The cage crop, robot-frame normalised (same as collect_cage's preview)."""
    fh = servo.forward_heading(th)
    a = np.radians(fh)
    c, s = np.cos(a), np.sin(a)
    cor = np.array([(bu + (fwd + df) * c - (lat + dl) * s, bv + (fwd + df) * s + (lat + dl) * c)
                    for df, dl in ((-hd, -hw), (hd, -hw), (hd, hw), (-hd, hw))], np.float32)
    M = cv2.getPerspectiveTransform(cor, np.float32([[0, 0], [size, 0], [size, size], [0, size]]))
    return cv2.warpPerspective(frame, M, (size, size))


def build_dataset(val_frac=0.15):
    d = np.load(os.path.join(CAGE, 'crop.npz'))
    fwd, lat, hd, hw = float(d['fwd']), float(d['lat']), float(d['hd']), float(d['hw'])
    rows = [l.strip().split(',') for l in open(os.path.join(CAGE, 'labels.csv'))
            if len(l.strip().split(',')) == 5]
    if os.path.exists(DATA):
        shutil.rmtree(DATA)
    stride = max(int(round(1 / val_frac)), 2)
    per_label, counts, dropped = {}, {}, 0
    for r in rows:
        name, label = r[0], r[1]
        bu, bv, th = float(r[2]), float(r[3]), float(r[4])
        im = cv2.imread(os.path.join(FRAMES, name))
        if im is None:
            continue
        crop = crop_region(im, bu, bv, th, fwd, lat, hd, hw)
        if crop.mean() < 18:                          # drop near-black shadow/edge glitches
            dropped += 1
            continue
        i = per_label.get(label, 0)
        per_label[label] = i + 1
        split = 'val' if i % stride == 0 else 'train'
        out = os.path.join(DATA, split, label)
        os.makedirs(out, exist_ok=True)
        cv2.imwrite(os.path.join(out, name), crop)
        counts[(split, label)] = counts.get((split, label), 0) + 1
    print("dataset:", {f"{k[0]}/{k[1]}": v for k, v in sorted(counts.items())},
          "| dropped dark:", dropped)
    return DATA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--imgsz', type=int, default=SIZE)
    args = ap.parse_args()

    data = build_dataset()
    from ultralytics import YOLO
    model = YOLO('yolo11n-cls.pt')                     # downloads if missing
    model.train(data=data, epochs=args.epochs, imgsz=args.imgsz, device='mps',
                project=os.path.join(HERE, 'runs'), name='cage', exist_ok=True,
                # the crop is orientation-normalised, so NO flips/rotations -- they'd
                # invent views that never occur. Vary lighting only.
                fliplr=0.0, flipud=0.0, degrees=0.0, hsv_v=0.4)
    best = os.path.join(HERE, 'runs', 'cage', 'weights', 'best.pt')
    if os.path.exists(best):
        shutil.copy(best, os.path.join(HERE, 'cage.pt'))
        print("copied best -> ml/cage.pt")
    else:
        print("WARNING: best.pt not found at", best)


if __name__ == '__main__':
    main()
