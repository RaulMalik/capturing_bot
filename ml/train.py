"""Train the ball detector (YOLO11-nano) on Apple Silicon (MPS).

Pipeline:  ml.capture -> ml.autolabel (+correct) -> ml.train

It splits the labelled frames into train/val, writes the dataset yaml with
absolute paths, trains a nano model on the GPU (device='mps'), and copies the
best weights to ml/golfbot.pt where detect_ml.py looks for them. It also
exports ONNX for a portable, dependency-light inference path.

    python3 -m ml.train                       # defaults: 100 epochs, imgsz 1280
    python3 -m ml.train --epochs 60 --imgsz 960

Ping-pong balls are small in a 1080p overhead frame, so imgsz is kept high
(1280) for small-object recall. Drop it if training is too slow.
"""
import os
import sys
import glob
import shutil
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'dataset')
IMG_DIR = os.path.join(DATA, 'images')
LBL_DIR = os.path.join(DATA, 'labels')


SNAP = os.path.join(DATA, '_snapshot')   # frozen copy used for the actual run


def build_split(val_frac=0.15):
    """Snapshot the labelled data into a frozen dir and write train/val lists.

    We copy images+labels into _snapshot/ and train from there so you can keep
    editing ml/dataset (delete frames, fix boxes) while a run is in progress
    without pulling files out from under the dataloader. Each run rebuilds the
    snapshot from the current labels.
    """
    images = sorted(glob.glob(os.path.join(IMG_DIR, '*.jpg')))
    labelled = []
    for img in images:
        lbl = os.path.join(LBL_DIR, os.path.splitext(os.path.basename(img))[0] + '.txt')
        if os.path.exists(lbl):
            labelled.append((img, lbl))
    if not labelled:
        raise SystemExit("no labelled images found. run ml.capture then ml.autolabel")

    snap_img = os.path.join(SNAP, 'images')
    snap_lbl = os.path.join(SNAP, 'labels')
    if os.path.exists(SNAP):
        shutil.rmtree(SNAP)
    os.makedirs(snap_img)
    os.makedirs(snap_lbl)

    # Deterministic split: every Nth frame to val (no random, reproducible).
    stride = max(int(round(1 / val_frac)), 2)
    train, val = [], []
    for i, (img, lbl) in enumerate(labelled):
        base = os.path.basename(img)
        dst_img = os.path.join(snap_img, base)
        shutil.copy(img, dst_img)
        shutil.copy(lbl, os.path.join(snap_lbl, os.path.basename(lbl)))
        (val if i % stride == 0 else train).append(dst_img)
    with open(os.path.join(DATA, 'train.txt'), 'w') as f:
        f.write('\n'.join(train) + '\n')
    with open(os.path.join(DATA, 'val.txt'), 'w') as f:
        f.write('\n'.join(val) + '\n')
    print("snapshot: {} train / {} val (of {} labelled) frozen in {}".format(
        len(train), len(val), len(labelled), SNAP))
    return len(train), len(val)


def write_yaml():
    path = os.path.join(HERE, 'dataset.yaml')
    with open(path, 'w') as f:
        f.write("path: {}\n".format(DATA))
        f.write("train: train.txt\n")
        f.write("val: val.txt\n")
        f.write("names:\n  0: white\n  1: orange\n")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--imgsz', type=int, default=1280)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--model', default=os.path.join(HERE, 'yolo11n.pt'),
                    help='base weights to fine-tune (downloaded if missing)')
    args = ap.parse_args()

    build_split()
    yaml_path = write_yaml()

    from ultralytics import YOLO
    model = YOLO(args.model)
    results = model.train(
        data=yaml_path,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device='mps',
        project=os.path.join(HERE, 'runs'),
        name='balls',
        exist_ok=True,
        patience=25,
        # Overhead camera is fixed: no vertical flips, modest aug.
        flipud=0.0, fliplr=0.5, degrees=180, hsv_v=0.4,
    )

    best = os.path.join(HERE, 'runs', 'balls', 'weights', 'best.pt')
    if os.path.exists(best):
        shutil.copy(best, os.path.join(HERE, 'golfbot.pt'))
        print("copied best weights -> ml/golfbot.pt")
        YOLO(best).export(format='onnx', imgsz=args.imgsz)
        print("exported ONNX next to best.pt")
    else:
        print("WARNING: best.pt not found at", best)


if __name__ == '__main__':
    main()
