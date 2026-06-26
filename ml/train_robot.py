"""Train the markerless robot detector (YOLO11n-pose) on Apple Silicon.

Pipeline: collect frames (teleop_collect) -> ml.autolabel_robot -> ml.train_robot

Outputs a pose model that gives, per frame, the robot's bounding box plus two
keypoints (scoop-front, back) whose vector is the heading. Copies best weights
to ml/robot.pt where the controller will load them.

    python3 -m ml.train_robot                 # 80 epochs, imgsz 960
    python3 -m ml.train_robot --epochs 60
"""
import os
import sys
import glob
import shutil
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))


def build_split(data, val_frac=0.15):
    img_dir = os.path.join(data, 'images')
    lbl_dir = os.path.join(data, 'labels')
    snap = os.path.join(data, '_snapshot')
    imgs = sorted(glob.glob(os.path.join(img_dir, '*.jpg')))
    pairs = [(i, os.path.join(lbl_dir, os.path.splitext(os.path.basename(i))[0] + '.txt'))
             for i in imgs]
    pairs = [(i, l) for i, l in pairs if os.path.exists(l)]
    if not pairs:
        raise SystemExit("no labels in {}. label the frames first".format(lbl_dir))
    if os.path.exists(snap):
        shutil.rmtree(snap)
    os.makedirs(os.path.join(snap, 'images'))
    os.makedirs(os.path.join(snap, 'labels'))
    stride = max(int(round(1 / val_frac)), 2)
    train, val = [], []
    for k, (img, lbl) in enumerate(pairs):
        dst = os.path.join(snap, 'images', os.path.basename(img))
        shutil.copy(img, dst)
        shutil.copy(lbl, os.path.join(snap, 'labels', os.path.basename(lbl)))
        (val if k % stride == 0 else train).append(dst)
    open(os.path.join(data, 'train.txt'), 'w').write('\n'.join(train) + '\n')
    open(os.path.join(data, 'val.txt'), 'w').write('\n'.join(val) + '\n')
    print("snapshot: {} train / {} val (of {} labelled)".format(len(train), len(val), len(pairs)))


def write_yaml(data):
    path = os.path.join(HERE, 'robot.yaml')
    with open(path, 'w') as f:
        f.write("path: {}\n".format(data))
        f.write("train: train.txt\nval: val.txt\n")
        f.write("kpt_shape: [2, 3]\nflip_idx: [0, 1]\n")
        f.write("names:\n  0: robot\n")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(HERE, 'robot_dataset'),
                    help='dataset dir with images/ + labels/ (e.g. ml/robot_nomarker)')
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--imgsz', type=int, default=960)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--model', default=os.path.join(HERE, 'yolo11n-pose.pt'))
    args = ap.parse_args()

    data = os.path.abspath(args.data)
    build_split(data)
    yaml_path = write_yaml(data)
    from ultralytics import YOLO
    model = YOLO(args.model)
    model.train(data=yaml_path, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device='mps', project=os.path.join(HERE, 'runs'), name='robot',
                exist_ok=True, patience=20,
                fliplr=0.0, degrees=180, translate=0.1, scale=0.4, hsv_v=0.4)
    best = os.path.join(HERE, 'runs', 'robot', 'weights', 'best.pt')
    if os.path.exists(best):
        shutil.copy(best, os.path.join(HERE, 'robot.pt'))
        print("copied best weights -> ml/robot.pt")
    else:
        print("WARNING: best.pt not found")


if __name__ == '__main__':
    main()
