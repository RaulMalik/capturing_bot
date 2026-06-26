"""Auto-label the robot (box + heading keypoints) from the ArUco marker.

For every frame we detect the marker, then derive a YOLO-pose label:
  - one 'robot' box (geometry fixed in the marker's frame)
  - keypoint 0 = scoop-front, keypoint 1 = back  (their vector = heading)

This bootstraps a markerless robot detector: the marker provides the labels,
the trained pose model then gives robot position + heading without it.

    python3 -m ml.autolabel_robot           # label all frames
    python3 -m ml.autolabel_robot --review   # draw labels back for a visual check
"""
import os
import sys
import glob
import argparse
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from perception import PoseEstimator

DATA = os.path.join(os.path.dirname(__file__), 'robot_dataset')
IMG_DIR = os.path.join(DATA, 'images')
LBL_DIR = os.path.join(DATA, 'labels')

# Robot box + keypoints in units of the marker side length (tuned visually).
FRONT, BACK, HALFW = 1.5, 0.8, 0.9


def robot_label(frame, pe):
    """Return (bbox_xyxy, kp_front, kp_back) in pixels, or None."""
    c = pe._find_corners(frame)
    if c is None:
        return None
    center = c.mean(axis=0)
    top_mid = (c[0] + c[1]) / 2
    s = sum(np.linalg.norm(c[i] - c[(i+1) % 4]) for i in range(4)) / 4.0
    fdir = center - top_mid
    fdir = fdir / (np.linalg.norm(fdir) + 1e-6)     # scoop-forward unit
    lat = np.array([-fdir[1], fdir[0]])
    corners = np.array([center + a*s*fdir + b*s*lat
                        for a in (FRONT, -BACK) for b in (HALFW, -HALFW)])
    x1, y1 = corners.min(0)
    x2, y2 = corners.max(0)
    return (x1, y1, x2, y2), center + FRONT*s*fdir, center - BACK*s*fdir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--review', action='store_true')
    args = ap.parse_args()
    os.makedirs(LBL_DIR, exist_ok=True)
    pe = PoseEstimator()
    imgs = sorted(glob.glob(os.path.join(IMG_DIR, '*.jpg')))

    if args.review:
        idxs = [int(len(imgs)*f) for f in (0.05, 0.2, 0.4, 0.55, 0.7, 0.9)]
        tiles = []
        for i in idxs:
            f = cv2.imread(imgs[i])
            h, w = f.shape[:2]
            txt = os.path.join(LBL_DIR, os.path.splitext(os.path.basename(imgs[i]))[0] + '.txt')
            if os.path.exists(txt):
                p = open(txt).read().split()
                cx, cy, bw, bh = [float(x) for x in p[1:5]]
                fx, fy = float(p[5])*w, float(p[6])*h
                bx, by = float(p[8])*w, float(p[9])*h
                cv2.rectangle(f, (int((cx-bw/2)*w), int((cy-bh/2)*h)),
                              (int((cx+bw/2)*w), int((cy+bh/2)*h)), (0, 255, 255), 3)
                cv2.arrowedLine(f, (int(bx), int(by)), (int(fx), int(fy)), (255, 0, 255), 3)
            tiles.append(cv2.resize(f, (480, 270)))
        montage = np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6])])
        cv2.imwrite('/tmp/robot_labels.jpg', montage)
        print("saved /tmp/robot_labels.jpg")
        return

    labeled = skipped = 0
    for path in imgs:
        f = cv2.imread(path)
        h, w = f.shape[:2]
        g = robot_label(f, pe)
        txt = os.path.join(LBL_DIR, os.path.splitext(os.path.basename(path))[0] + '.txt')
        if g is None:
            skipped += 1
            # no marker: write empty label so the image is a valid negative
            open(txt, 'w').close()
            continue
        (x1, y1, x2, y2), kf, kb = g
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        cx, cy = (x1+x2)/2/w, (y1+y2)/2/h
        bw, bh = (x2-x1)/w, (y2-y1)/h
        with open(txt, 'w') as fh:
            fh.write("0 {:.6f} {:.6f} {:.6f} {:.6f} {:.6f} {:.6f} 2 {:.6f} {:.6f} 2\n".format(
                cx, cy, bw, bh,
                np.clip(kf[0]/w, 0, 1), np.clip(kf[1]/h, 0, 1),
                np.clip(kb[0]/w, 0, 1), np.clip(kb[1]/h, 0, 1)))
        labeled += 1
    print("labeled {} frames, {} had no marker (written as empty negatives)".format(labeled, skipped))


if __name__ == '__main__':
    main()
