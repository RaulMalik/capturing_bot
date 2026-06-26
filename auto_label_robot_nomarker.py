"""Auto-label the markerless robot frames via median-background subtraction.

The robot roamed the whole field, so the per-pixel MEDIAN over the frames is the
empty field (the robot sits at any given spot only briefly). Subtract it and the
robot is the one big foreground blob: its bounding box is the 'robot' box, the
blob's long axis is the heading line, and the white cage (front) vs the rest
tells us which end is the scoop-front. We write YOLO-pose labels (the same format
ml/train_robot.py expects), then you correct them in label_robot_nomarker.py.

    python3 auto_label_robot_nomarker.py
    python3 auto_label_robot_nomarker.py --thresh 38 --erode 8

Heading is the least certain part (front vs back), so review every frame after;
a single key flips front/back in the editor.
"""
import os
import glob
import argparse
import cv2
import numpy as np
import boundary

WORKRES = (1280, 720)
WIDTH_RATIO = 0.9    # fall-back box width if the blob bbox is degenerate
WHITE = ((0, 0, 175), (180, 65, 255))   # bright cage (low sat, high val)


def median_bg(files, n=120):
    samp = files[::max(1, len(files) // n)][:n]
    stack = np.stack([cv2.resize(cv2.imread(f), WORKRES) for f in samp])
    return np.median(stack, axis=0).astype(np.uint8), len(samp)


def detect(frame, bg, fieldmask, thresh):
    d = cv2.absdiff(frame, bg).max(2)
    m = cv2.threshold(d, thresh, 255, cv2.THRESH_BINARY)[1]
    if fieldmask is not None:
        m = cv2.bitwise_and(m, fieldmask)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if cv2.contourArea(c) > 250]
    if not cnts:
        return None
    return max(cnts, key=cv2.contourArea)


def label_from_contour(c, frame, w, h):
    """Return (label_str, front_xy, back_xy, bbox, ambiguous)."""
    x, y, bw, bh = cv2.boundingRect(c)
    if len(c) < 5:
        return None
    (ex, ey), (MA, ma), ang = cv2.fitEllipse(c)
    t = np.radians(ang - 90)
    dirv = np.array([np.cos(t), np.sin(t)])
    e1 = np.array([ex, ey]) + 0.5 * MA * dirv
    e2 = np.array([ex, ey]) - 0.5 * MA * dirv
    # which end is the front (white cage)?
    blob = np.zeros(frame.shape[:2], np.uint8)
    cv2.drawContours(blob, [c], -1, 255, -1)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    white = cv2.bitwise_and(cv2.inRange(hsv, *WHITE), blob)
    ys, xs = np.where(white > 0)
    ambiguous = len(xs) < 15
    if ambiguous:
        front, back = e1, e2
    else:
        wc = np.array([xs.mean(), ys.mean()])
        front, back = (e1, e2) if np.linalg.norm(e1 - wc) < np.linalg.norm(e2 - wc) else (e2, e1)
    cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
    lbl = "0 {:.6f} {:.6f} {:.6f} {:.6f} {:.6f} {:.6f} 2 {:.6f} {:.6f} 2\n".format(
        cx, cy, bw / w, bh / h,
        np.clip(front[0] / w, 0, 1), np.clip(front[1] / h, 0, 1),
        np.clip(back[0] / w, 0, 1), np.clip(back[1] / h, 0, 1))
    return lbl, front, back, (x, y, bw, bh), ambiguous


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--img', default=os.path.join('ml', 'robot_nomarker', 'images'))
    ap.add_argument('--thresh', type=int, default=38)
    ap.add_argument('--erode', type=int, default=8, help='shrink field mask to avoid the walls')
    args = ap.parse_args()
    lbl_dir = os.path.join(os.path.dirname(args.img.rstrip('/')), 'labels')
    os.makedirs(lbl_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.img, '*.jpg')))
    if not files:
        print("no images in", args.img)
        return

    bg, ns = median_bg(files)
    cv2.imwrite('/tmp/robot_bg.jpg', bg)
    w, h = WORKRES
    q = boundary.detect_field(bg)
    fieldmask = None
    if q is not None:
        fieldmask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(fieldmask, [q.astype(np.int32).reshape(-1, 1, 2)], 255)
        if args.erode > 0:
            fieldmask = cv2.erode(fieldmask, np.ones((args.erode, args.erode), np.uint8))
    print("median bg from %d frames; field detected: %s" % (ns, q is not None))

    n_ok = n_miss = n_amb = 0
    review = []
    for f in files:
        fr = cv2.resize(cv2.imread(f), WORKRES)
        c = detect(fr, bg, fieldmask, args.thresh)
        if c is None:
            n_miss += 1
            continue
        res = label_from_contour(c, fr, w, h)
        if res is None:
            n_miss += 1
            continue
        lbl, front, back, (x, y, bw, bh), amb = res
        with open(os.path.join(lbl_dir, os.path.splitext(os.path.basename(f))[0] + '.txt'), 'w') as fh:
            fh.write(lbl)
        n_ok += 1
        n_amb += int(amb)
        if len(review) < 12 and (len(review) < 6 or amb):   # show some normal + some ambiguous
            out = fr.copy()
            cv2.rectangle(out, (x, y), (x + bw, y + bh), (0, 255, 255), 2)
            cv2.arrowedLine(out, tuple(back.astype(int)), tuple(front.astype(int)), (255, 0, 255), 3)
            cv2.circle(out, tuple(front.astype(int)), 6, (0, 255, 0), -1)   # FRONT green
            cv2.circle(out, tuple(back.astype(int)), 6, (0, 0, 255), -1)    # BACK red
            review.append(cv2.resize(out, (480, 270)))

    if review:
        rows = [np.hstack(review[i:i + 3]) for i in range(0, len(review) - len(review) % 3, 3)]
        if rows:
            cv2.imwrite('/tmp/autolabel_review.jpg', np.vstack(rows))
    print("labelled %d / %d  (missed %d, ambiguous heading %d)" % (n_ok, len(files), n_miss, n_amb))
    print("review: /tmp/autolabel_review.jpg   (FRONT=green, BACK=red)")
    print("next: review/correct in  python3 label_robot_nomarker.py")


if __name__ == '__main__':
    main()
