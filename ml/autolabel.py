"""Bootstrap YOLO labels from the existing classical detector.

Rather than hand-drawing every box, we run the current HSV+blob detector over
the captured frames and write its detections as YOLO-format labels. You then
only have to *correct* mistakes (add missed balls, delete walls/reflections it
caught) in a labeller, which is far faster than labelling from scratch.

    python3 -m ml.autolabel            # write labels for every image
    python3 -m ml.autolabel --review   # eyeball boxes, d=delete-bad frame
    python3 -m ml.autolabel --edit     # full editor: click/drag to fix boxes

Label format (one .txt per image, YOLO):  class cx cy w h   (all normalized)
Classes:  0 = white, 1 = orange   (see ml/dataset.yaml)

After correcting, run ml/train.py.
"""
import os
import sys
import argparse
import glob
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detect_balls import find_balls, build_field_mask
from perception import PoseEstimator
import robot_detect      # markerless bot, to mask it out of the ball labels

DATA = os.path.join(os.path.dirname(__file__), 'dataset')
IMG_DIR = os.path.join(DATA, 'images')
LBL_DIR = os.path.join(DATA, 'labels')
CLASS_ID = {'white': 0, 'orange': 1}
MIN_BOX_PX = 18   # floor on box size so tiny blobs still get a usable box


def label_one(frame, pose_est, robot_box=None):
    """Return list of (class_id, cx, cy, w, h) normalized for one frame.
    Detections inside robot_box (the markerless bot) are dropped -- the white LEGO
    body otherwise reads as white balls and bloats the correction pass."""
    h, w = frame.shape[:2]
    p = pose_est.pose(frame)
    bot_px = p[3] if p else None
    field_mask = build_field_mask(frame.shape, bot_px)
    balls, _, _ = find_balls(frame, field_mask)
    if robot_box is not None:
        x1, y1, x2, y2 = robot_box
        m = 14
        balls = [b for b in balls
                 if not (x1 - m <= b['px'][0] <= x2 + m and y1 - m <= b['px'][1] <= y2 + m)]
    # There is only ever one orange (VIP) ball in play, so keep just the most
    # ball-like orange detection (largest radius) and drop any stray fragments.
    oranges = [b for b in balls if b['color'] == 'orange']
    if oranges:
        best = max(oranges, key=lambda b: b['r'])
        balls = [b for b in balls if b['color'] != 'orange'] + [best]
    out = []
    for b in balls:
        cx, cy = b['px']
        side = max(b['r'] * 2, MIN_BOX_PX)
        out.append((CLASS_ID[b['color']],
                    cx / w, cy / h, side / w, side / h))
    return out


def label_one_ml(frame, conf, robot_box=None):
    """Bootstrap boxes from the TRAINED model (golfbot.pt) instead of the classical
    detector -- far better on new/varied frames (different floor, a person, glare).
    It detects spread-out balls well; you only fix the clustered misses by hand.
    Detections inside robot_box (the markerless bot) are dropped."""
    from ml.detect_ml import find_balls_px
    h, w = frame.shape[:2]
    balls = find_balls_px(frame, conf=conf)
    if robot_box is not None:
        x1, y1, x2, y2 = robot_box
        m = 14
        balls = [b for b in balls
                 if not (x1 - m <= b['u'] <= x2 + m and y1 - m <= b['v'] <= y2 + m)]
    out = []
    for b in balls:
        side = max(b['r'] * 2, MIN_BOX_PX)
        out.append((CLASS_ID[b['color']], b['u'] / w, b['v'] / h, side / w, side / h))
    return out


def _label_path(img_path):
    return os.path.join(LBL_DIR, os.path.splitext(os.path.basename(img_path))[0] + '.txt')


def _load_boxes(txt):
    boxes = []
    if os.path.exists(txt):
        for line in open(txt):
            p = line.split()
            if len(p) == 5:
                boxes.append([int(p[0])] + [float(v) for v in p[1:]])  # cls,cx,cy,w,h
    return boxes


def _save_boxes(txt, boxes):
    with open(txt, 'w') as f:
        for cls, cx, cy, w, h in boxes:
            f.write("{} {:.6f} {:.6f} {:.6f} {:.6f}\n".format(cls, cx, cy, w, h))


def edit_labels(only=''):
    """Interactive box editor. Click inside a box to delete it, drag to add one.

    Keys:  w/o = set draw class (white/orange)   n or SPACE = save+next
           b = save+back     c = clear all boxes    x = delete this frame
           q = save+quit
    """
    images = sorted(glob.glob(os.path.join(IMG_DIR, '*.jpg')))
    if only:
        images = [im for im in images if os.path.basename(im).startswith(only)]
    if not images:
        print("no images in {}".format(IMG_DIR))
        return
    DW, DH = 1280, 720
    names = {0: 'white', 1: 'orange'}
    colors = {0: (255, 255, 255), 1: (0, 165, 255)}
    st = {'draw_cls': 1, 'start': None, 'cur': None, 'boxes': []}

    def to_px(b):
        cls, cx, cy, w, h = b
        return (int((cx - w / 2) * DW), int((cy - h / 2) * DH),
                int((cx + w / 2) * DW), int((cy + h / 2) * DH))

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            st['start'] = (x, y); st['cur'] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and st['start']:
            st['cur'] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and st['start']:
            x0, y0 = st['start']; st['start'] = None
            if abs(x - x0) < 6 and abs(y - y0) < 6:
                # click: delete the smallest box under the cursor
                hits = [i for i, b in enumerate(st['boxes'])
                        if to_px(b)[0] <= x <= to_px(b)[2] and to_px(b)[1] <= y <= to_px(b)[3]]
                if hits:
                    hits.sort(key=lambda i: st['boxes'][i][3] * st['boxes'][i][4])
                    st['boxes'].pop(hits[0])
            else:
                # drag: add a new box of the current class
                cx = ((x0 + x) / 2) / DW; cy = ((y0 + y) / 2) / DH
                st['boxes'].append([st['draw_cls'], cx, cy, abs(x - x0) / DW, abs(y - y0) / DH])

    cv2.namedWindow('edit')
    cv2.setMouseCallback('edit', on_mouse)
    print("EDIT: click=delete box, drag=add box, w/o=class, n=next, b=back, c=clear, x=del frame, q=quit")

    i = 0
    while 0 <= i < len(images):
        txt = _label_path(images[i])
        base = cv2.resize(cv2.imread(images[i]), (DW, DH))
        st['boxes'] = _load_boxes(txt)
        advance = 0
        while True:
            disp = base.copy()
            for b in st['boxes']:
                x1, y1, x2, y2 = to_px(b)
                col = colors.get(b[0], (0, 255, 0))
                cv2.rectangle(disp, (x1, y1), (x2, y2), col, 2)
                cv2.putText(disp, names.get(b[0], '?'), (x1, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            if st['start'] and st['cur']:
                cv2.rectangle(disp, st['start'], st['cur'], colors[st['draw_cls']], 1)
            cv2.putText(disp, "[{}/{}] {}  draw={}  ({} boxes)".format(
                i + 1, len(images), os.path.basename(images[i]),
                names[st['draw_cls']], len(st['boxes'])),
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            cv2.imshow('edit', disp)
            k = cv2.waitKey(20) & 0xFF
            if k == 255:
                continue
            if k == ord('q'):
                _save_boxes(txt, st['boxes']); cv2.destroyAllWindows(); return
            elif k == ord('w'):
                st['draw_cls'] = 0
            elif k == ord('o'):
                st['draw_cls'] = 1
            elif k == ord('c'):
                st['boxes'] = []
            elif k in (ord('n'), ord(' ')):
                _save_boxes(txt, st['boxes']); advance = 1; break
            elif k == ord('b'):
                _save_boxes(txt, st['boxes']); advance = -1; break
            elif k == ord('x'):
                os.remove(images[i])
                if os.path.exists(txt):
                    os.remove(txt)
                images.pop(i); advance = 0; break
        if advance == 0 and images and i >= len(images):
            i = len(images) - 1
        else:
            i += advance
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--review', action='store_true',
                    help='view auto-labels; d=delete frame+label, any key=next')
    ap.add_argument('--edit', action='store_true',
                    help='full editor: click a box to delete, drag to add')
    ap.add_argument('--new', action='store_true',
                    help='only label images that have NO label yet (preserves the '
                         'already-corrected frames)')
    ap.add_argument('--only', default='',
                    help='only operate on frames whose name starts with this (e.g. '
                         '--only m for the new multi-ball frames). Applies to labelling '
                         'as well as --edit/--review.')
    ap.add_argument('--ml', action='store_true',
                    help='bootstrap boxes from the trained model golfbot.pt instead of '
                         'the classical detector (far better on new/varied frames)')
    ap.add_argument('--conf', type=float, default=0.20,
                    help='confidence for the --ml bootstrap (lower = more boxes to fix)')
    args = ap.parse_args()

    if args.edit:
        edit_labels(args.only)
        return

    os.makedirs(LBL_DIR, exist_ok=True)
    images = sorted(glob.glob(os.path.join(IMG_DIR, '*.jpg')))
    if not images:
        print("no images in {} -- run ml.capture first".format(IMG_DIR))
        return
    pose_est = PoseEstimator()

    if not args.review:
        try:
            robot_detect.warmup()
        except Exception as e:
            print("(robot model unavailable, not masking the bot: {})".format(e))
        if args.ml:
            from ml.detect_ml import warmup as ml_warmup
            ml_warmup()
        total = labelled = skipped = 0
        for img_path in images:
            base = os.path.basename(img_path)
            if args.only and not base.startswith(args.only):
                continue
            txt = os.path.join(LBL_DIR, os.path.splitext(base)[0] + '.txt')
            if args.new and os.path.exists(txt):
                skipped += 1
                continue
            frame = cv2.imread(img_path)
            rp = robot_detect.robot_pose_ml_full(frame)
            robot_box = rp[6] if rp else None
            labels = (label_one_ml(frame, args.conf, robot_box) if args.ml
                      else label_one(frame, pose_est, robot_box))
            with open(txt, 'w') as f:
                for cls, cx, cy, bw, bh in labels:
                    f.write("{} {:.6f} {:.6f} {:.6f} {:.6f}\n".format(cls, cx, cy, bw, bh))
            total += len(labels); labelled += 1
        print("labelled {} images ({} boxes), skipped {} already-labelled".format(
            labelled, total, skipped))
        print("now correct them:  python3 -m ml.autolabel --edit --only m   "
              "(drag=add, click=delete, w/o=class, n=next, q=save+quit)")
        return

    # Review mode
    names = {v: k for k, v in CLASS_ID.items()}
    if args.only:
        images = [im for im in images if os.path.basename(im).startswith(args.only)]
    for img_path in images:
        frame = cv2.imread(img_path)
        h, w = frame.shape[:2]
        txt = os.path.join(LBL_DIR, os.path.splitext(os.path.basename(img_path))[0] + '.txt')
        if os.path.exists(txt):
            for line in open(txt):
                cls, cx, cy, bw, bh = line.split()
                cls = int(cls)
                cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
                col = (255, 255, 255) if cls == 0 else (0, 165, 255)
                p1 = (int(cx - bw / 2), int(cy - bh / 2))
                p2 = (int(cx + bw / 2), int(cy + bh / 2))
                cv2.rectangle(frame, p1, p2, col, 2)
                cv2.putText(frame, names[cls], p1, cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        disp = cv2.resize(frame, (1280, 720))
        cv2.putText(disp, os.path.basename(img_path) + "  (d=delete, q=quit)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow('review', disp)
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            break
        if key == ord('d'):
            os.remove(img_path)
            if os.path.exists(txt):
                os.remove(txt)
            print("deleted", os.path.basename(img_path))
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
