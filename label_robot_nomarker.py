"""Review & correct the markerless robot labels (zoomed, clear FRONT/BACK).

Run auto_label_robot_nomarker.py first to box + orient every frame, then use this
to verify them. The view is ZOOMED on the robot so you can see the scoop; FRONT
is green, BACK is red, with a heading arrow. Most frames you just press SPACE to
accept; when front/back is wrong, press F to flip it.

    source env/bin/activate
    python3 auto_label_robot_nomarker.py     # auto-label all frames first
    python3 label_robot_nomarker.py          # then review/correct here

Keys:  SPACE / N  accept & next       F  flip front<->back (the usual fix)
       B  previous frame              X  delete this label (skip)
       click FRONT then BACK          to re-place the points from scratch
       U  undo clicks                 Q  save & quit
A small thumbnail (bottom-right) shows where the robot is on the field.
"""
import os
import glob
import argparse
import cv2
import numpy as np

DISP = 760           # zoomed main-view target size (px)
WIDTH_RATIO = 0.9    # box width as a fraction of front->back length (re-click case)


def make_label(front, back, w, h):
    (fx, fy), (bx, by) = front, back
    axis = np.array([fx - bx, fy - by], float)
    L = float(np.linalg.norm(axis)) + 1e-6
    u = axis / L
    lat = np.array([-u[1], u[0]])
    hw = 0.5 * WIDTH_RATIO * L
    pts = np.array([(fx, fy) + hw * lat, (fx, fy) - hw * lat,
                    (bx, by) + hw * lat, (bx, by) - hw * lat])
    x1, y1 = pts.min(0)
    x2, y2 = pts.max(0)
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(float(w), x2), min(float(h), y2)
    cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
    return "0 {:.6f} {:.6f} {:.6f} {:.6f} {:.6f} {:.6f} 2 {:.6f} {:.6f} 2\n".format(
        cx, cy, (x2 - x1) / w, (y2 - y1) / h, fx / w, fy / h, bx / w, by / h)


def read_label(path, w, h):
    """Return (box_xywh_px, front_px, back_px) or None."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    p = open(path).read().split()
    cx, cy, bw, bh = float(p[1])*w, float(p[2])*h, float(p[3])*w, float(p[4])*h
    return (cx, cy, bw, bh), (float(p[5])*w, float(p[6])*h), (float(p[8])*w, float(p[9])*h)


def write_flip(path, w, h):
    lab = read_label(path, w, h)
    if lab:
        (cx, cy, bw, bh), front, back = lab
        # keep the same box, swap which end is front
        open(path, 'w').write("0 {:.6f} {:.6f} {:.6f} {:.6f} {:.6f} {:.6f} 2 {:.6f} {:.6f} 2\n".format(
            cx/w, cy/h, bw/w, bh/h, back[0]/w, back[1]/h, front[0]/w, front[1]/h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--img', default=os.path.join('ml', 'robot_nomarker', 'images'))
    args = ap.parse_args()
    lbl_dir = os.path.join(os.path.dirname(args.img.rstrip('/')), 'labels')
    os.makedirs(lbl_dir, exist_ok=True)
    imgs = sorted(glob.glob(os.path.join(args.img, '*.jpg')))
    if not imgs:
        print("no images in", args.img)
        return

    def lpath(p):
        return os.path.join(lbl_dir, os.path.splitext(os.path.basename(p))[0] + '.txt')

    state = {'clicks': [], 'mouse': (0, 0), 'sc': 1.0, 'ox': 0, 'oy': 0}

    def on_mouse(ev, x, y, flags, _):
        state['mouse'] = (x, y)
        if ev == cv2.EVENT_LBUTTONDOWN and len(state['clicks']) < 2:
            fx = state['ox'] + x / state['sc']
            fy = state['oy'] + y / state['sc']
            state['clicks'].append((fx, fy))

    cv2.namedWindow('label')
    cv2.setMouseCallback('label', on_mouse)
    i = 0
    while 0 <= i < len(imgs):
        frame = cv2.imread(imgs[i])
        h, w = frame.shape[:2]
        lab = read_label(lpath(imgs[i]), w, h)
        clicks = state['clicks']

        # choose crop region around the robot (label box, else frame centre)
        if lab:
            (cx, cy, bw, bh), front, back = lab
        else:
            cx, cy, bw, bh = w/2, h/2, w*0.18, h*0.18
            front = back = None
        m = int(0.8 * max(bw, bh)) + 30
        x0 = int(np.clip(cx - bw/2 - m, 0, w - 1))
        y0 = int(np.clip(cy - bh/2 - m, 0, h - 1))
        x1 = int(np.clip(cx + bw/2 + m, 1, w))
        y1 = int(np.clip(cy + bh/2 + m, 1, h))
        crop = frame[y0:y1, x0:x1]
        sc = DISP / float(max(crop.shape[0], crop.shape[1]))
        disp = cv2.resize(crop, (int(crop.shape[1]*sc), int(crop.shape[0]*sc)))
        state.update(sc=sc, ox=x0, oy=y0)

        def to(px, py):
            return (int((px - x0) * sc), int((py - y0) * sc))

        # draw current label (or pending clicks)
        if len(clicks) == 0 and front is not None:
            cv2.rectangle(disp, to(cx-bw/2, cy-bh/2), to(cx+bw/2, cy+bh/2), (0, 255, 255), 2)
            cv2.arrowedLine(disp, to(*back), to(*front), (255, 0, 255), 2, tipLength=0.25)
            cv2.circle(disp, to(*front), 9, (0, 255, 0), -1)
            cv2.circle(disp, to(*back), 9, (0, 0, 255), -1)
            cv2.putText(disp, "FRONT", (to(*front)[0]+8, to(*front)[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(disp, "BACK", (to(*back)[0]+8, to(*back)[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        for ci, c in enumerate(clicks):
            cv2.circle(disp, to(*c), 7, (0, 255, 0) if ci == 0 else (0, 0, 255), -1)

        # context thumbnail bottom-right
        th = cv2.resize(frame, (260, int(260*h/w)))
        cv2.rectangle(th, (int((cx-bw/2)*260/w), int((cy-bh/2)*260/w)),
                      (int((cx+bw/2)*260/w), int((cy+bh/2)*260/w)), (0, 255, 255), 2)
        dh, dw = disp.shape[:2]
        if dh > th.shape[0] and dw > th.shape[1]:
            disp[dh-th.shape[0]:dh, dw-th.shape[1]:dw] = th

        nlab = sum(os.path.exists(lpath(p)) and os.path.getsize(lpath(p)) > 0 for p in imgs)
        hint = "F flip  SPACE next  B prev  X del  click=re-place  Q quit" if not clicks else \
               ("now click BACK" if len(clicks) == 1 else "")
        cv2.putText(disp, "#%d/%d  labelled %d | %s" % (i+1, len(imgs), nlab, hint),
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.imshow('label', disp)

        # finalize a re-click
        if len(clicks) == 2:
            open(lpath(imgs[i]), 'w').write(make_label(clicks[0], clicks[1], w, h))
            state['clicks'] = []
            continue

        k = cv2.waitKey(20) & 0xFF
        if k == ord('q'):
            break
        elif k in (ord(' '), ord('n')):
            i += 1
        elif k == ord('b'):
            i = max(0, i - 1)
        elif k == ord('f'):
            write_flip(lpath(imgs[i]), w, h)
        elif k == ord('x'):
            if os.path.exists(lpath(imgs[i])):
                os.remove(lpath(imgs[i]))
            i += 1
        elif k == ord('u'):
            state['clicks'] = []

    cv2.destroyAllWindows()
    print("labelled: %d / %d" % (
        sum(os.path.exists(lpath(p)) and os.path.getsize(lpath(p)) > 0 for p in imgs), len(imgs)))


if __name__ == '__main__':
    main()
