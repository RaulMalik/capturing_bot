"""Auto-label markerless robot frames using the BLUE CAGE as a cable-independent
heading anchor.

The trailing sensor cable corrupts any "back of the bot" estimate, so heading is
anchored on the cage, which sits on the scoop axis at the FRONT:
  - body blob   = median-background foreground (cable INCLUDED)
  - body centre = centroid of OPEN(blob) with the thin cable removed AND the blue
                  cage excluded -> a cable-robust point BEHIND the cage
  - heading     = body_centre -> blue-cage centroid  (= true scoop-forward)
Trained on frames where the cable trails every way but labelled by the CAGE, the
model learns to ignore the cable.

    python3 autolabel_bluecage.py --img ml/robot_bluecage/images --review-only   # just render, don't write labels
    python3 autolabel_bluecage.py --img ml/robot_bluecage/images                 # also write YOLO-pose labels

Always renders bluecage_review.jpg (median bg + per-frame body/cage/heading) so
the labels can be eyeballed BEFORE training.
"""
import os
import glob
import argparse
import cv2
import numpy as np
import boundary

WORKRES = (1280, 720)
BLUE = ((95, 80, 60), (135, 255, 255))     # matte blue cage (~#0066FF -> H~108)
CABLE_OPEN = 17    # morph-open kernel (px) to delete the thin cable from the blob
MIN_BLOB = 300


def median_bg(files, n=140):
    samp = files[::max(1, len(files) // n)][:n]
    stack = np.stack([cv2.resize(cv2.imread(f), WORKRES) for f in samp])
    return np.median(stack, axis=0).astype(np.uint8), len(samp)


def blob_mask(frame, bg, fieldmask, thresh):
    d = cv2.absdiff(frame, bg).max(2)
    m = cv2.threshold(d, thresh, 255, cv2.THRESH_BINARY)[1]
    if fieldmask is not None:
        m = cv2.bitwise_and(m, fieldmask)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if cv2.contourArea(c) > MIN_BLOB]
    if not cnts:
        return None, None
    c = max(cnts, key=cv2.contourArea)
    full = np.zeros(frame.shape[:2], np.uint8)
    cv2.drawContours(full, [c], -1, 255, -1)
    return full, c


def label_frame(frame, blob):
    """-> dict with body_center, cage, front, back, heading, bbox  (or None)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    blue = cv2.bitwise_and(cv2.inRange(hsv, *BLUE), blob)
    ys, xs = np.where(blue > 0)
    if len(xs) < 12:
        return None                                   # cage not found -> can't anchor heading
    # cage centroid from the LARGEST compact blue contour (robust to stray blue specks)
    bcnts, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bcnts = [c for c in bcnts if cv2.contourArea(c) > 20]
    if not bcnts:
        return None
    Mc = cv2.moments(max(bcnts, key=cv2.contourArea))
    if Mc['m00'] == 0:
        return None
    cage = np.array([Mc['m10'] / Mc['m00'], Mc['m01'] / Mc['m00']])
    # CONSENSUS of two INDEPENDENT headings -- keep the frame ONLY if they agree, else skip
    # it. No single classical cue is reliable here: centroid->cage breaks when the cage
    # detect is off; PCA breaks when the wheels make the blob square. Agreement -> a
    # trustworthy label; disagreement -> drop the ambiguous frame.
    robot = cv2.morphologyEx(blob, cv2.MORPH_OPEN, np.ones((CABLE_OPEN, CABLE_OPEN), np.uint8))
    rpts = np.column_stack(np.where(robot > 0)[::-1]).astype(float)
    if len(rpts) < 80:
        return None
    mean = rpts.mean(0)
    h_cen = np.arctan2(cage[1] - mean[1], cage[0] - mean[0])          # 1) centroid -> cage
    _, s, vt = np.linalg.svd(rpts - mean, full_matrices=False)
    major = vt[0]
    if float((cage - mean) @ major) < 0:
        major = -major
    h_pca = np.arctan2(major[1], major[0])                            # 2) bot long axis (signed to cage)
    dif = abs(np.degrees(np.arctan2(np.sin(h_cen - h_pca), np.cos(h_cen - h_pca))))
    if dif > 18.0:                                                    # methods disagree -> skip frame
        return None
    hd = np.arctan2(np.sin(h_cen) + np.sin(h_pca), np.cos(h_cen) + np.cos(h_pca))   # circular mean
    heading = float(np.degrees(hd))
    d = np.array([np.cos(hd), np.sin(hd)])
    proj = (rpts - mean) @ d
    front = mean + d * float(proj.max())                             # fwd extent (toward the cage)
    back = mean + d * float(proj.min())                              # back extent (brick tail)
    x, y, bw, bh = cv2.boundingRect(rpts.astype(np.int32))
    return dict(body=mean, cage=cage, front=front, back=back, heading=heading, bbox=(x, y, bw, bh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--img', default=os.path.join('ml', 'robot_bluecage', 'images'))
    ap.add_argument('--thresh', type=int, default=38)
    ap.add_argument('--erode', type=int, default=8)
    ap.add_argument('--review-only', action='store_true')
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.img, '*.jpg')))
    if not files:
        print("no images in", args.img); return
    lbl_dir = os.path.join(os.path.dirname(args.img.rstrip('/')), 'labels')
    os.makedirs(lbl_dir, exist_ok=True)
    if not args.review_only:
        # clear stale labels first: consensus SKIPS frames (writes no label for them), so
        # stale labels would otherwise survive and contaminate training.
        for old in glob.glob(os.path.join(lbl_dir, '*.txt')):
            os.remove(old)
    w, h = WORKRES

    bg, ns = median_bg(files)
    cv2.imwrite('bluecage_bg.jpg', bg)
    q = boundary.detect_field(bg)
    fieldmask = None
    if q is not None:
        fieldmask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(fieldmask, [q.astype(np.int32).reshape(-1, 1, 2)], 255)
        if args.erode > 0:
            fieldmask = cv2.erode(fieldmask, np.ones((args.erode, args.erode), np.uint8))
    print("median bg from %d frames; field detected: %s -> bluecage_bg.jpg" % (ns, q is not None))

    n_ok = n_miss = 0
    review = []
    for f in files:
        fr = cv2.resize(cv2.imread(f), WORKRES)
        blob, _ = blob_mask(fr, bg, fieldmask, args.thresh)
        res = label_frame(fr, blob) if blob is not None else None
        if res is None:
            n_miss += 1
            continue
        n_ok += 1
        x, y, bw, bh = res['bbox']
        fx, fy = res['front']; bx, by = res['back']
        if not args.review_only:
            lbl = "0 {:.6f} {:.6f} {:.6f} {:.6f} {:.6f} {:.6f} 2 {:.6f} {:.6f} 2\n".format(
                (x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h,
                np.clip(fx / w, 0, 1), np.clip(fy / h, 0, 1),
                np.clip(bx / w, 0, 1), np.clip(by / h, 0, 1))
            with open(os.path.join(lbl_dir, os.path.splitext(os.path.basename(f))[0] + '.txt'), 'w') as fh:
                fh.write(lbl)
        if len(review) < 15:
            out = fr.copy()
            cv2.rectangle(out, (x, y), (x + bw, y + bh), (0, 255, 255), 2)
            cv2.circle(out, tuple(res['body'].astype(int)), 6, (255, 255, 0), -1)   # body centre cyan
            cv2.circle(out, tuple(res['cage'].astype(int)), 6, (255, 0, 0), -1)     # cage blue
            cv2.arrowedLine(out, tuple(res['body'].astype(int)), tuple(res['cage'].astype(int)),
                            (255, 0, 255), 3, tipLength=0.25)                        # heading magenta
            cv2.circle(out, (int(fx), int(fy)), 6, (0, 255, 0), -1)                  # FRONT green
            cv2.circle(out, (int(bx), int(by)), 6, (0, 0, 255), -1)                  # BACK red
            cv2.putText(out, "hd %.0f" % res['heading'], (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            review.append(cv2.resize(out, (426, 240)))

    if review:
        rows = [np.hstack(review[i:i + 3]) for i in range(0, len(review) - len(review) % 3, 3)]
        if rows:
            cv2.imwrite('bluecage_review.jpg', np.vstack(rows))
    print("labelled %d / %d  (missed %d)  -> review: bluecage_review.jpg" % (n_ok, len(files), n_miss))
    print("  cyan=body centre  blue=cage  magenta=heading(body->cage)  green=FRONT red=BACK")
    if args.review_only:
        print("  (review-only: no label files written)")


if __name__ == '__main__':
    main()
