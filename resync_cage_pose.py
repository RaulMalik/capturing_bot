"""Re-sync the cage classifier to a NEW pose model: re-run bot_pose over every
cage_cls frame and rewrite the poses in labels.csv (the cage crop is extracted
robot-frame-normalised from that pose, so a new pose model shifts it). Backs up
the old labels, then renders a sheet of sample crops under the NEW pose so the
crop centring can be eyeballed BEFORE retraining (ml.train_cage).

    python3 resync_cage_pose.py
"""
import os
import shutil
import socket
socket.setdefaulttimeout(15)
import numpy as np
import cv2

import servo
import robot_detect
import ml.train_cage as tc

CAGE = os.path.join('ml', 'cage_cls')
FRAMES = os.path.join(CAGE, 'frames')


def main():
    robot_detect.warmup()
    rows = [l.strip().split(',') for l in open(os.path.join(CAGE, 'labels.csv'))
            if len(l.strip().split(',')) == 5]
    shutil.copy(os.path.join(CAGE, 'labels.csv'), os.path.join(CAGE, 'labels_precbluecage.csv'))
    d = np.load(os.path.join(CAGE, 'crop.npz'))
    fwd, lat, hd, hw = (float(d['fwd']), float(d['lat']), float(d['hd']), float(d['hw']))

    out, miss = [], 0
    samples = {'empty': [], 'white': [], 'orange': []}
    for r in rows:
        name, label = r[0], r[1]
        im = cv2.imread(os.path.join(FRAMES, name))
        if im is None:
            continue
        pose = servo.bot_pose(im, None)               # pose via ml/robot.pt
        if pose is None:
            miss += 1
            continue
        u, v, th = pose
        out.append("%s,%s,%.2f,%.2f,%.2f" % (name, label, u, v, th))
        if label in samples and len(samples[label]) < 6:
            crop = tc.crop_region(im, u, v, th, fwd, lat, hd, hw)
            samples[label].append(cv2.resize(crop, (96, 96)))
    open(os.path.join(CAGE, 'labels.csv'), 'w').write('\n'.join(out) + '\n')
    print("re-posed %d frames, %d missed (no detection, dropped)" % (len(out), miss))

    rowimgs = []
    for lab in ('empty', 'white', 'orange'):
        cs = samples[lab]
        while len(cs) < 6:
            cs.append(np.zeros((96, 96, 3), np.uint8))
        rowimgs.append(np.hstack(cs))
    cv2.imwrite('cage_resync_crops.jpg', np.vstack(rowimgs))
    print("wrote cage_resync_crops.jpg (rows: empty / white / orange) -- the cage+ball")
    print("should be centred in each crop; if it's off/cut, crop.npz needs re-centring.")


if __name__ == '__main__':
    main()
