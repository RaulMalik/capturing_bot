"""Delivery recorder: capture the WHOLE sequence as one reviewable image
(contact sheet) + an mp4, instead of a verbal play-by-play.

A background thread grabs camera frames (concurrently with the control loop --
camera.read() is locked and returns a copy) and annotates each with the boundary
keep-out, the goal aim, the robot pose + heading + scoop front (RED when the
front is inside the keep-out), and the current delivery phase
(servo.DELIVER_PHASE). It runs NO YOLO model itself -- it reuses servo's last
pose globals -- so it can't race the control loop's models or touch the bot
socket.

    from record import Recorder
    rec = Recorder(cam, goal='B').start()
    servo.deliver_to_goal(...)
    sheet = rec.stop()   # writes deliver_sequence.jpg + deliver.mp4, returns sheet path
"""
import os
import time
import threading

import numpy as np
import cv2

import boundary
import servo

HERE = os.path.dirname(os.path.abspath(__file__))


class Recorder:
    def __init__(self, cam, goal='B', dt=0.12, tag='deliver', outdir=None):
        self.cam = cam
        self.goal = goal
        self.dt = dt
        self.tag = tag
        self.outdir = outdir or os.path.join(HERE, tag + '_frames')
        os.makedirs(self.outdir, exist_ok=True)
        for f in os.listdir(self.outdir):                # clear the last run
            if f.endswith('.jpg'):
                os.remove(os.path.join(self.outdir, f))
        self._paths = []
        self._run = False
        self._t = None

    def start(self):
        self._run = True
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def _annotate(self, frame):
        out = boundary.overlay(frame)
        appr = boundary.goal_approach(self.goal)
        if appr:
            (sx, sy), (ax, ay), _ = appr
            cv2.circle(out, (int(sx), int(sy)), 9, (0, 255, 255), 2)
            cv2.arrowedLine(out, (int(sx), int(sy)), (int(ax), int(ay)), (0, 255, 255), 2, tipLength=0.1)
        pose = servo._last_pose
        if pose:
            bu, bv, th = pose
            fh = servo.forward_heading(th)
            a = np.radians(fh)
            cv2.circle(out, (int(bu), int(bv)), 8, (0, 255, 0), -1)
            cv2.arrowedLine(out, (int(bu), int(bv)),
                            (int(bu + 100 * np.cos(a)), int(bv + 100 * np.sin(a))), (0, 255, 0), 3)
            box = servo._last_box
            if box is not None:
                x1, y1, x2, y2 = box
                cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 2)
                hx, hy = np.cos(a), np.sin(a)
                for cxp, cyp in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
                    if (cxp - bu) * hx + (cyp - bv) * hy > 0:       # forward (leading) corner
                        red = boundary.in_keepout(cxp, cyp, frame.shape)
                        cv2.circle(out, (int(cxp), int(cyp)), 11, (0, 0, 255) if red else (0, 255, 0), -1)
        for b in servo._last_balls or []:                # balls on the field
            col = (0, 165, 255) if b.get('color') == 'orange' else (255, 255, 255)
            cv2.circle(out, (int(b['u']), int(b['v'])), 13, col, 2)
        tgt = servo._last_target                          # the one being chased
        if tgt:
            cv2.circle(out, (int(tgt[0]), int(tgt[1])), 22, (0, 0, 255), 3)
        label = 'phase: %s' % servo.DELIVER_PHASE
        cv2.putText(out, label, (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 9)
        cv2.putText(out, label, (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 255), 4)
        return out

    def _loop(self):
        i = 0
        while self._run:
            frame, _ = self.cam.read()
            if frame is not None:
                p = os.path.join(self.outdir, '%04d.jpg' % i)
                if cv2.imwrite(p, self._annotate(frame)):
                    self._paths.append(p)
                    i += 1
            time.sleep(self.dt)

    def stop(self):
        self._run = False
        if self._t:
            self._t.join(timeout=2.0)
        self._write_video()
        return self._contact_sheet()

    def _write_video(self, path=None):
        if not self._paths:
            return None
        path = path or os.path.join(HERE, self.tag + '.mp4')
        first = cv2.imread(self._paths[0])
        h, w = first.shape[:2]
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'),
                             max(1.0, 1.0 / self.dt), (w, h))
        for p in self._paths:
            im = cv2.imread(p)
            if im is not None:
                vw.write(im)
        vw.release()
        print('recorder: wrote', path, '(%d frames)' % len(self._paths))
        return path

    def _contact_sheet(self, cols=4, maxcells=24, cell_w=470, path=None):
        if not self._paths:
            print('recorder: no frames captured')
            return None
        n = len(self._paths)
        sel = list(range(n)) if n <= maxcells else \
            list(np.linspace(0, n - 1, maxcells).round().astype(int))
        cells = []
        for k in sel:
            im = cv2.imread(self._paths[int(k)])
            if im is None:
                continue
            h, w = im.shape[:2]
            s = cell_w / w
            cell = cv2.resize(im, (cell_w, int(h * s)))
            cv2.putText(cell, '#%d' % int(k), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cells.append(cell)
        if not cells:
            return None
        ch, cw = cells[0].shape[:2]
        rows = []
        for r in range(0, len(cells), cols):
            row = cells[r:r + cols]
            while len(row) < cols:
                row.append(np.zeros((ch, cw, 3), np.uint8))
            rows.append(np.hstack(row))
        sheet = np.vstack(rows)
        path = path or os.path.join(HERE, self.tag + '_sequence.jpg')
        cv2.imwrite(path, sheet)
        print('recorder: wrote', path, '(%d of %d frames sampled)' % (len(cells), n))
        return path
