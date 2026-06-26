"""Interactive one-time boundary calibration.

Auto-detects the field keep-out edge + the red cross, shows them as draggable
handles over the live camera (or a saved frame), lets you nudge anything the
auto-detect got slightly wrong, and saves boundary.npz for the controller.

    python3 calibrate_boundary.py                 # live camera (config settings)
    python3 calibrate_boundary.py some_frame.jpg  # offline, on a saved frame

The green quad is the true wall-base line; the magenta polygon is the cross. The
red shading is the keep-out the robot's FRONT must not enter: the walls + cross
plus a small front-to-wall buffer (-/+). The controller stops the bot the instant
its scoop front reaches the red. Drag corners until the green sits on the
wood/floor seam, then save.

Goals: press 1 (Goal A, 8cm) or 2 (Goal B, 16cm), then click the wall that holds
it. The opening is placed centred on that wall as a starting guess; then DRAG its
two end dots to line it up exactly with the real goal (real goals aren't always
perfectly centred). Press 0 to clear goals.

Keys:
    drag        move the nearest corner / cross vertex
    a           re-run auto-detect on the current frame
    - / +       shrink / grow the front-to-wall buffer in cm ([ / ] also work)
    x           toggle the cross on/off
    1 / 2       mark the wall for Goal A / Goal B (then click that wall)
    0           clear goals
    c           recapture a fresh frame (live camera only)
    s           save boundary.npz
    q / Esc     quit
"""
import os
import sys
import numpy as np
import cv2
import boundary

DISPLAY_W = 1280       # window width; full-res coords are scaled to this
GRAB_PX = 22           # grab radius in display space
MIN_ROBOT_R = 40       # don't let the keep-out inflation drop to nothing
WIN = 'calibrate boundary'


def _measure_robot_r(frame):
    """Measure robot_r (px) from the markerless detector on this frame, or None."""
    try:
        import robot_detect
        res = robot_detect._load().predict(frame, conf=0.4, device='mps', verbose=False)[0]
        if not len(res.boxes):
            return None
        i = int(res.boxes.conf.argmax())
        x1, y1, x2, y2 = res.boxes.xyxy[i].tolist()
        (fx, fy), (bx, by) = res.keypoints.xy[i].tolist()
        cu, cv = (fx + bx) / 2, (fy + by) / 2
        rr = max(np.hypot(cx - cu, cy - cv) for cx, cy in
                 [(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
        return max(80, min(int(round(rr * 1.15)), 200))
    except Exception as e:
        print("measure failed:", e)
        return None


def _grab_camera():
    import config
    cap = config.open_camera()
    for _ in range(8):   # discard warmup/auto-exposure frames
        cap.read()
    return cap


def _default_quad(w, h):
    m = 0.12
    return np.array([[w * m, h * m], [w * (1 - m), h * m],
                     [w * (1 - m), h * (1 - m)], [w * m, h * (1 - m)]], np.int32)


def _nearest_edge(quad, px, py):
    """Return the two endpoints (a, b) of the quad edge nearest to (px, py)."""
    pts = [np.asarray(p, float) for p in quad]
    best, bestd = None, 1e18
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        ab = b - a
        t = np.clip(np.dot(np.array([px, py]) - a, ab) / (np.dot(ab, ab) + 1e-9), 0, 1)
        proj = a + t * ab
        d = np.hypot(px - proj[0], py - proj[1])
        if d < bestd:
            bestd, best = d, (a, b)
    return best


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    is_img = bool(arg) and os.path.exists(arg)
    cap = None
    if is_img:
        frame = cv2.imread(arg)
        if frame is None:
            print('could not read', arg)
            return
    else:
        cap = _grab_camera()
        ok, frame = cap.read()
        if not ok:
            print('camera read failed')
            return

    h, w = frame.shape[:2]
    scale = DISPLAY_W / float(w)

    # seed from existing calibration if present, else auto-detect
    if not boundary.load():
        boundary.ensure(frame)
    quad, cross, robot_r, goals, clear_cm = boundary.get_state()
    if quad is None:
        quad = _default_quad(w, h)
    cross_on = cross is not None

    drag = {'pts': None, 'i': -1}   # which array + index is being dragged
    goalstate = {'arm': None}       # 'A'/'B' while waiting for a goal-wall click
    saved_flash = [0]

    def arr_for(kind):
        if kind == 'quad':
            return quad
        if kind == 'cross':
            return cross
        return goals.get(kind[4:])      # 'goalA' -> goals['A']

    def handles():
        hs = [('quad', i) for i in range(len(quad))]
        if cross_on and cross is not None:
            hs += [('cross', i) for i in range(len(cross))]
        for gname in ('A', 'B'):
            if gname in goals:
                hs += [('goal' + gname, 1), ('goal' + gname, 2)]   # the two opening ends
        return hs

    def on_mouse(event, mx, my, flags, _):
        fx, fy = mx / scale, my / scale
        if event == cv2.EVENT_LBUTTONDOWN:
            if goalstate['arm']:                       # seed a goal on the clicked wall
                name = goalstate['arm']
                a, b = _nearest_edge(quad, fx, fy)
                goals[name] = boundary.place_goal_on_edge(a, b, boundary.GOAL_WIDTH_CM[name])
                goalstate['arm'] = None
                print('goal %s placed -- now drag its two end dots to line it up' % name)
                return
            bestd, best = GRAB_PX / scale, None
            for kind, i in handles():
                arr = arr_for(kind)
                d = np.hypot(arr[i][0] - fx, arr[i][1] - fy)
                if d < bestd:
                    bestd, best = d, (kind, i)
            if best:
                drag['pts'], drag['i'] = best
        elif event == cv2.EVENT_MOUSEMOVE and drag['pts'] is not None:
            arr = arr_for(drag['pts'])
            arr[drag['i']] = [int(np.clip(fx, 0, w - 1)), int(np.clip(fy, 0, h - 1))]
            if drag['pts'].startswith('goal'):         # keep the aim point at the ends' midpoint
                arr[0] = (arr[1] + arr[2]) / 2.0
        elif event == cv2.EVENT_LBUTTONUP:
            drag['pts'], drag['i'] = None, -1

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_mouse)
    print(__doc__)

    while True:
        boundary.set_calibration(quad, cross if cross_on else None, robot_r, (w, h), goals, clear_cm)
        disp = boundary.overlay(frame)
        # draw draggable handles on top
        for kind, i in handles():
            arr = arr_for(kind)
            if kind == 'quad':
                col = (0, 255, 255)
            elif kind == 'cross':
                col = (255, 0, 255)
            else:
                col = (255, 0, 0) if kind.endswith('A') else (0, 165, 255)
            cv2.circle(disp, tuple(int(x) for x in arr[i]), 10, col, -1)
            cv2.circle(disp, tuple(int(x) for x in arr[i]), 10, (0, 0, 0), 2)
        small = cv2.resize(disp, (DISPLAY_W, int(h * scale)))
        bar = ['buffer=%.0fcm (front->wall)' % clear_cm,
               'goals=%s' % (''.join(sorted(goals)) or '-'),
               'drag | a auto | -/+ buffer | x cross | 1/2 goal | 0 clr | %s s save | q quit'
               % ('c recap | ' if not is_img else '')]
        if goalstate['arm']:
            bar.append('CLICK WALL FOR GOAL %s' % goalstate['arm'])
        if saved_flash[0] > 0:
            bar.append('SAVED boundary.npz')
            saved_flash[0] -= 1
        cv2.putText(small, '   '.join(bar), (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow(WIN, small)

        k = cv2.waitKey(20) & 0xFF
        if k in (ord('q'), 27):
            break
        elif k == ord('a'):
            q2, c2 = boundary.auto_detect(frame)
            if q2 is not None:
                quad = q2
            if c2 is not None:
                cross, cross_on = c2, True
            print('re-ran auto-detect')
        elif k in (ord('-'), ord('['), ord('_')):
            clear_cm = max(0.0, clear_cm - 1.0)
        elif k in (ord('+'), ord('='), ord(']')):
            clear_cm = min(30.0, clear_cm + 1.0)
        elif k == ord('x'):
            if cross_on:
                cross_on = False
            else:
                _, c2 = boundary.auto_detect(frame)
                cross = c2 if c2 is not None else cross
                cross_on = cross is not None
        elif k == ord('1'):
            goalstate['arm'] = 'A'
        elif k == ord('2'):
            goalstate['arm'] = 'B'
        elif k == ord('0'):
            goals.clear()
            print('cleared goals')
        elif k == ord('c') and not is_img:
            ok, f2 = cap.read()
            if ok:
                frame = f2
                print('recaptured frame')
        elif k == ord('s'):
            boundary.set_calibration(quad, cross if cross_on else None, robot_r, (w, h), goals, clear_cm)
            path = boundary.save()
            saved_flash[0] = 60
            print('saved', path)

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
