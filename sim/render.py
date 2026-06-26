"""Render a simulated match (world.render_log) to an mp4 + a contact sheet."""
import numpy as np
import cv2
from sim import simworld as sw

SCALE = 0.5
W, H = int(sw.FRAME_W * SCALE), int(sw.FRAME_H * SCALE)

STATE_COL = {'free': (255, 255, 255), 'under': (0, 255, 255),
             'caged': (0, 200, 0), 'scored': (160, 160, 160)}


def _pt(x, y):
    u, v = sw.cm2px(x, y)
    return int(u * SCALE), int(v * SCALE)


def _draw(snap, score_so_far):
    t, x, y, hdg, arm, balls, phase = snap
    img = np.full((H, W, 3), 60, np.uint8)
    # field + cross + goals
    quad = (sw.QUAD_PX * SCALE).astype(np.int32)
    cv2.fillPoly(img, [quad], (90, 90, 90))
    cv2.polylines(img, [quad], True, (0, 0, 200), 4)
    # goal gaps drawn over the wall
    for g, col in ((sw.GOAL_B, (0, 165, 255)), (sw.GOAL_A, (255, 120, 0))):
        gx = 0.0 if g['wall'] == 'left' else sw.FIELD_W
        p1 = _pt(gx, g['cy'] - g['half']); p2 = _pt(gx, g['cy'] + g['half'])
        cv2.line(img, p1, p2, col, 6)
    cross = np.array([_pt(cx, cy) for cx, cy in CROSS], np.int32)
    cv2.fillPoly(img, [cross], (0, 0, 220))
    # balls
    for bx, by, color, state in balls:
        if state == 'scored':
            continue
        col = (0, 140, 255) if color == 'orange' else STATE_COL.get(state, (255, 255, 255))
        cv2.circle(img, _pt(bx, by), 8, col, -1)
        if state in ('under', 'caged'):
            cv2.circle(img, _pt(bx, by), 12, STATE_COL[state], 2)
    # robot
    a = np.radians(hdg)
    c, s = np.cos(a), np.sin(a)
    cor = [_pt(x + df * c - dl * s, y + df * s + dl * c)
           for df, dl in ((15, 10), (15, -10), (-15, -10), (-15, 10))]
    cv2.polylines(img, [np.array(cor, np.int32)], True, (255, 255, 255), 2)
    tip = _pt(x + 22 * c, y + 22 * s)
    cv2.arrowedLine(img, _pt(x, y), tip, (0, 255, 0), 2)
    mouth = _pt(x + sw.POCKET_FWD * c, y + sw.POCKET_FWD * s)
    cv2.circle(img, mouth, 4, (0, 255, 255) if arm > 90 else (0, 200, 0), -1)
    # HUD
    nsc = sum(1 for b in balls if b[3] == 'scored')
    for i, txt in enumerate(("t=%5.1fs  scored %d  arm=%s" % (t, nsc, 'OPEN' if arm > 90 else 'shut'),
                             phase[:46])):
        cv2.putText(img, txt, (12, 26 + i * 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2)
    return img


CROSS = None


def render(world, out_mp4, sheet=None, fps=15):
    global CROSS
    CROSS = world.cross_poly_cm
    log = world.render_log
    if not log:
        return None
    vw = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    frames = []
    for snap in log:
        img = _draw(snap, 0)
        vw.write(img)
        frames.append(img)
    vw.release()
    if sheet and frames:
        idx = np.linspace(0, len(frames) - 1, min(24, len(frames))).astype(int)
        tiles = [cv2.resize(frames[i], (W // 2, H // 2)) for i in idx]
        rows = [np.hstack(tiles[r * 4:(r + 1) * 4]) for r in range(len(tiles) // 4)]
        if rows:
            cv2.imwrite(sheet, np.vstack(rows))
    return out_mp4
