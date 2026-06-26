"""Field boundary + obstacle keep-out for the image-space controller.

The walls and the red cross do not move during a run and the overhead camera is
fixed, so the region the robot must not enter is a STATIC polygon per setup. It
does not need a per-frame neural net. We auto-detect it once from a frame and,
optionally, let calibrate_boundary.py hand-tune the corners.

Why not just the red mask: the red paint sits on TOP of the walls, but the
camera is not perfectly overhead, so each wall's unpainted wood inner face
projects as a tan band INSIDE the red strip. The robot collides with that wood,
not the red. So the true keep-out edge is where the wall base meets the floor =
the outer edge of the play floor. We find it by segmenting the floor (low
saturation grey) bounded by the red+wood ring and taking its outer contour.
Verified on the dataset frames; the detected edge hugs the wood/floor seam.

Two query kinds:
  - in_keepout(u,v): field edge + cross INFLATED by the robot radius. The robot
    CENTRE (its tracked marker/ML pose) must stay out of this, so the body never
    clips a wall or the cross.
  - on_cross(u,v): the RAW cross footprint, to reject a ball detection that is
    actually the cross. Wall-hugging balls are deliberately NOT rejected.

Calibration loads from boundary.npz if present (written by
calibrate_boundary.py). If absent, ensure(frame) auto-detects once from the
first frame and caches it for the session -- the "auto, no clicks" path.
"""
import os
import numpy as np
import cv2

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'boundary.npz')

# --- auto-detect tunables -------------------------------------------------
S_FLOOR = 35          # saturation below this == bare floor (wood/red sit above)
SEAL = 21             # px: close the red+wood ring so the floor flood can't leak out
MIN_FIELD_FRAC = 0.15 # reject a degenerate field (e.g. a hand/foot occludes the frame)
ROBOT_R_PX = 115      # legacy px inflation (fallback only, when there is no field quad)
CLEAR_CM = 5.0        # buffer in CM between the robot's FRONT and the wall (the
                      # keep-out band; uniform across the field via the homography).
                      # The robot's LEADING EDGE is what's checked, so this is small.
PPCM = 4.0            # cm-space resolution for the uniform-clearance build
CROSS_MARGIN_PX = 18  # dilate the raw cross footprint when rejecting ball targets
PATH_LOOK_PX = 32     # how far ahead of the bot centre to test for keep-out

# --- goal geometry (placed by calibration in PIXELS, not assumed; the tournament
# board may differ). Both goals are centred on their short wall, so we only need the
# wall length + opening width to place them at the wall's pixel midpoint. ---
GOAL_WALL_CM = 121.5      # the two short walls that hold the goals
LONG_WALL_CM = 167.0      # the goal-free long walls (reference)
CAPTURE_REF_PXCM = 6.764  # px/cm the active model+cage+capture geometry are calibrated at, so
                          # camera_scale()==1.0 here; it only rescales if the camera moves. Set
                          # to whatever camera the live model was trained at.
GOAL_A_WIDTH_CM = 8.0     # small/hard goal (~80-85mm), centred on its wall
GOAL_B_WIDTH_CM = 16.0    # large/easy goal, centred on its wall
GOAL_WIDTH_CM = {'A': GOAL_A_WIDTH_CM, 'B': GOAL_B_WIDTH_CM}
# A goal is a HOLE in the wall, so the keep-out band must OPEN there (else the
# bot stops ~clear_cm short of the gap and can't deliver). Carve a slot through
# the band at each marked goal: as wide as the opening (+ a small margin) and
# deep enough to clear the band. Only the opening width is carved, so the wider
# robot body is still stopped by the flanking-wall band during ball-chasing.
GOAL_CARVE_MARGIN_CM = 2.0   # widen the carved slot this much past each opening end
GOAL_CARVE_DEPTH_CM = 20.0   # how far inward (past the band) to open the lane


def place_goal_on_edge(p, q, width_cm, wall_cm=GOAL_WALL_CM):
    """Goal opening centred on the wall edge p->q. Returns (3,2) px: center, end1, end2."""
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    mid = (p + q) / 2.0
    half = 0.5 * (float(width_cm) / float(wall_cm)) * (q - p)
    return np.array([mid, mid - half, mid + half])


def field_homography(quad):
    """Pixel -> rectified cm-space homography + cm-image size (cw, ch).

    Maps the 4 field corners to a top-down rectangle sized by the measured field
    (LONG_WALL_CM x GOAL_WALL_CM); the longer pixel edge pair is the long wall.
    Used to inflate the keep-out by a uniform PHYSICAL clearance despite the
    oblique camera. Returns (H, (cw, ch)).
    """
    q = np.asarray(quad, np.float32).reshape(4, 2)
    horiz = np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])  # top + bottom
    vert = np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[1] - q[2])   # left + right
    wcm, hcm = (LONG_WALL_CM, GOAL_WALL_CM) if horiz >= vert else (GOAL_WALL_CM, LONG_WALL_CM)
    cw, ch = int(round(wcm * PPCM)), int(round(hcm * PPCM))
    dst = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]])
    return cv2.getPerspectiveTransform(q, dst), (cw, ch)


def clearance_cm_from_px(quad, r_px):
    """Convert a pixel inflation to an approximate cm clearance (avg field scale)."""
    q = np.asarray(quad, float).reshape(4, 2)
    per_px = sum(np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4))
    per_cm = 2 * (LONG_WALL_CM + GOAL_WALL_CM)
    return r_px * per_cm / max(per_px, 1.0)


def px_per_cm():
    """Current field scale (px per cm) from the calibrated quad perimeter, or None."""
    if _quad is None:
        return None
    q = np.asarray(_quad, float).reshape(4, 2)
    per_px = sum(np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4))
    return per_px / (2.0 * (LONG_WALL_CM + GOAL_WALL_CM))


def camera_scale():
    """Multiplier that rescales capture px-constants (calibrated at CAPTURE_REF_PXCM) to the
    CURRENT camera scale, so the capture geometry + cage crop adapt to camera moves the same
    way the keep-out does. 1.0 if the field isn't calibrated."""
    p = px_per_cm()
    return 1.0 if not p else p / CAPTURE_REF_PXCM

# red + tan-wood colour gates (HSV); measured from real frames under locked exposure
_RED1 = ((0, 70, 50), (10, 255, 255))
_RED2 = ((160, 70, 50), (180, 255, 255))
_WOOD = ((5, 30, 40), (30, 255, 230))
_RED1C = ((0, 80, 60), (10, 255, 255))    # tighter red, for the cross only
_RED2C = ((160, 80, 60), (180, 255, 255))


def _order_quad(pts):
    """Order 4 points as TL, TR, BR, BL."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.int32)


def _interior_quad(ring, w, h, restore):
    """From a sealed obstacle 'ring' mask, return the interior field quad.

    The play field is the largest 'not ring' blob that does NOT touch the image
    edge (the floor outside the walls does touch it). `restore` dilates the blob
    back out by however much the ring sealing shrank it, so the quad lands on the
    ring's inner edge.
    """
    floor = cv2.erode(cv2.bitwise_not(ring), np.ones((5, 5), np.uint8))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(floor, 8)
    bi, best = -1, -1
    for i in range(1, n):
        x, y, bw, bh, a = stats[i]
        if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
            continue
        if a > best:
            best, bi = a, i
    if bi < 0:
        return None
    play = cv2.dilate((lbl == bi).astype(np.uint8) * 255, np.ones((restore, restore), np.uint8))
    play = cv2.morphologyEx(play, cv2.MORPH_CLOSE, np.ones((SEAL, SEAL), np.uint8))
    cnts, _ = cv2.findContours(play, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    quad = None
    for k in np.linspace(0.01, 0.08, 15):
        q = cv2.approxPolyDP(hull, k * peri, True)
        if len(q) <= 4:
            quad = q
            break
    if quad is None or len(quad) != 4:
        return None
    if cv2.contourArea(quad) < MIN_FIELD_FRAC * w * h:
        return None   # degenerate: something is occluding the field
    return _order_quad(quad)


def _detect_field_floor(img):
    """Floor-segmentation: works when the play floor colour differs from the
    walls (e.g. a grey floor). Gives the true wall-base/floor seam, so it also
    captures the wood band the angled camera shows inside the red strip."""
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(cv2.inRange(hsv, *_RED1), cv2.inRange(hsv, *_RED2))
    wood = cv2.inRange(hsv, *_WOOD)
    ring = cv2.morphologyEx(cv2.bitwise_or(red, wood), cv2.MORPH_CLOSE,
                            np.ones((SEAL, SEAL), np.uint8))
    return _interior_quad(ring, w, h, restore=9)


def _detect_field_red(img):
    """Red-ring fallback: floor-colour INDEPENDENT. Works when the play surface
    and the surround are the same colour (e.g. a wood floor with the field taped
    on it), where floor-segmentation finds no distinct interior. Gives the red
    inner edge (≈ the boundary when the camera is near-overhead)."""
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(cv2.inRange(hsv, *_RED1), cv2.inRange(hsv, *_RED2))
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    ring = cv2.dilate(red, np.ones((SEAL, SEAL), np.uint8))   # seal gaps in the ring
    return _interior_quad(ring, w, h, restore=SEAL)


def detect_field(img):
    """Play-field quad (TL,TR,BR,BL), or None.

    Tries floor-segmentation first (the true wall-base seam when the floor
    colour differs from the walls), then falls back to the red ring inner edge
    (works on any floor colour). Manual nudge in calibrate_boundary.py corrects
    the wood-band offset where a steep camera angle needs it.
    """
    q = _detect_field_floor(img)
    if q is None:
        q = _detect_field_red(img)
    return q


def detect_cross(img, field_quad):
    """Red cross footprint as a convex polygon (Nx2 int) inside the field, or None."""
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(cv2.inRange(hsv, *_RED1C), cv2.inRange(hsv, *_RED2C))
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    # RETR_LIST: the cross sits in the wall ring's hole, so RETR_EXTERNAL drops it.
    cnts, _ = cv2.findContours(red, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best, ba = None, 0
    for c in cnts:
        a = cv2.contourArea(c)
        if a < 800 or a > 0.15 * w * h:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bw > 0.6 * w or bh > 0.6 * h:          # that's the wall ring
            continue
        m = cv2.moments(c)
        if m['m00'] == 0:
            continue
        cx, cy = m['m10'] / m['m00'], m['m01'] / m['m00']
        if field_quad is not None and cv2.pointPolygonTest(
                field_quad.astype(np.int32).reshape(-1, 1, 2), (cx, cy), False) < 0:
            continue
        if a > ba:
            ba, best = a, c
    if best is None:
        return None
    return cv2.convexHull(best).reshape(-1, 2).astype(np.int32)


def auto_detect(img):
    """Return (field_quad, cross_poly); either may be None."""
    q = detect_field(img)
    c = detect_cross(img, q) if q is not None else None
    return q, c


# --- runtime state --------------------------------------------------------
_quad = None       # (4,2) int32 or None
_cross = None      # (N,2) int32 or None
_robot_r = ROBOT_R_PX   # legacy px inflation (fallback)
_clear_cm = CLEAR_CM    # keep-out clearance in cm (used when _quad is set)
_size = None       # (w, h) the calibration was made at
_goals = {}        # {'A': (3,2) [center,end1,end2] px, 'B': ...}
_mask = {}         # {with_cross(bool): inflated keep-out mask} for the current _mask_shape
_mask_shape = None


def _reset_cache():
    global _mask, _mask_shape
    _mask, _mask_shape = {}, None


def set_calibration(field_quad, cross_poly, robot_r=ROBOT_R_PX, size=None, goals=None,
                    clear_cm=None):
    global _quad, _cross, _robot_r, _clear_cm, _size, _goals
    _quad = None if field_quad is None else np.asarray(field_quad, np.int32).reshape(-1, 2)
    _cross = None if cross_poly is None or len(cross_poly) == 0 else \
        np.asarray(cross_poly, np.int32).reshape(-1, 2)
    _robot_r = int(robot_r)
    _clear_cm = CLEAR_CM if clear_cm is None else max(0.0, float(clear_cm))
    _size = size
    _goals = {k: np.asarray(v, float).reshape(3, 2) for k, v in (goals or {}).items()
              if v is not None and len(v)}
    _reset_cache()


def get_state():
    """(field_quad, cross_poly, robot_r, goals, clear_cm) -- copies, for the tool."""
    return (None if _quad is None else _quad.copy(),
            None if _cross is None else _cross.copy(),
            _robot_r,
            {k: v.copy() for k, v in _goals.items()},
            _clear_cm)


def goal_center(name):
    """Pixel (x, y) aim point for goal 'A' or 'B', or None if not calibrated."""
    g = _goals.get(name)
    return None if g is None else (float(g[0][0]), float(g[0][1]))


def goal_approach(name, standoff_cm=35.0):
    """Delivery approach geometry for goal `name`.

    Returns (standoff_px, aim_px, push_heading_deg) or None if the goal or the
    field quad isn't calibrated. The robot servos to standoff_px (a keep-out-safe
    point standoff_cm in front of the opening, inside the field) facing
    push_heading (pointing AT the gap = aim_px), then pushes the ball through.

    Computed in the rectified cm-space (field_homography) so the standoff is a
    uniform PHYSICAL distance in front of the opening despite the oblique camera,
    and the inward normal is exact for either wall orientation.
    """
    g = _goals.get(name)
    if g is None or _quad is None:
        return None
    H, (cw, ch) = field_homography(_quad)
    pts = cv2.perspectiveTransform(
        g.astype(np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)
    c_cm, e1_cm, e2_cm = pts          # goal centre + opening ends, in cm-space
    wall = e2_cm - e1_cm              # the opening runs along the wall
    n = np.array([-wall[1], wall[0]], float)   # perpendicular = wall normal
    nn = np.linalg.norm(n)
    if nn < 1e-6:
        return None
    n /= nn
    if np.dot(n, np.array([cw / 2.0, ch / 2.0]) - c_cm) < 0:
        n = -n                       # orient INTO the field (toward the cm centre)
    standoff_cm_pt = c_cm + n * (standoff_cm * PPCM)
    Hinv = np.linalg.inv(H)
    sp = cv2.perspectiveTransform(
        standoff_cm_pt.reshape(1, 1, 2).astype(np.float32), Hinv).reshape(2)
    aim = (float(g[0][0]), float(g[0][1]))
    standoff = (float(sp[0]), float(sp[1]))
    heading = float(np.degrees(np.arctan2(aim[1] - standoff[1], aim[0] - standoff[0])))
    return standoff, aim, heading


def ready():
    return _quad is not None


def load(path=PATH):
    """Load a saved calibration. Returns True on success, False if no file."""
    if not os.path.exists(path):
        return False
    d = np.load(path, allow_pickle=True)
    field = d['field'] if 'field' in d and d['field'].size else None
    cross = d['cross'] if 'cross' in d and d['cross'].size else None
    size = tuple(int(x) for x in d['size']) if 'size' in d and d['size'].any() else None
    goals = {}
    for k in ('A', 'B'):
        key = 'goal_' + k
        if key in d and d[key].size:
            goals[k] = d[key]
    robot_r = int(d['robot_r']) if 'robot_r' in d else ROBOT_R_PX
    clear_cm = float(d['clear_cm']) if 'clear_cm' in d and float(d['clear_cm']) > 0 else CLEAR_CM
    set_calibration(field, cross, robot_r, size, goals, clear_cm)
    return field is not None


def save(path=PATH):
    np.savez(path,
             field=_quad if _quad is not None else np.zeros((0, 2), np.int32),
             cross=_cross if _cross is not None else np.zeros((0, 2), np.int32),
             robot_r=np.int32(_robot_r),
             clear_cm=np.float32(_clear_cm),
             size=np.int32(_size if _size is not None else (0, 0)),
             goal_A=_goals.get('A', np.zeros((0, 2))),
             goal_B=_goals.get('B', np.zeros((0, 2))))
    return path


def ensure(frame):
    """If nothing is loaded, auto-detect from this frame and cache (no clicks)."""
    if _quad is not None:
        return True
    q, c = auto_detect(frame)
    if q is None:
        return False
    set_calibration(q, c, _robot_r, (frame.shape[1], frame.shape[0]))
    return True


def _carve_goals_cm(cm, H, cw, ch, rpx):
    """Open the keep-out band at each marked goal (a goal is a HOLE in the wall,
    not a barrier). Operates IN cm-space on `cm` before it is warped back to px.
    Carves only the opening width (+ GOAL_CARVE_MARGIN_CM), so the flanking-wall
    band stays intact and still stops the wider robot body off the goal lane.
    """
    if not _goals:
        return
    extra = int(round(GOAL_CARVE_DEPTH_CM * PPCM))
    centre = np.array([cw / 2.0, ch / 2.0])
    for g in _goals.values():
        gp = cv2.perspectiveTransform(
            np.asarray(g, np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)
        gc, ge1, ge2 = gp
        wall = ge2 - ge1
        wn = np.linalg.norm(wall)
        if wn < 1e-6:
            continue
        wdir = wall / wn
        nrm = np.array([-wdir[1], wdir[0]])
        if np.dot(nrm, centre - gc) < 0:
            nrm = -nrm                       # point INTO the field
        halfw = 0.5 * wn + GOAL_CARVE_MARGIN_CM * PPCM
        depth = rpx + extra
        base = gc - nrm * (0.5 * rpx)        # start just outside the edge so the
        p1 = base - wdir * halfw             # band is punched to the boundary
        p2 = base + wdir * halfw
        quad = np.array([p1, p2, p2 + nrm * depth, p1 + nrm * depth], np.int32)
        cv2.fillPoly(cm, [quad], 0)


def keepout_mask(shape, with_cross=True):
    """Inflated keep-out mask (uint8, 255 == no-go for the bot centre). Cached.
    with_cross=False omits the cross halo (walls + goals only): the cross is a
    drive-AROUND obstacle, checked separately from the body-corner wall check."""
    global _mask, _mask_shape
    h, w = shape[:2]
    if _mask_shape != (h, w):
        _mask, _mask_shape = {}, (h, w)
    if with_cross in _mask:
        return _mask[with_cross]
    if _quad is not None and _clear_cm > 0:
        # Uniform-clearance build: inflate in a rectified cm-space (so the band is
        # an even _clear_cm everywhere) and warp the result back to pixels, which
        # compensates the oblique camera. Outside the field maps to keep-out.
        H, (cw, ch) = field_homography(_quad)
        rpx = max(1, int(round(_clear_cm * PPCM)))
        cm = np.zeros((ch, cw), np.uint8)
        cm[:rpx, :] = 255; cm[-rpx:, :] = 255; cm[:, :rpx] = 255; cm[:, -rpx:] = 255
        if with_cross and _cross is not None:
            cpts = cv2.perspectiveTransform(
                _cross.astype(np.float32).reshape(-1, 1, 2), H).reshape(-1, 1, 2)
            cc = np.zeros((ch, cw), np.uint8)
            cv2.fillPoly(cc, [cpts.astype(np.int32)], 255)
            d = cv2.distanceTransform(cv2.bitwise_not(cc), cv2.DIST_L2, 5)
            cm = np.maximum(cm, (d <= rpx).astype(np.uint8) * 255)
        _carve_goals_cm(cm, H, cw, ch, rpx)   # open the band at the goals
        m = cv2.warpPerspective(cm, H, (w, h),
                                flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                borderValue=255)
    else:
        # Fallback (no field quad): legacy uniform-pixel inflation.
        m = np.full((h, w), 255, np.uint8)
        if with_cross and _cross is not None:
            cv2.fillPoly(m, [_cross.astype(np.int32).reshape(-1, 1, 2)], 255)
        if _robot_r > 0:
            dist = cv2.distanceTransform(cv2.bitwise_not(m), cv2.DIST_L2, 5)
            m = np.where(dist <= _robot_r, np.uint8(255), np.uint8(0))
    _mask[with_cross] = m
    return m


def in_keepout(u, v, shape, with_cross=True):
    """True if the robot CENTRE at (u,v) px is in the keep-out. with_cross=False
    checks walls + goals only (omits the cross halo)."""
    h, w = shape[:2]
    iu, iv = int(round(u)), int(round(v))
    if not (0 <= iu < w and 0 <= iv < h):
        return True   # off-frame ahead == treat as boundary
    return keepout_mask(shape, with_cross)[iv, iu] > 0


def path_blocked(u, v, heading_deg, shape, look_px=PATH_LOOK_PX):
    """True if driving forward from centre (u,v) along heading enters keep-out.

    The mask is already inflated by the robot radius, so we only look a short
    control-step ahead of the CENTRE, not the whole robot length.
    """
    a = np.radians(heading_deg)
    for t in (look_px * 0.5, look_px):
        if in_keepout(u + t * np.cos(a), v + t * np.sin(a), shape):
            return True
    return False


def in_field(u, v, margin=0):
    """True if (u,v) px is inside the calibrated field quad (+margin). Used to
    reject balls OUTSIDE the field -- e.g. balls scored out the goal -- as targets."""
    if _quad is None:
        return True
    return cv2.pointPolygonTest(_quad.astype(np.int32).reshape(-1, 1, 2),
                                (float(u), float(v)), True) >= -margin


def field_clearance(u, v):
    """Signed distance (px) from (u,v) to the field edge: + inside, - outside.
    Used for ROUTING so a detour waypoint leaves room for the whole robot body
    (not just the small runtime band)."""
    if _quad is None:
        return 1e9
    return cv2.pointPolygonTest(_quad.astype(np.int32).reshape(-1, 1, 2),
                                (float(u), float(v)), True)


WALL_NEAR_CM = 13.0       # a ball within this of a field edge is a "wall ball"
WALL_STANDOFF_CM = 28.0   # perpendicular standoff out from a wall ball


def wall_approach(ball_uv, standoff_cm=WALL_STANDOFF_CM, near_cm=None):
    """For a ball near a wall: the PERPENDICULAR approach -- (standoff_px, heading_deg)
    where the robot sits straight out from the ball and drives DIRECTLY at it/the wall
    (never at an angle, which would clip the wall). None if the ball isn't near a wall.
    Computed in the rectified cm-space so the standoff is square to the wall.
    `near_cm` overrides the trigger distance (default WALL_NEAR_CM): used as a
    FALLBACK for the 13-28cm band, where a ball is too far out to be a strict
    wall ball but close enough that the angled approach gets keep-out-blocked."""
    if _quad is None:
        return None
    H, (cw, ch) = field_homography(_quad)
    bc = cv2.perspectiveTransform(np.array([[[float(ball_uv[0]), float(ball_uv[1])]]], np.float32), H)
    bx, by = float(bc[0, 0, 0]), float(bc[0, 0, 1])
    # nearest cm-rect edge + its inward normal (axis-aligned in cm-space)
    cands = [(bx, (1.0, 0.0)), (cw - bx, (-1.0, 0.0)), (by, (0.0, 1.0)), (ch - by, (0.0, -1.0))]
    d, n = min(cands, key=lambda c: c[0])
    if d > (near_cm if near_cm is not None else WALL_NEAR_CM) * PPCM:
        return None
    sx, sy = bx + n[0] * standoff_cm * PPCM, by + n[1] * standoff_cm * PPCM
    sp = cv2.perspectiveTransform(np.array([[[sx, sy]]], np.float32), np.linalg.inv(H))
    spx, spy = float(sp[0, 0, 0]), float(sp[0, 0, 1])
    heading = float(np.degrees(np.arctan2(ball_uv[1] - spy, ball_uv[0] - spx)))
    return (spx, spy), heading


def on_cross(u, v, margin=CROSS_MARGIN_PX):
    """True if (u,v) is on (or within margin of) the red cross footprint."""
    if _cross is None:
        return False
    return cv2.pointPolygonTest(_cross.astype(np.int32).reshape(-1, 1, 2),
                                (float(u), float(v)), True) >= -margin


def seg_clear_of_cross(a, b, clearance):
    """True if the straight segment a->b stays more than `clearance` px from the
    raw cross footprint (so a body of half-extent `clearance` driving along it
    clears the cross). Walls are NOT checked here -- cross only."""
    if _cross is None:
        return True
    n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / 20.0))
    for i in range(n + 1):
        t = i / n
        if on_cross(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, margin=clearance):
            return False
    return True


def cross_detour(a, b, shape, clearance):
    """A waypoint PATH (list of (x,y)) routing a->b AROUND the cross, or None if
    the direct path is already clear (or no detour works). Routes via the corners
    of the cross's clearance-expanded bbox: tries single corners, then adjacent
    corner pairs (over the top / under the bottom / around a side), and returns
    the shortest path whose every leg clears the cross and whose every waypoint is
    drivable. With clearance ~ the robot half-extent the cross zone spans most of
    the field height, so opposite-side routes need the two-corner (go-around) form."""
    if _cross is None or seg_clear_of_cross(a, b, clearance):
        return None
    xs = _cross[:, 0].astype(float); ys = _cross[:, 1].astype(float)
    x0, y0 = xs.min() - clearance, ys.min() - clearance
    x1, y1 = xs.max() + clearance, ys.max() + clearance
    TL, TR, BR, BL = (x0, y0), (x1, y0), (x1, y1), (x0, y1)
    h, w = shape[:2]

    def drivable(p):
        # the WHOLE robot body must fit at the waypoint: keep the centre >=
        # `clearance` (~robot radius) from any wall. Cross clearance is already
        # guaranteed by placing waypoints at the cross bbox + clearance.
        return 0 <= p[0] < w and 0 <= p[1] < h and field_clearance(p[0], p[1]) >= clearance

    def legs_clear(pts):
        path = [a] + pts + [b]
        return all(seg_clear_of_cross(path[i], path[i + 1], clearance)
                   for i in range(len(path) - 1))

    def length(pts):
        path = [a] + pts + [b]
        return sum(np.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
                   for i in range(len(path) - 1))

    cands = [[c] for c in (TL, TR, BR, BL)]                       # single corner
    for p, q in ((TL, TR), (TR, BR), (BR, BL), (BL, TL),         # adjacent pairs, both ways
                 (TR, TL), (BR, TR), (BL, BR), (TL, BL)):
        cands.append([p, q])
    valid = [p for p in cands if all(drivable(wp) for wp in p) and legs_clear(p)]
    return min(valid, key=length) if valid else None


def overlay(frame, alpha=0.4):
    """Copy of frame with the keep-out shaded red + field/cross outlined."""
    out = frame.copy()
    if _quad is None:
        return out
    ko = keepout_mask(frame.shape)
    layer = out.copy()
    layer[ko > 0] = (0, 0, 255)
    out = cv2.addWeighted(out, 1 - alpha, layer, alpha, 0)
    cv2.polylines(out, [_quad.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 2)
    if _cross is not None:
        cv2.polylines(out, [_cross.astype(np.int32).reshape(-1, 1, 2)], True, (255, 0, 255), 2)
    for name, col in (('A', (255, 0, 0)), ('B', (0, 165, 255))):   # A blue, B orange
        g = _goals.get(name)
        if g is None:
            continue
        c, e1, e2 = g.astype(int)
        cv2.line(out, tuple(e1), tuple(e2), col, 6)        # the opening
        cv2.circle(out, tuple(c), 6, col, -1)              # aim point
        cv2.putText(out, name, (c[0] + 8, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
    return out


if __name__ == '__main__':
    # quick offline check: python3 boundary.py [frame.jpg]
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else 'ml/dataset/images/f_0214.jpg'
    img = cv2.imread(path)
    q, c = auto_detect(img)
    set_calibration(q, c, ROBOT_R_PX, (img.shape[1], img.shape[0]))
    print('field:', None if q is None else q.tolist())
    print('cross pts:', None if c is None else len(c))
    cv2.imwrite('/tmp/boundary_check.jpg', overlay(img))
    print('wrote /tmp/boundary_check.jpg  ready=%s robot_r=%d' % (ready(), _robot_r))
