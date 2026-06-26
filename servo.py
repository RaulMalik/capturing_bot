"""Image-space visual servoing. No homography, no calibration.

Everything here works in pixels. The bot's pose comes from bot_pose() (markerless
ML detector by default, or the ArUco marker); balls come from the ML detector in
pixel space; walls and the cross are the red mask. We steer the bot so its
*scoop-forward* direction points at the target ball, drive in, then hand off to
capture.

Measured sign conventions on this robot (do not "fix" without re-measuring):
  - drive(+,+) moves the robot SCOOP-FIRST, which is the marker_theta + 180
    direction (the marker's arrow points at the bot's back). So:
        forward_heading = norm(marker_theta + 180)
  - drive(left > right) INCREASES heading. With herr = desired - forward_heading
    and steer = KP*herr, left = base + steer, right = base - steer converges.
"""
import os
import time
import numpy as np
import cv2
import boundary
import robot_detect
from detect_balls import walls_mask
from ml.detect_ml import find_balls_px
from ml import cage_detect

VERBOSE = False   # set True to log per-loop telemetry from servo_to_ball

# Pose source. True = markerless ML detector (ml/robot.pt, no ArUco marker on the
# bot); False = the ArUco marker via perception.pose_px. The markerless heading
# is scoop-forward directly, so bot_pose() cancels forward_heading's marker +180.
USE_MARKERLESS = True

# --- pose sanity gates (markerless) --------------------------------------
# The pose model takes the best detection in the frame; without these it can
# latch onto whatever scores highest -- including a spectator's shoe on the red
# floor past the wall. Both gates only reject things the real robot can't be, so
# a legitimate pose is never thrown away.
POSE_OUTFIELD_TOL_PX = 25  # reject a pose whose CENTRE is more than this far OUTSIDE the
                           # field quad. The robot centre is always well inside; shoes sit
                           # 100px+ past the wall, so this kills them with margin to spare.
POSE_TELEPORT_PX = 450     # reject a pose that jumps more than this from the previous
                           # (fresh) pose in one control step -- a physically impossible
                           # leap == a false detection. Skipped right after any miss (no
                           # fresh reference), so it never rejects a re-acquired pose.

# --- tunables (image space) ----------------------------------------------
BASE_SPEED = 22            # approach speed near the target (<=200px). Capture/commit/
                           # shoot/pivot keep their own slower speeds.
CRUISE_SPEED = 30          # far-field travel speed: the long haul to the ball runs faster,
                           # then ramps back DOWN to BASE_SPEED by CRUISE_FULL_PX so the final
                           # approach into NEAR_PX is unchanged. Set == BASE_SPEED to disable.
                           # See _fwd_speed().
CRUISE_FULL_PX = 360       # distance (px) at/above which full CRUISE_SPEED applies. Between 200px
                           # (BASE_SPEED) and here the forward speed ramps up linearly; below 200px
                           # the existing near-ball approach taper is used unchanged.
MIN_SPEED = 14
KP_STEER = 0.45            # deg heading error -> wheel differential
KD_STEER = 0.10            # damping on heading-error RATE. The camera+inference lag
                           # (~0.2s) turns pure-P steering into an oscillator near the
                           # target; the derivative term absorbs the overshoot.
STEER_DIST_CAP = 0.12      # steer authority tapers with distance: max|steer| =
                           # clamp(STEER_DIST_CAP*dist, 6, BASE). Far away full
                           # authority; near the target the wheels can no longer
                           # spin the bot into the wiggle.
HEADING_CUTOFF = 35.0      # above this error, pivot in place (base=0)
NEAR_PX = 145              # stop servo here; capture then creeps the ball into the cage.
LOOP_HZ = 12
LOST_GRACE = 1.0           # s without a marker before stopping
FWD_LOOK_PX = 110          # how far ahead to check for a red obstacle (fallback)
RED_BLOCK = 40             # red pixels in the look-ahead box -> blocked (fallback)
CROSS_CLEAR_PX = 120       # robot half-extent: keep the CENTRE path this far from the raw
                           # cross (drive-around clearance), checked separately from the
                           # body-corner WALL check so the body can graze past the cross's
                           # halo without a false stop.
ROUTE_CLEAR_PX = 170       # cross_detour: detour waypoints must clear walls AND the cross by
                           # this (robot half-diagonal pivot margin, kept > CROSS_CLEAR_PX so the
                           # detour legs don't re-trip the body-corner stop).
BACK_LOOK_PX = 35          # wall check: a forward corner blocks only if it ENTERED the wall
                           # keep-out from open space this far behind it. Lets the bot drive
                           # PARALLEL along a wall (corner already in the band) instead of
                           # false-stopping.

# Leading-edge collision check (markerless): the robot stops when its FRONT enters
# the keep-out. The front is the ML scoop keypoint when available, else this far
# ahead of the centre; FRONT_HALF_PX spreads the check across the front width.
FRONT_REACH_PX = 80
FRONT_HALF_PX = 75

# Capture geometry (measured): the cage entrance sits ~130px ahead of the
# marker. A ball there reads low-confidence (it's behind the bars / against the
# bot, out of the training distribution), so capture uses a lower conf and
# closes the cage as soon as the ball reaches the entrance instead of creeping.
SCOOP_FWD_PX = 100         # forward offset (px) to the scoop
CLOSE_FWD_PX = 132         # close only once the ball actually reaches the cage
CLOSE_LAT_PX = 30          # ...and is centred on the scoop (~6cm)
CAPTURE_CONF = 0.15        # low so the dimmer orange ball still locks at range
CREEP_SPEED = 6            # slow final approach so the ball rolls UNDER, not away
SONAR_TRIG_MIN = 18.0      # cm: sonar below this == ball under the arm
SONAR_TRIG_FRAC = 0.4      # ...or below this fraction of the open-field baseline
KLAT = 0.5                 # px lateral offset -> wheel differential (centre the ball)
LAT_OK = 7                 # px: advance at full creep only when this centred
LAT_TIGHT = 10             # px (~2cm): ball centred enough to enter the narrow cage
LAT_DEADBAND = 10          # px: below this lateral error, drive STRAIGHT (no steering).
                           # Micro-steering right at the ball WIGGLES it out of the cage
                           # -- the approach already lines the ball up dead-ahead.
UNDER_FWD_PX = 75          # forward offset at which a centred ball is under the arm (the seat
                           # the commit creeps to).
SONAR_CONFIRM = 20.0       # cm: a real catch reads this close under the arm (solids ~6-8)
# --- GEOMETRIC cage capture --------------------------------------------------
# We KNOW the robot's pose and the ball's exact position + radius, so "is the ball
# in the cage" is pure geometry -- no sonar, no occlusion guessing. The cage spot
# is where a ball sits, in ROBOT coords (forward along heading, lateral perpendicular),
# when it is securely caught. Defaults are ballpark; calibrate_cage.py measures the
# real values per robot into cage.npz (loaded by servo.load_cage()).
CAGE_FWD = 105.0         # forward offset (px) of a caged ball -- drive the ball to here
CAGE_LAT = 0.0           # lateral offset (px) of the cage centre (0 = on the scoop axis)
CLOSE_TOL_FWD = 3.0      # close once fwd <= CAGE_FWD + this (right AT the measured cage depth)
CAGE_TOL_LAT = 16.0      # |lateral error| must be under this to close (ball is centred)
AIM_TOL_PX = 9.0         # |lateral error| under this == aimed. We PIVOT IN PLACE to reach
                         # this, THEN drive dead-straight in -- steering WHILE approaching
                         # swings the scoop off the ball (a diff-drive can't strafe).
PIVOT_MIN = 14           # min pivot wheel speed to overcome stiction
SCOOP_S = 0.45           # creep forward WHILE the hatch closes, to SCOOP the ball in (vs
                         # stop-then-close, which lets the closing hatch nudge it back out)
CONFIRM_BACK_SPEED = 22  # after closing, back up to read where the ball ended up
CONFIRM_BACK_S = 0.7     # ~12cm, enough to separate a caged ball (at the cage) from one
                         # left on the floor (now much further ahead of the backed-up bot)
CAGE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cage.npz')
# --- commit capture: drive in on heading + ball location, centre, commit
# forward, close; sonar confirms ---
CAGE_SLOPE = 0.0         # cage lateral target = CAGE_SLOPE*fwd; 0 == aim dead-ahead
AIM_LAT_PX = 0.0         # constant lateral aim offset (px); 0 == aim dead-ahead
COMMIT_S = 0.55          # creep-forward time before the close (pull the ball fully under)
COMMIT_SPEED = 9         # commit creep speed
TUCK_MAX_S = 0.7         # _tuck_in: after the close-trigger fires (ball occluded at the lip,
                         # still short of the seat), creep CLOSED-LOOP until the ball reaches
                         # the SEAT (fwd<=UNDER_FWD_PX), capped at this long. Bounded by the wall guard.
CENTER_DWELL_S = 1.2     # lined up at the mouth this long w/o occlusion -> commit+close anyway
# --- closed-loop commit (cage classifier IN the loop) ------------------------
COMMIT_MAX_S = 1.6       # cap on the final commit creep
CAGE_WATCH_HITS = 2      # consecutive non-empty cage reads during the creep -> CLOSE now.
                         # (arm-up reads are out-of-distribution, so this only TRIGGERS a
                         # close; _confirm_cage with the hatch shut is still the honest check,
                         # so a misread here costs one re-try, never a fake catch.)
CAGE_CONFIRM_MIN = 4     # _confirm_cage: need >= this of 5 post-backup reads non-empty to
                         # call CAUGHT. The confirm BACK-UP biases toward false-MISSED (ball
                         # stays on the field, re-caught by the retry sweeps) over false-CAUGHT
                         # (wastes a whole goal trip).
STEER_NEAR_GAIN = 0.15   # taper the creep steer cap: max|steer| = GAIN*(fwd-UNDER_FWD_PX)
STEER_NEAR_MIN = 2.0     # ...floored here (a small nudge still allowed) and
STEER_NEAR_MAX = 6.0     # ...capped here. With CREEP_SPEED=6 a bigger cap allows near-pivot
                         # arcs AT the ball -- the scoop swings sideways across the ball and
                         # knocks it away. This keeps the arc shallow; big errors are fixed by a
                         # STOP+re-aim pivot (REAIM_LAT_PX) instead of an arc.
# --- aligned capture handoff -------------------------------------------------
# Stop-coast plus the arm-raise (and the arm-up pose-appearance shift) can un-align
# the bot while it stands still. A diff-drive cannot strafe that away at ~30cm and
# arcing swings the scoop across the ball, so: pivot-in-place FIRST (the ball is
# still far enough out that a pivot cannot touch it), then creep dead-straight.
AIM_START_DEG = 5.0      # capture(): if the ball is more off-axis than this at start,
                         # pivot to face it BEFORE creeping
REAIM_LAT_PX = 28        # capture(): mid-creep, if |err| exceeds this while still at
                         # range, STOP and re-pivot instead of arcing at the ball
REAIM_MIN_FWD = 150      # ...only while the ball is at least this far ahead (a pivot
                         # right at the mouth would clip the ball)
# --- frozen-pixel ball tracking ----------------------------------------------
# The ball is STATIC and the camera is FIXED, so once locked its pixel cannot
# really move. Partial occlusion under the arm shifts the detected centroid, so
# gate + EMA the updates so steering tracks the BALL, not the noise.
FREEZE_FWD_PX = 200      # inside this range the lock is EMA-gated
FREEZE_JUMP_PX = 32      # close-range detection jumps bigger than this are ignored
FREEZE_ALPHA = 0.35      # EMA gain for accepted close-range updates
# --- damped pivot ------------------------------------------------------------
# A constant floored pivot at 12Hz with ~0.2s camera latency overshoots the
# tolerance window at small errors and oscillates. Near the target, pivot in short
# PULSES and re-measure while STATIONARY (a fresh frame, latency flushed) so lag
# never enters the loop.
PIVOT_FLOOR = 9          # min wheel cmd that reliably moves (just above stiction)
PIVOT_NEAR_DEG = 15.0    # below this error, switch to pulse-and-settle mode
PIVOT_PULSE_S = 0.12     # max pulse length near the target (scales with the error)
PIVOT_KP = 0.63          # continuous-phase pivot gain
# --- wall-ball flush capture: a ball pressed to a wall is approached PERPENDICULAR
# (never at an angle -- an angled run-in clips the wall == minus points) from a
# standoff square to the wall, then the scoop is driven DEAD STRAIGHT at the wall so
# the whole front lands flush at once. The keep-out is intentionally NOT checked on
# the flush leg (we MEAN to reach the wall); perpendicular + gentle speed keeps it safe.
WALL_FLUSH_SPEED = 12    # gentle straight-in speed for the flush drive
WALL_FLUSH_MAX_S = 4.0   # time cap on the flush drive
# -------------------------------------------------------------------------


def _norm(a):
    return ((a + 180.0) % 360.0) - 180.0


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _fwd_speed(dist):
    """Forward travel speed as a function of distance-to-target (px).

    Far field (>=CRUISE_FULL_PX): full CRUISE_SPEED for a fast haul to the ball.
    Mid (200..CRUISE_FULL_PX): ramp linearly from BASE_SPEED up to CRUISE_SPEED.
    Near (<200px): the BASE_SPEED approach taper for the catch-critical final
    approach into NEAR_PX.
    """
    if dist >= 200.0:
        ramp = _clamp((dist - 200.0) / (CRUISE_FULL_PX - 200.0), 0.0, 1.0)
        return BASE_SPEED + (CRUISE_SPEED - BASE_SPEED) * ramp
    return MIN_SPEED + (BASE_SPEED - MIN_SPEED) * _clamp(dist / 200.0, 0.3, 1.0)


def forward_heading(theta_marker):
    """Scoop-first heading from the marker facing (measured: +180)."""
    return _norm(theta_marker + 180.0)


_last_front = None   # ML scoop keypoint from the latest bot_pose(), or None
_last_box = None     # ML detection box (x1,y1,x2,y2) = full robot extent, or None
_last_pose = None    # latest (u, v, theta) from bot_pose(), for the recorder overlay
_last_balls = []     # latest ball detections, for the recorder overlay (set by the loop)
_last_target = None  # (u, v, color) currently targeted, for the recorder overlay
DELIVER_PHASE = 'idle'   # current phase label (delivery + collect loop), for the recorder


def _stash_balls(balls, target=None):
    """Publish the latest balls (+ optional target) for the recorder overlay."""
    global _last_balls, _last_target
    _last_balls = balls
    if target is not None:
        _last_target = target


# --- per-loop capture-frame debug dump (off unless a dir is set) -------------
# Dump the EXACT frame each control loop acted on, annotated with the heading, the
# tracked ball, the lateral error, and the wheel command (turn = L-R). test_capture
# turns it on; collect_all leaves it off (None) so normal runs are unaffected.
CAPTURE_DBG_DIR = None
_dbg_i = 0


def capture_debug(dirpath):
    """Enable/disable per-loop capture-frame dumping. Pass a dir to turn ON (it is
    cleared first), or None to turn OFF."""
    global CAPTURE_DBG_DIR, _dbg_i
    CAPTURE_DBG_DIR = dirpath
    _dbg_i = 0
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)
        for f in os.listdir(dirpath):
            if f.endswith('.jpg'):
                os.remove(os.path.join(dirpath, f))


def _cap_dbg(frame, pose, tgt, fwd, lat, err, left, right, phase):
    """Save one annotated control-loop frame (no-op unless CAPTURE_DBG_DIR is set)."""
    global _dbg_i
    if not CAPTURE_DBG_DIR or frame is None:
        return
    out = frame.copy()
    if pose is not None:
        bu, bv, th = pose
        a = np.radians(forward_heading(th))
        c, s = np.cos(a), np.sin(a)
        cv2.circle(out, (int(bu), int(bv)), 8, (0, 255, 0), -1)
        cv2.arrowedLine(out, (int(bu), int(bv)),
                        (int(bu + 130 * c), int(bv + 130 * s)), (0, 255, 0), 3)   # heading
        sx, sy = bu + fwd * c, bv + fwd * s                  # the scoop axis at the ball's range
        cv2.circle(out, (int(sx), int(sy)), 5, (255, 255, 0), -1)
        if tgt is not None:                                  # red line = the lateral error
            cv2.line(out, (int(sx), int(sy)), (int(tgt[0]), int(tgt[1])), (0, 0, 255), 2)
    if tgt is not None:
        cv2.circle(out, (int(tgt[0]), int(tgt[1])), 14, (0, 165, 255), 2)
    for i, t in enumerate(("%s  fwd=%.0f lat=%+.0f err=%+.1f" % (phase, fwd, lat, err),
                           "drive L=%d R=%d  turn=%d" % (left, right, left - right))):
        y = 50 + i * 46
        cv2.putText(out, t, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6)
        cv2.putText(out, t, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
    cv2.imwrite(os.path.join(CAPTURE_DBG_DIR, "%04d.jpg" % _dbg_i), out)
    _dbg_i += 1


def bot_pose(frame, pe):
    """Bot pose as (u, v, theta) where forward_heading(theta) is scoop-forward.

    Keeping that contract means every downstream call (fh = forward_heading(th))
    is identical in both modes. Marker mode returns the marker theta. Markerless
    mode (robot_detect) gives the scoop-forward heading DIRECTLY, so we return
    heading-180 to cancel forward_heading's +180. Returns None if the bot is not
    seen. NOTE: theta here is NOT the marker angle in markerless mode -- only ever
    feed it through forward_heading().
    """
    global _last_front, _last_box, _last_pose
    if USE_MARKERLESS:
        prev = _last_pose   # fresh: None whenever the previous call missed (no reference)
        # Drop any detection whose centre is outside the field quad.
        keep = (lambda u, v: boundary.in_field(u, v, margin=POSE_OUTFIELD_TOL_PX)) \
            if boundary.ready() else None
        p = robot_detect.robot_pose_ml_full(frame, keep=keep)
        if p is not None and prev is not None:                  # teleport guard
            du, dv = p[0] - prev[0], p[1] - prev[1]
            if du * du + dv * dv > POSE_TELEPORT_PX * POSE_TELEPORT_PX:
                p = None                                         # impossible leap -> miss
        if p is None:
            _last_front = _last_box = _last_pose = None
            return None
        u, v, heading, _conf, front, _back, box = p
        _last_front, _last_box = front, box   # box = full robot extent for collision
        _last_pose = (u, v, _norm(heading - 180.0))
        return _last_pose
    _last_front = _last_box = None
    _last_pose = pe.pose_px(frame)
    return _last_pose


ASSOC_GATE = 90   # px: only follow a ball within this of the locked target


def _track(balls, tu, tv, gate=ASSOC_GATE):
    """Lock onto one ball: return the nearest ball to (tu,tv) only if it is
    within `gate`, else keep (tu,tv). Stops the target hopping between balls
    when several are on the field."""
    if not balls:
        return tu, tv, False
    b = min(balls, key=lambda x: np.hypot(x['u']-tu, x['v']-tv))
    if np.hypot(b['u']-tu, b['v']-tv) <= gate:
        return b['u'], b['v'], True
    return tu, tv, False


def _track_frozen(balls, tu, tv, fwd):
    """Close-range lock for a STATIC ball under a FIXED camera: its pixel cannot
    really move, so inside FREEZE_FWD_PX detection updates are jump-gated and
    EMA-blended instead of taken raw. The close-range centroid wanders as the
    arm/cage partially occludes the ball; gating that off keeps steering off the
    noise. Returns (u, v, seen) like _track."""
    if not balls:
        return tu, tv, False
    b = min(balls, key=lambda x: np.hypot(x['u']-tu, x['v']-tv))
    jump = np.hypot(b['u'] - tu, b['v'] - tv)
    if fwd > FREEZE_FWD_PX:                       # at range: behave like _track
        if jump <= ASSOC_GATE:
            return b['u'], b['v'], True
        return tu, tv, False
    if jump > FREEZE_JUMP_PX:                     # close: a big jump is occlusion
        return tu, tv, jump <= ASSOC_GATE         # noise -- keep the locked pixel
    u = tu + FREEZE_ALPHA * (b['u'] - tu)         # small updates: EMA-blend
    v = tv + FREEZE_ALPHA * (b['v'] - tv)
    return u, v, True


def _ahead_blocked(frame, u, v, fh):
    """True if the robot's LEADING EDGE (scoop front + its corners) is in the
    keep-out -- i.e. the front has reached the red zone. Uses the ML front
    keypoint when available (set by bot_pose), else a geometric front point
    FRONT_REACH_PX ahead of the centre. Falls back to the red look-ahead box on
    walls_mask when there's no calibration.
    """
    if boundary.ready():
        a = np.radians(fh)
        hx, hy = np.cos(a), np.sin(a)
        sh = frame.shape
        # A point is "entering" the wall keep-out if it is in the keep-out AND the
        # spot a step BEHIND it (along -heading) is NOT -- i.e. it is crossing in
        # from open space (driving INTO a wall), as opposed to already sitting in a
        # wall's band and moving PARALLEL along it.
        def entering(px, py):
            return (boundary.in_keepout(px, py, sh, with_cross=False) and not
                    boundary.in_keepout(px - BACK_LOOK_PX * hx, py - BACK_LOOK_PX * hy,
                                        sh, with_cross=False))

        # WALLS + goal edges: the body's forward (leading) corners must not drive
        # INTO them. Cross excluded here (handled below as a drive-around).
        if _last_box is not None:
            x1, y1, x2, y2 = _last_box
            for cx, cy in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
                if (cx - u) * hx + (cy - v) * hy > 0 and entering(cx, cy):
                    return True
        else:
            fx, fy = u + FRONT_REACH_PX * hx, v + FRONT_REACH_PX * hy
            lx, ly = -hy, hx
            for off in (0.0, FRONT_HALF_PX, -FRONT_HALF_PX):
                if entering(fx + off * lx, fy + off * ly):
                    return True
        # CROSS: a drive-AROUND obstacle, not a wall to park at. Block only if the
        # CENTRE's forward path runs into it (centre kept CROSS_CLEAR_PX from the raw
        # cross == body clears), so the bot can still graze past it on the side.
        if any(boundary.on_cross(u + t * hx, v + t * hy, margin=CROSS_CLEAR_PX)
               for t in (FRONT_REACH_PX * 0.5, FRONT_REACH_PX, FRONT_REACH_PX * 1.5)):
            return True
        return False
    red = walls_mask(frame)
    au = int(u + FWD_LOOK_PX * np.cos(np.radians(fh)))
    av = int(v + FWD_LOOK_PX * np.sin(np.radians(fh)))
    h, w = red.shape
    if not (0 <= au < w and 0 <= av < h):
        return True  # looking off-frame ahead == treat as boundary
    box = red[max(0, av-20):av+20, max(0, au-20):au+20]
    return int((box > 0).sum()) > RED_BLOCK


def servo_to_ball(bot, cam, pe, color, seed_uv, timeout=20.0):
    """Drive (image space) until the target ball is within NEAR_PX of the bot.

    color/seed_uv identify which ball to chase; we re-acquire the nearest ball
    of that colour to the seed each frame so detection flicker doesn't matter.
    Returns (reached, last_ball_uv).
    """
    start = time.time()
    dt = 1.0 / LOOP_HZ
    last_seen = time.time()
    tu, tv = seed_uv
    nloop = 0
    prev_herr = None
    while time.time() - start < timeout:
        loop_t = time.time()
        nloop += 1
        frame, _ = cam.read()
        if frame is None:
            continue
        pose = bot_pose(frame, pe)
        if pose is None:
            bot.stop()
            if time.time() - last_seen > LOST_GRACE:
                # marker lost: creep back to bring it into view, then retry
                bot.drive(-16, -16); time.sleep(0.25); bot.stop()
                last_seen = time.time()
            time.sleep(0.05)
            continue
        last_seen = time.time()
        bu, bv, th = pose
        fh = forward_heading(th)

        # re-acquire the locked target (gated, so it won't hop to another ball)
        all_balls = find_balls_px(frame)
        _stash_balls(all_balls, (tu, tv, color))     # for the recorder overlay
        balls = [b for b in all_balls if b['color'] == color]
        tu, tv, _ = _track(balls, tu, tv)

        dist = np.hypot(tu - bu, tv - bv)
        if dist < NEAR_PX:
            bot.stop()
            # ALIGNED handoff: finish pointing at the ball so capture() starts
            # dead-straight (stop-coast + the arm-raise would otherwise un-align it).
            _pivot_to_face(bot, cam, pe, (tu, tv), tol=4.0, timeout=3.0)
            return True, (tu, tv)

        desired = np.degrees(np.arctan2(tv - bv, tu - bu))
        herr = _norm(desired - fh)

        # safety: don't drive into a wall or the cross
        if abs(herr) < HEADING_CUTOFF and _ahead_blocked(frame, bu, bv, fh):
            bot.stop()
            print("  servo: red ahead, stopping (obstacle/boundary)")
            return False, (tu, tv)

        # P + D steering: the derivative absorbs the latency-induced overshoot;
        # the distance-tapered cap keeps close-range corrections shallow.
        dherr = 0.0 if prev_herr is None else _clamp((herr - prev_herr) / dt, -90, 90)
        prev_herr = herr
        scap = _clamp(STEER_DIST_CAP * dist, 6.0, BASE_SPEED)
        steer = _clamp(KP_STEER * herr + KD_STEER * dherr, -scap, scap)
        if abs(herr) > HEADING_CUTOFF:
            left, right = steer, -steer            # pivot in place
        else:
            fwd = _fwd_speed(dist)
            left, right = fwd + steer, fwd - steer
        left = int(_clamp(left, -CRUISE_SPEED, CRUISE_SPEED))
        right = int(_clamp(right, -CRUISE_SPEED, CRUISE_SPEED))
        if VERBOSE and nloop % 5 == 0:
            print("  [servo] bot(%.0f,%.0f) fwd_head %.0f desired %.0f herr %.0f dist %.0f drive(%d,%d)"
                  % (bu, bv, fh, desired, herr, dist, left, right))
        _f, _l = _ball_offset(bu, bv, fh, {'u': tu, 'v': tv})
        _cap_dbg(frame, pose, (tu, tv), _f, _l, herr, left, right, 'approach')
        bot.drive(left, right)

        spent = time.time() - loop_t
        if spent < dt:
            time.sleep(dt - spent)

    bot.stop()
    return False, (tu, tv)


def route_around_cross(bot, cam, pe, target_uv, timeout=20.0):
    """If the straight path from the bot to target_uv is blocked by the cross,
    drive to a detour waypoint that goes around it FIRST. One-shot pre-move; the
    caller then servos straight to the target on the now-clear leg. Returns True
    if it routed (or no detour was needed), False if the bot wasn't seen."""
    frame, _ = cam.read()
    pose = bot_pose(frame, pe)
    if pose is None:
        return False
    bu, bv, _ = pose
    path = boundary.cross_detour((bu, bv), target_uv, frame.shape, ROUTE_CLEAR_PX)
    if not path:
        return True
    print("  route: cross in the way -> detour via " +
          " -> ".join("(%.0f,%.0f)" % (x, y) for x, y in path))
    for wp in path:
        servo_to_point(bot, cam, pe, wp, stop_px=POINT_TOL_PX, timeout=timeout)
    return True


def _ball_offset(bu, bv, fh_deg, ball):
    """Ball position relative to the bot, in (forward, lateral) px."""
    fh = np.radians(fh_deg)
    du, dv = ball['u'] - bu, ball['v'] - bv
    fwd = du * np.cos(fh) + dv * np.sin(fh)
    lat = -du * np.sin(fh) + dv * np.cos(fh)
    return fwd, lat


def _cage_ball(cam, pe, color):
    """If a ball of `color` is sitting at the scoop/cage, return its (fwd,lat)."""
    frame, _ = cam.read()
    pose = bot_pose(frame, pe)
    if pose is None:
        return None
    bu, bv, th = pose
    fh = forward_heading(th)
    for b in find_balls_px(frame, conf=CAPTURE_CONF):
        if b['color'] != color:
            continue
        fwd, lat = _ball_offset(bu, bv, fh, b)
        if 70 < fwd < 190 and abs(lat) < 70:
            return (fwd, lat)
    return None


def _close(bot, reason, captured=True):
    bot.stop()
    bot.scoop_to(0, speed=80); time.sleep(0.5)
    print("  close ({}) -> {}".format(reason, "CAPTURED" if captured else "stopped"))
    return captured


def _confirm_cage(bot, cam, pe, sonar_fallback=None):
    """Close the hatch, BACK UP a few cm, THEN confirm with the cage classifier
    (ml/cage.pt). The back-up is the anti-false-CAUGHT step: a truly CAGED ball is
    held by the shut hatch and rides with the bot (stays in the crop), but a ball
    merely at the cage mouth / on the floor ahead stays put and falls OUT of the crop
    as the bot reverses -> reads empty. So a ball at the crop EDGE can no longer fake
    a catch, and a marginal grab that would spill during the goal run is rejected here
    instead of wasting a delivery trip. CAUGHT needs >= CAGE_CONFIRM_MIN of 5 reads
    non-empty; empty == MISSED. Sonar fallback if the model isn't trained."""
    bot.stop()
    bot.scoop_to(0, speed=80); time.sleep(0.6)             # close + let the ball settle
    bot.drive(-CONFIRM_BACK_SPEED, -CONFIRM_BACK_SPEED)    # separate caged (rides along) from
    time.sleep(CONFIRM_BACK_S); bot.stop(); time.sleep(0.15)   # floor/mouth (left behind) ball
    if not cage_detect.ready():
        caught = sonar_fallback is not None and sonar_fallback < SONAR_CONFIRM
        print("  confirm: no cage model, sonar=%.1f -> %s" % (
            sonar_fallback if sonar_fallback is not None else -1, "CAUGHT" if caught else "MISSED"))
        return caught
    votes = []
    for _ in range(5):
        frame, _ = cam.read()
        pose = bot_pose(frame, pe)
        if pose:
            label, _conf = cage_detect.cage_state(frame, pose)
            votes.append(label)
        time.sleep(0.05)
    nonempty = sum(1 for v in votes if v != 'empty')
    caught = len(votes) >= CAGE_CONFIRM_MIN and nonempty >= CAGE_CONFIRM_MIN   # held after back-up
    print("  confirm (cage, post-backup): %s -> %s" % (votes, "CAUGHT" if caught else "MISSED"))
    return caught


def _cage_ball_in(frame, pose):
    """Single-frame: does the cage classifier read a ball (non-empty)? Used as an
    IN-THE-LOOP close trigger during the commit creep -- close the instant the ball
    is physically in the cage instead of guessing from distance. Returns False if
    there is no model (callers then fall back to occlusion/depth)."""
    if not cage_detect.ready():
        return False
    label, _conf = cage_detect.cage_state(frame, pose)
    return label != 'empty'


def _tuck_in(bot, cam, pe, tu, tv):
    """The close-trigger fires when the ball occludes under the front lip -- but that can be
    BEFORE it's seated (esp. at a smaller camera scale), so a fixed-time tuck leaves it short.
    Creep straight CLOSED-LOOP until the (frozen) ball reaches the SEAT (fwd<=UNDER_FWD_PX),
    capped at TUCK_MAX_S and stopped at a wall, so it closes on a seated ball."""
    t = time.time()
    while time.time() - t < TUCK_MAX_S:
        frame, _ = cam.read()
        pose = bot_pose(frame, pe)
        if pose is not None:
            bu, bv, th = pose
            fh = forward_heading(th)
            fwd, _ = _ball_offset(bu, bv, fh, {'u': tu, 'v': tv})
            if fwd <= UNDER_FWD_PX:                       # ball seated -> done
                break
            fx, fy = _box_front_center(bu, bv, fh)
            if boundary.ready() and boundary.field_clearance(fx, fy) <= 4:
                break                                    # at a wall -> don't ram
        bot.drive(COMMIT_SPEED, COMMIT_SPEED)
        time.sleep(0.04)


def _commit_capture(bot, cam, pe, color, tu, tv):
    """Closed-loop final commit. The ball is already lined up at the mouth, so drive
    PURE STRAIGHT -- no steering. A diff-drive can't strafe, so a turn at creep speed
    swings the scoop sideways off a centred ball. Watch the cage classifier and
    CLOSE the instant it reads a ball; if it
    never does, fall back to occlusion / cage-depth, and always finish on the honest
    hatch-shut _confirm_cage so a miss is reported (not faked) and the caller backs off
    instead of ramming further."""
    start = time.time()
    hits = occ = 0
    while time.time() - start < COMMIT_MAX_S:
        frame, _ = cam.read()
        pose = bot_pose(frame, pe)
        if pose is None:
            bot.drive(COMMIT_SPEED, COMMIT_SPEED); time.sleep(0.04); continue
        hits = hits + 1 if _cage_ball_in(frame, pose) else 0
        if hits >= CAGE_WATCH_HITS:                       # ball is IN -> seat it, then close.
            _tuck_in(bot, cam, pe, tu, tv)               # high-contrast ORANGE trips this at the
            bot.stop()                                    # cage MOUTH; without the tuck it closed
            return _confirm_cage(bot, cam, pe, sonar_fallback=bot.sonar())  # shallower than white
        bu, bv, th = pose
        fh = forward_heading(th)
        ab = find_balls_px(frame, conf=CAPTURE_CONF)
        bb = [b for b in ab if b['color'] == color]
        fwd0, _l0 = _ball_offset(bu, bv, fh, {'u': tu, 'v': tv})
        tu, tv, seen = _track_frozen(bb, tu, tv, fwd0)   # static ball: gate the noise
        _stash_balls(ab, (tu, tv, color))
        occ = occ + 1 if not seen else 0
        fwd, _lat = _ball_offset(bu, bv, fh, {'u': tu, 'v': tv})
        if occ >= 2 or fwd <= UNDER_FWD_PX:               # at the lip / under the arm
            _tuck_in(bot, cam, pe, tu, tv)               # creep CLOSED-LOOP to the seat, then close
            bot.stop()
            return _confirm_cage(bot, cam, pe, sonar_fallback=bot.sonar())
        _cap_dbg(frame, pose, (tu, tv), fwd, _lat, 0.0, COMMIT_SPEED, COMMIT_SPEED, 'commit')
        bot.drive(COMMIT_SPEED, COMMIT_SPEED)             # pure straight, frozen steer
        time.sleep(0.04)
    bot.stop()
    return _confirm_cage(bot, cam, pe, sonar_fallback=bot.sonar())


def load_cage(path=CAGE_PATH):
    """Override CAGE_FWD / CAGE_LAT from a calibration (calibrate_cage.py)."""
    global CAGE_FWD, CAGE_LAT
    if os.path.exists(path):
        d = np.load(path)
        CAGE_FWD, CAGE_LAT = float(d['fwd']), float(d['lat'])
        print("cage: fwd=%.0f lat=%.0f (from cage.npz)" % (CAGE_FWD, CAGE_LAT))
        return True
    print("cage: no cage.npz, using defaults fwd=%.0f lat=%.0f (run calibrate_cage.py)"
          % (CAGE_FWD, CAGE_LAT))
    return False


_CAP_ORIG = None
CAP_SCALE = 1.0


def apply_camera_scale():
    """Rescale the capture DEPTH constants (px, calibrated at boundary.CAPTURE_REF_PXCM) to
    the CURRENT camera scale, so the bot stops at the right PHYSICAL cage depth at ANY camera
    position -- the keep-out already adapts to the boundary; this makes capture adapt too.
    Idempotent (always rescales from the originals). Also sets CAP_SCALE for the live cage
    crop (ml.cage_detect reads boundary.camera_scale() itself). Call after boundary.load()."""
    global NEAR_PX, SCOOP_FWD_PX, CLOSE_FWD_PX, UNDER_FWD_PX, CAGE_FWD, _CAP_ORIG, CAP_SCALE
    if _CAP_ORIG is None:
        _CAP_ORIG = dict(NEAR_PX=NEAR_PX, SCOOP_FWD_PX=SCOOP_FWD_PX, CLOSE_FWD_PX=CLOSE_FWD_PX,
                         UNDER_FWD_PX=UNDER_FWD_PX, CAGE_FWD=CAGE_FWD)
    CAP_SCALE = boundary.camera_scale() if boundary.ready() else 1.0
    NEAR_PX = _CAP_ORIG['NEAR_PX'] * CAP_SCALE
    SCOOP_FWD_PX = _CAP_ORIG['SCOOP_FWD_PX'] * CAP_SCALE
    CLOSE_FWD_PX = _CAP_ORIG['CLOSE_FWD_PX'] * CAP_SCALE
    UNDER_FWD_PX = _CAP_ORIG['UNDER_FWD_PX'] * CAP_SCALE
    CAGE_FWD = _CAP_ORIG['CAGE_FWD'] * CAP_SCALE
    print("  capture geometry scaled to camera x%.3f  (UNDER_FWD %.0f, NEAR %.0f, SCOOP %.0f)"
          % (CAP_SCALE, UNDER_FWD_PX, NEAR_PX, SCOOP_FWD_PX))
    return CAP_SCALE


def capture(bot, cam, pe, color, ball_uv, timeout=8.0):
    """Drive over the ball, centre it laterally, then COMMIT straight forward and
    close the hatch. The arm must already be UP (raising it beside the ball kicks
    it away).

    Alignment discipline:
      1. PRE-AIM: stop-coast + the arm-raise shift the bot while it stands still.
         If the ball is more than AIM_START_DEG off-axis, pivot IN PLACE to face
         it first; at ~30cm a pivot cannot touch the ball, and the creep then
         starts dead-straight instead of arcing across the ball.
      2. FROZEN TRACKING: close-range detections are jump-gated + EMA'd
         (_track_frozen) so steering follows the static ball, not occlusion noise.
      3. RE-AIM, DON'T ARC: if the error grows past REAIM_LAT_PX while the ball
         is still at range, stop and pivot again -- a capped-steer arc at the
         ball swings the scoop across it."""
    tu, tv = ball_uv
    centered_near = False

    def aim(tol_deg=3.0):
        pose = _fresh_pose(bot, cam, pe)
        if pose is None:
            return
        if abs(_face_err(pose, (tu, tv))) > tol_deg:
            _pivot_to_face(bot, cam, pe, (tu, tv), tol=tol_deg, timeout=3.0)

    # 1. pre-aim: start the creep dead-straight at the ball
    pose0 = _fresh_pose(bot, cam, pe)
    if pose0 is not None and abs(_face_err(pose0, (tu, tv))) > AIM_START_DEG:
        print("  capture: pre-aim pivot (%.1f deg off-axis)" % _face_err(pose0, (tu, tv)))
        aim()

    start = time.time()        # timeout budget starts AFTER the pre-aim
    while time.time() - start < timeout:
        frame, _ = cam.read()
        pose = bot_pose(frame, pe)
        steer = 0.0
        fwd = lat = err = 0.0
        if pose:
            bu, bv, th = pose
            fh = forward_heading(th)
            all_balls = find_balls_px(frame, conf=CAPTURE_CONF)
            balls = [b for b in all_balls if b['color'] == color]
            fwd0, _l0 = _ball_offset(bu, bv, fh, {'u': tu, 'v': tv})
            tu, tv, seen = _track_frozen(balls, tu, tv, fwd0)
            _stash_balls(all_balls, (tu, tv, color))
            fwd, lat = _ball_offset(bu, bv, fh, {'u': tu, 'v': tv})
            err = lat - CAGE_SLOPE * fwd - AIM_LAT_PX   # lateral error vs the cage aim line
            # Steer on the ANGLE to the ball (atan2), not raw pixels -- the angle
            # auto-scales with distance so range error is not over-commanded.
            ang = np.degrees(np.arctan2(err, max(fwd, 1.0)))
            scap = _clamp(STEER_NEAR_GAIN * (fwd - UNDER_FWD_PX), STEER_NEAR_MIN, STEER_NEAR_MAX)
            steer = 0.0 if abs(err) < LAT_DEADBAND else _clamp(KP_STEER * ang, -scap, scap)
            if fwd < SCOOP_FWD_PX + 30 and abs(err) < LAT_TIGHT:
                centered_near = True
            elif abs(err) > REAIM_LAT_PX and fwd > REAIM_MIN_FWD:
                # error too big to trim with a shallow arc -- stop and re-point
                print("  capture: re-aim (err %+.0fpx at fwd %.0f)" % (err, fwd))
                bot.stop()
                aim()
                continue
            if not centered_near and _ahead_blocked(frame, bu, bv, fh):
                return _close(bot, "boundary ahead, ball not lined up", captured=False)

        if centered_near:
            # lined up at the mouth -> hand off to the closed-loop commit: creep PURE
            # STRAIGHT and let the cage classifier say when the ball is actually in,
            # instead of a blind timed push that over-corrects and rams.
            return _commit_capture(bot, cam, pe, color, tu, tv)

        left, right = int(CREEP_SPEED + steer), int(CREEP_SPEED - steer)
        _cap_dbg(frame, pose, (tu, tv), fwd, lat, err, left, right, 'center')
        bot.drive(left, right)
        time.sleep(0.05)
    bot.stop(); bot.scoop_to(0, speed=60)
    print("  capture timeout (ball never centred under the arm)")
    return False


def _drive_straight_to_ball(bot, cam, pe, color, ball_uv, timeout=WALL_FLUSH_MAX_S):
    """Drive DEAD STRAIGHT toward the ball (the bot is already squared up
    perpendicular to the wall). NO steering -- holding the perpendicular makes the
    whole front land flush at the wall instead of a corner clipping first. Stops
    when the ball reaches the scoop, the front reaches the wall, or on timeout."""
    tu, tv = ball_uv
    start = time.time()
    hits = 0
    while time.time() - start < timeout:
        frame, _ = cam.read()
        pose = bot_pose(frame, pe)
        if pose is None:
            bot.drive(WALL_FLUSH_SPEED, WALL_FLUSH_SPEED); time.sleep(0.05); continue
        bu, bv, th = pose
        fh = forward_heading(th)
        hits = hits + 1 if _cage_ball_in(frame, pose) else 0
        if hits >= CAGE_WATCH_HITS:                                # ball is IN -> stop, don't ram
            print("  wall: cage reads a ball -> closing"); break
        fx, fy = _box_front_center(bu, bv, fh)
        if boundary.ready() and boundary.field_clearance(fx, fy) <= 4:
            print("  wall: front flush at the wall"); break        # at the wall -> stop, no ram
        balls = [b for b in find_balls_px(frame, conf=CAPTURE_CONF) if b['color'] == color]
        tu, tv, _ = _track(balls, tu, tv)
        fwd, _lat = _ball_offset(bu, bv, fh, {'u': tu, 'v': tv})
        if fwd <= UNDER_FWD_PX:                                     # ball under the arm
            print("  wall: ball at the scoop (fwd %.0f)" % fwd); break
        _cap_dbg(frame, pose, (tu, tv), fwd, _lat, 0.0, WALL_FLUSH_SPEED, WALL_FLUSH_SPEED, 'wall')
        bot.drive(WALL_FLUSH_SPEED, WALL_FLUSH_SPEED)              # pure straight -> no angle
        time.sleep(0.05)
    bot.stop()


def capture_wall_ball(bot, cam, pe, color, ball_uv, near_cm=None):
    """Capture a ball pressed against a wall WITHOUT angling into the wall. Drives to
    a PERPENDICULAR standoff (square to the nearest wall), squares up, raises the arm,
    then drives DEAD STRAIGHT at the ball so the whole front lands flush at the wall
    (an angled run-in would clip a corner). Closes + confirms with the cage classifier,
    then backs straight off. `near_cm` widens the wall-ball trigger (fallback mode).

    Returns True/False if it handled the ball (caught/missed), or None if the ball is
    NOT near a wall (caller falls back to the normal approach + capture)."""
    appr = boundary.wall_approach(ball_uv, near_cm=near_cm)
    if appr is None:
        return None
    standoff, heading = appr
    # A wall ball under/over the cross can put the default standoff inside the
    # cross's centre-clearance halo, where every approach leg reads 'blocked'.
    # A SHORTER perpendicular standoff steps out of the halo (the flush drive
    # needs only a few cm of runway once squared up).
    if boundary.on_cross(standoff[0], standoff[1], margin=CROSS_CLEAR_PX):
        for sd in (20.0, 16.0):
            a2 = boundary.wall_approach(ball_uv, standoff_cm=sd, near_cm=near_cm)
            if a2 and not boundary.on_cross(a2[0][0], a2[0][1], margin=CROSS_CLEAR_PX):
                standoff, heading = a2
                print("  wall: standoff pulled in to %.0fcm (cross halo)" % sd)
                break
    print("  WALL ball: perpendicular approach, standoff (%.0f,%.0f) heading %.0f"
          % (standoff[0], standoff[1], heading))
    route_around_cross(bot, cam, pe, standoff)
    reached, _ = servo_to_point(bot, cam, pe, standoff, POINT_TOL_PX, face_uv=ball_uv, timeout=25.0)
    if not reached:
        # Blocked en route (typical when starting AT a wall after a delivery, or
        # when the ball sits near a corner so the direct leg brushes the adjacent
        # wall band): RETREAT toward mid-field first, then retry the standoff once.
        mid = _toward_field_center(standoff, frac=0.45)
        print("  wall: standoff leg blocked -- retreating via midfield (%.0f,%.0f)" % mid)
        servo_to_point(bot, cam, pe, mid, stop_px=POINT_TOL_PX + 40, timeout=15.0)
        route_around_cross(bot, cam, pe, standoff)
        reached, _ = servo_to_point(bot, cam, pe, standoff, POINT_TOL_PX,
                                    face_uv=ball_uv, timeout=25.0)
    if not reached:
        print("  wall: could not reach the perpendicular standoff")
        return False
    bot.stop(); time.sleep(SETTLE_S)
    bot.scoop_to(180, speed=60); time.sleep(0.9)        # arm up beside the ball FIRST:
    # raising the arm (and its pose-appearance shift) nudges the bot while it stands
    # still, so square AFTER the raise (mirroring the mid-field capture() pre-aim).
    _pivot_to_face(bot, cam, pe, ball_uv)               # square to face the ball (== wall-perp)
    bot.stop(); time.sleep(SETTLE_S)
    _drive_straight_to_ball(bot, cam, pe, color, ball_uv)   # flush, no angle
    caught = _confirm_cage(bot, cam, pe, sonar_fallback=bot.sonar())
    bot.drive(-DROP_BACK_SPEED, -DROP_BACK_SPEED); time.sleep(0.6); bot.stop()   # back STRAIGHT off
    if not caught:
        bot.scoop_to(0, speed=50); time.sleep(0.3)      # arm down for the next approach
    return caught


# === goal delivery ========================================================
# Mechanism (one ball, arm CLOSED while carrying): servo to a keep-out-safe
# standoff facing the gap -> open cage (drop the ball at the mouth) -> back away
# (ball ends in FRONT of the now-empty scoop) -> close cage -> push the ball
# forward through the opening. No active ejector. There is NO goal sensor, so a
# completed maneuver is NOT a confirmed score; we log whether a ball is still at
# the mouth after the push instead of claiming it went in.
#
# Distances are MEASURED-ish defaults; TUNE ON THE ROBOT with test_deliver.py.
DELIVER_STANDOFF_CM = 30.0   # how far in front of the goal to line up the run-in
POINT_TOL_PX = 70            # servo_to_point: "reached the target point"
FACE_TOL_DEG = 6.0           # _pivot_to_face: squared-up tolerance (tighter for delivery)
SETTLE_S = 0.5               # pause after each align step so caged-ball momentum dies
                             # before we open (releasing mid-pivot rolls the ball off the arc).
GAP_SPEED = 12               # slow STRAIGHT run-in to the gap, ball caged (held, no roll)
GAP_MAX_S = 4.0              # time cap on the run-in
RUNIN_STOP_PX = 90           # stop the run-in this far (~15cm) from the wall, leaving room
                             # to RE-SQUARE before the shot
KICK_SCOOP_SPEED = 100       # snap the hatch open FAST
# SHOOT finish: accelerate straight at the gap and OPEN the cage WHILE STILL MOVING
# (so the ball keeps the robot's forward velocity), then keep driving briefly so the
# open scoop pushes the freed ball the rest of the way through. Momentum + a
# follow-through push are needed to cross a gap the wider body can't enter. Relies
# on scoop_to being non-blocking.
SHOOT_SPEED = 30             # straight run-in speed for the shot (momentum)
SHOOT_RELEASE_PX = 50        # open the cage when the scoop front is this far (~7.5cm) from the
                             # gap. Fired early because vision-loop lag delays the actual release,
                             # and releasing too close to the wall pins the ball before it rolls out.
SHOOT_FOLLOW_S = 0.6         # keep driving this long after the release so the open scoop drives
                             # the ball THROUGH the gap, not just to it.
SHOOT_MAX_S = 3.0            # time cap on the shot
DROP_BACK_SPEED = 22         # speed to back off the wall when done
CLEAR_BACK_S = 0.9           # back off the wall when done


def _face_err(pose, face_uv):
    """Heading error (deg) from scoop-forward to the direction of face_uv."""
    bu, bv, th = pose
    return _norm(np.degrees(np.arctan2(face_uv[1] - bv, face_uv[0] - bu))
                 - forward_heading(th))


def _fresh_pose(bot, cam, pe):
    """Pose from a FRESH frame while stationary: discard one buffered frame first
    so the ~0.2s camera+inference latency is flushed out of the measurement."""
    cam.read()                                   # burn the stale frame
    frame, _ = cam.read()
    return bot_pose(frame, pe)


def _pivot_to_face(bot, cam, pe, face_uv, tol=FACE_TOL_DEG, timeout=4.0):
    """Pivot in place until forward_heading points at face_uv (px). Returns ok.

    Two phases. Far (>PIVOT_NEAR_DEG): continuous proportional pivot. Near: short
    PULSES with a stop + fresh-frame re-measure between them, so camera latency
    never feeds back into the command and the pivot can't oscillate. The pulse
    shrinks when the error crosses zero, so it homes in instead of bouncing."""
    start = time.time()
    pulse = PIVOT_PULSE_S
    prev_sign = 0
    while time.time() - start < timeout:
        pose = _fresh_pose(bot, cam, pe)
        if pose is None:
            bot.stop(); time.sleep(0.05); continue
        herr = _face_err(pose, face_uv)
        if abs(herr) < tol:
            bot.stop(); return True
        sign = 1 if herr > 0 else -1
        if prev_sign and sign != prev_sign:
            pulse = max(pulse * 0.5, 0.04)       # crossed zero -> finer pulses
        prev_sign = sign
        if abs(herr) > PIVOT_NEAR_DEG:
            steer = int(_clamp(PIVOT_KP * herr, -BASE_SPEED, BASE_SPEED))
            if 0 < abs(steer) < PIVOT_FLOOR:
                steer = int(sign * PIVOT_FLOOR)
            bot.drive(steer, -steer)             # left>right increases heading
            time.sleep(1.0 / LOOP_HZ)
        else:
            # pulse-and-settle: a short open-loop pivot, then STOP and re-measure
            # on a fresh frame (loop top). Pulse length scales with the error.
            t = _clamp(pulse * abs(herr) / PIVOT_NEAR_DEG, 0.035, pulse)
            bot.drive(sign * PIVOT_FLOOR, -sign * PIVOT_FLOOR)
            time.sleep(t)
            bot.stop()
            time.sleep(0.06)                     # let the body settle before reading
    bot.stop(); return False


def servo_to_point(bot, cam, pe, target_uv, stop_px=POINT_TOL_PX, face_uv=None,
                   timeout=20.0):
    """Drive (image space) to a FIXED pixel point, then optionally pivot to face
    face_uv. Unlike servo_to_ball the target does not move (it's a goal standoff).
    Keep-out aware (stops if the leading edge would enter a wall/cross). Returns
    (reached, pose) with pose the last (u,v,theta) or None.
    """
    start = time.time()
    dt = 1.0 / LOOP_HZ
    last_seen = time.time()
    tu, tv = target_uv
    prev_herr = None
    while time.time() - start < timeout:
        loop_t = time.time()
        frame, _ = cam.read()
        if frame is None:
            continue
        pose = bot_pose(frame, pe)
        if pose is None:
            bot.stop()
            if time.time() - last_seen > LOST_GRACE:
                bot.drive(-16, -16); time.sleep(0.25); bot.stop(); last_seen = time.time()
            time.sleep(0.05); continue
        last_seen = time.time()
        bu, bv, th = pose
        fh = forward_heading(th)
        dist = np.hypot(tu - bu, tv - bv)
        if dist < stop_px:
            bot.stop()
            if face_uv is not None:
                _pivot_to_face(bot, cam, pe, face_uv)
            return True, pose
        desired = np.degrees(np.arctan2(tv - bv, tu - bu))
        herr = _norm(desired - fh)
        if abs(herr) < HEADING_CUTOFF and _ahead_blocked(frame, bu, bv, fh):
            bot.stop()
            print("  servo_to_point: blocked ahead (obstacle/boundary)")
            return False, pose
        # P + D with distance-tapered cap (see servo_to_ball): no spinning at
        # the standoff -- _pivot_to_face does the precise pointing afterwards.
        dherr = 0.0 if prev_herr is None else _clamp((herr - prev_herr) / dt, -90, 90)
        prev_herr = herr
        scap = _clamp(STEER_DIST_CAP * dist, 6.0, BASE_SPEED)
        steer = _clamp(KP_STEER * herr + KD_STEER * dherr, -scap, scap)
        if abs(herr) > HEADING_CUTOFF:
            left, right = steer, -steer
        else:
            fwd = _fwd_speed(dist)
            left, right = fwd + steer, fwd - steer
        left = int(_clamp(left, -CRUISE_SPEED, CRUISE_SPEED))
        right = int(_clamp(right, -CRUISE_SPEED, CRUISE_SPEED))
        bot.drive(left, right)
        spent = time.time() - loop_t
        if spent < dt:
            time.sleep(dt - spent)
    bot.stop()
    return False, None


def _toward_field_center(uv, frac=0.45):
    """A waypoint pulled `frac` of the way from uv into open space, used to
    retreat when a direct leg is keep-out-blocked. Anchors are the four
    QUADRANT centres, not the field centre -- the field centre is where the
    CROSS lives, so pulling toward it parks the waypoint inside the halo."""
    quad = boundary.get_state()[0] if boundary.ready() else None
    if quad is not None:
        cx, cy = float(np.mean(quad[:, 0])), float(np.mean(quad[:, 1]))
        corners = quad.astype(float)
    else:
        cx, cy = 960.0, 540.0
        corners = np.array([[200, 100], [1720, 100], [1720, 980], [200, 980]], float)
    anchors = [((c[0] + cx) / 2.0, (c[1] + cy) / 2.0) for c in corners]
    good = [a for a in anchors
            if not boundary.on_cross(a[0], a[1], margin=CROSS_CLEAR_PX)]
    ax, ay = min(good or anchors,
                 key=lambda a: np.hypot(a[0] - uv[0], a[1] - uv[1]))
    return (uv[0] + (ax - uv[0]) * frac, uv[1] + (ay - uv[1]) * frac)


def _box_front_center(bu, bv, fh):
    """The robot's forward-most point along its heading (front-centre of the
    detection box). Using the BOX, not the scoop keypoint: the keypoint sits
    ~60px behind the real scoop tip, so keypoint-flush overshoots the wall."""
    a = np.radians(fh)
    hx, hy = np.cos(a), np.sin(a)
    if _last_box is None:
        return bu + FRONT_REACH_PX * hx, bv + FRONT_REACH_PX * hy
    x1, y1, x2, y2 = _last_box
    fwd = max((cx - bu) * hx + (cy - bv) * hy for cx, cy in
              ((x1, y1), (x2, y1), (x2, y2), (x1, y2)))
    return bu + fwd * hx, bv + fwd * hy


def _drive_to_gap(bot, cam, pe, aim, timeout=GAP_MAX_S):
    """Run toward the gap (heading-corrected) with the ball CAGED, and STOP
    ~RUNIN_STOP_PX short of the wall -- leaving room to re-square before the final
    straight push. Also stops early if a forward body corner already reached a
    wall (skewed-arrival safety). Ball stays caged. Returns the last pose."""
    start = time.time()
    pose = None
    while time.time() - start < timeout:
        frame, _ = cam.read()
        pose = bot_pose(frame, pe)
        if pose is None:
            bot.stop(); time.sleep(0.05); continue
        bu, bv, th = pose
        fh = forward_heading(th)
        a = np.radians(fh)
        fx, fy = _box_front_center(bu, bv, fh)
        fwd_gap = (aim[0] - fx) * np.cos(a) + (aim[1] - fy) * np.sin(a)
        if fwd_gap < RUNIN_STOP_PX:
            print("  deliver: run-in stop, ~%.0fpx short of the gap" % fwd_gap); break
        if _ahead_blocked(frame, bu, bv, fh):
            print("  deliver: run-in stop, body edge at a wall (skewed)"); break
        herr = _norm(np.degrees(np.arctan2(aim[1] - bv, aim[0] - bu)) - fh)
        steer = _clamp(KP_STEER * herr, -10, 10)
        bot.drive(int(GAP_SPEED + steer), int(GAP_SPEED - steer))
        time.sleep(0.05)
    bot.stop()
    return pose


def _shoot(bot, cam, pe, aim, timeout=SHOOT_MAX_S):
    """Momentum finish. Drive STRAIGHT at the gap at speed, OPEN the cage just
    before the scoop reaches it (while still MOVING, so the ball keeps its forward
    velocity), then keep driving SHOOT_FOLLOW_S so the open scoop pushes the freed
    ball the rest of the way through as the body stops at the wall.

    Pure straight (no steering): called right after a precise re-square, so the
    contact stays symmetric and the bot does not twist. Returns True if it
    released. NOTE: assumes scoop_to is non-blocking so the cage opens while the
    wheels keep turning (collect_all's scoop_to-then-sleep pattern confirms it)."""
    start = time.time()
    released = False
    rt = None
    while time.time() - start < timeout:
        frame, _ = cam.read()
        pose = bot_pose(frame, pe)
        if pose is None:
            bot.drive(SHOOT_SPEED, SHOOT_SPEED); time.sleep(0.04); continue
        bu, bv, th = pose
        fh = forward_heading(th)
        a = np.radians(fh)
        fx, fy = _box_front_center(bu, bv, fh)
        fwd_gap = (aim[0] - fx) * np.cos(a) + (aim[1] - fy) * np.sin(a)
        if not released and fwd_gap < SHOOT_RELEASE_PX:
            bot.scoop_to(180, speed=KICK_SCOOP_SPEED)   # OPEN while moving -> ball keeps velocity
            released = True
            rt = time.time()
            print("  shoot: released at ~%.0fpx from the gap (moving)" % fwd_gap)
        if released and time.time() - rt > SHOOT_FOLLOW_S:
            break                                       # done pushing it through
        bot.drive(SHOOT_SPEED, SHOOT_SPEED)             # pure straight -> symmetric, no twist
        time.sleep(0.04)
    bot.stop()
    return released


def deliver_to_goal(bot, cam, pe, name='B', color=None):
    """Deliver one caged ball to goal `name`, kept CAGED until the gap so the turn's
    momentum can't roll it off the approach arc. Sequence, ball CAGED (arm at 0) the
    whole time:
      standoff facing the gap -> SETTLE (momentum dies, cage still holds it) ->
      re-square -> SETTLE -> straight run-in to flush at the gap -> SETTLE ->
      KICK (snap the hatch open + tiny nudge) so it leaves the scoop right at the
      opening. Ends arm-down, backed off, ready for the next ball.

    Returns True if the maneuver completed. NOT a confirmed score (no goal
    sensor); the log reports whether a ball is still at the mouth afterwards.
    """
    global DELIVER_PHASE
    appr = boundary.goal_approach(name, DELIVER_STANDOFF_CM)
    if appr is None:
        print("  deliver: goal '%s' or field not calibrated -- skipping" % name)
        return False
    standoff, aim, heading = appr
    print("  deliver -> goal %s: standoff (%.0f,%.0f) aim (%.0f,%.0f) heading %.0f"
          % (name, standoff[0], standoff[1], aim[0], aim[1], heading))
    DELIVER_PHASE = 'approach->standoff'
    route_around_cross(bot, cam, pe, standoff)        # detour past the cross to the standoff
    reached, _ = servo_to_point(bot, cam, pe, standoff, POINT_TOL_PX, face_uv=aim, timeout=25.0)
    if not reached:
        # Blocked en route -- typically the bot just caught a ball AT a wall so its
        # front sits in the keep-out, or a direct leg brushes a wall band. Retreat
        # toward a mid-field quadrant anchor (NOT the field centre = the cross), then
        # re-detour and retry the standoff once before giving up.
        mid = _toward_field_center(standoff, frac=0.45)
        print("  deliver: standoff blocked -- retreating via midfield (%.0f,%.0f)" % mid)
        DELIVER_PHASE = 'retreat->standoff'
        servo_to_point(bot, cam, pe, mid, stop_px=POINT_TOL_PX + 40, timeout=15.0)
        route_around_cross(bot, cam, pe, standoff)
        reached, _ = servo_to_point(bot, cam, pe, standoff, POINT_TOL_PX, face_uv=aim, timeout=25.0)
    if not reached:
        print("  deliver: could not reach/face the goal standoff")
        DELIVER_PHASE = 'FAILED: no standoff'
        return False
    DELIVER_PHASE = 'settle'
    bot.stop(); time.sleep(SETTLE_S)                  # let pivot momentum die (ball still caged)
    DELIVER_PHASE = 'square-up'
    _pivot_to_face(bot, cam, pe, aim)                 # re-square on the gap after settling
    DELIVER_PHASE = 'settle'
    bot.stop(); time.sleep(SETTLE_S)
    DELIVER_PHASE = 'run-in'
    _drive_to_gap(bot, cam, pe, aim)                  # caged run-in, stops ~15cm short
    DELIVER_PHASE = 'aim'
    bot.stop(); time.sleep(SETTLE_S)
    _pivot_to_face(bot, cam, pe, aim)                 # precise re-square before the shot
    bot.stop(); time.sleep(SETTLE_S)
    DELIVER_PHASE = 'SHOOT'
    _shoot(bot, cam, pe, aim)                         # accelerate + release-while-moving + push
    # soft confirm (NO sensor -> not a guaranteed score): ball still at the mouth?
    frame, _ = cam.read()
    still = [b for b in find_balls_px(frame, conf=CAPTURE_CONF)
             if (color is None or b['color'] == color)
             and np.hypot(b['u'] - aim[0], b['v'] - aim[1]) < 60]
    print("  deliver: after kick -> %s at goal mouth (%d ball(s) within 60px of the gap)"
          % ("BALL STILL" if still else "no ball", len(still)))
    # back AWAY first with the arm STILL OPEN, so we never close the cage back
    # onto a ball the kick left short, THEN lower the arm for the next ball.
    DELIVER_PHASE = 'back-off'
    bot.drive(-DROP_BACK_SPEED, -DROP_BACK_SPEED); time.sleep(CLEAR_BACK_S); bot.stop()
    bot.scoop_to(0, speed=60); time.sleep(0.3)
    DELIVER_PHASE = 'done'
    return True
