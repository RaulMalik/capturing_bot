"""Catch every ball, releasing each in place before moving to the next.

Per ball: pick target (orange first, else nearest) -> servo approach (arm down)
-> raise arm at ~25cm (no kick) -> capture (drive under + occlusion/sonar close)
-> release (arm up, back away, ball left behind) -> remember the spot so we
don't re-grab it -> next.

    python3 collect_all.py
"""
import socket
socket.setdefaulttimeout(15)
import time
import numpy as np
from bot import Bot
from camera import Camera
from perception import PoseEstimator
from ml.detect_ml import find_balls_px, warmup
from ml import cage_detect
from detect_balls import walls_mask
import boundary
import robot_detect
import servo
from record import Recorder

DONE_GATE = 110   # px: ignore balls this close to a spot we RELEASED at (release-in-place
                  # re-grab guard; the drop-spot estimate carries the scoop offset so it's
                  # coarse -- keep it wide). NOT used to blacklist missed balls (see below).
ABANDON_GATE = 60 # px (~15cm): a TIGHTER radius for spots we gave up on. Covers a single
                  # ball's detection jitter without swallowing a DISTINCT neighbour. Keep <
                  # the closest pair of balls you ever expect to collect.
MAX_BALLS = 24    # attempt cap. The real match constraint is the 8-minute clock,
                  # not the attempt count.
DELIVER_GOAL = 'nearest'  # 'nearest' -> per ball, deliver to whichever calibrated goal
                          # is closest to where the ball was caught (fewest cross-
                          # traversals). 'A'/'B' force one goal; None = release in place.
SCAN_FRAMES = 7     # cluster ball detections over this many frames per scan
SCAN_CONF = 0.20    # detection conf for the scan (lower -> catches dimmer whites)
SCAN_MIN_HITS = 2   # a cluster must be seen in >= this many frames to count (rejects
                    # single-frame false positives / glare that inflated the count)
CLEAR_SCANS = 2     # consecutive empty scans before we believe the field is clear
WALL_PRIORITY_CM = 20  # a ball within this of a wall is "hard" (perpendicular flush, mechanically
                       # ~capped without the funnel). Catch ALL balls FARTHER than this first --
                       # bank the reliable open-field points, attempt near-wall balls only after.


def scan_balls(cam):
    """Cluster ball detections across SCAN_FRAMES and keep only those seen in at
    least SCAN_MIN_HITS frames. Beats the flaky multi-white flicker and rejects
    transient false positives (glare)."""
    clusters = []   # {'u','v','r','color','conf','hits'}
    for _ in range(SCAN_FRAMES):
        frame, _ = cam.read()
        if frame is None:
            continue
        for b in find_balls_px(frame, conf=SCAN_CONF):
            m = next((c for c in clusters if c['color'] == b['color']
                      and np.hypot(c['u'] - b['u'], c['v'] - b['v']) <= 45), None)
            if m:
                m['hits'] += 1
                k = m['hits']
                m['u'] = (m['u'] * (k - 1) + b['u']) / k     # running-mean position
                m['v'] = (m['v'] * (k - 1) + b['v']) / k
                m['r'], m['conf'] = b['r'], max(m['conf'], b['conf'])
            else:
                clusters.append({'u': b['u'], 'v': b['v'], 'r': b['r'],
                                 'color': b['color'], 'conf': b['conf'], 'hits': 1})
        time.sleep(0.03)
    return [c for c in clusters if c['hits'] >= SCAN_MIN_HITS]


def choose_goal(cam, pe):
    """Resolve which goal to deliver the just-caught ball to. With DELIVER_GOAL set
    to 'nearest', pick the calibrated goal whose opening is closest to the bot's
    CURRENT position (= the catch spot) so we cross the cross/field as little as
    possible. 'A'/'B' force that goal; if only one goal is calibrated, use it."""
    have = [g for g in ('A', 'B')
            if boundary.goal_center(g) is not None and boundary.goal_approach(g) is not None]
    if not have:
        return None
    if DELIVER_GOAL in ('A', 'B'):
        return DELIVER_GOAL if DELIVER_GOAL in have else have[0]
    if len(have) == 1:
        return have[0]
    frame, _ = cam.read()
    pose = servo.bot_pose(frame, pe)
    if pose is None:
        return have[0]
    bu, bv, _ = pose

    def gdist(g):
        cx, cy = boundary.goal_center(g)
        return np.hypot(cx - bu, cy - bv)
    return min(have, key=gdist)


def main():
    # Boundary keep-out (walls + cross) is REQUIRED: calibrate once per venue so
    # the corners are eyeballed before we ever drive. Check before touching the
    # robot so a missing calibration aborts cheaply.
    if not boundary.load():
        print("\nNo boundary.npz found. Calibrate the field first:")
        print("    python3 calibrate_boundary.py")
        print("(auto-detects the walls + cross; drag corners to fix, press 's' to save)\n")
        return
    print("boundary: loaded boundary.npz")
    servo.apply_camera_scale()       # scale capture geometry + cage crop to THIS camera's px/cm

    rec = None
    bot = Bot(); cam = Camera().start(); pe = PoseEstimator()
    try:
        time.sleep(0.6); warmup()
        cage_detect.warmup()
        print("cage confirm: %s" % ("ml/cage.pt" if cage_detect.ready() else "none (sonar fallback)"))
        if servo.USE_MARKERLESS:
            robot_detect.warmup()
            print("pose: markerless (ml/robot.pt) -- no marker needed")
        # Approach with the arm DOWN: a raised arm occludes the marker at oblique
        # viewing angles (robot near edges) and we lose pose. Raise it only at the
        # ball, just before driving under.
        bot.scoop_reset(); bot.scoop_to(0, 40); time.sleep(0.5)
        rec = Recorder(cam, goal=(DELIVER_GOAL if DELIVER_GOAL in ('A', 'B') else 'B'),
                       tag='run', dt=0.15).start()
        print("recording the run -> run_sequence.jpg + run.mp4 (frames in run_frames/)")
        done = []          # spots we RELEASED at (release-in-place re-grab guard, wide gate)
        abandoned = []     # spots we gave up on after a retry (blacklist, tight gate)
        retried = []       # spots missed ONCE (left targetable for one more try)
        caught = 0
        empty = 0          # consecutive scans with no reachable ball
        passes = 0         # blacklist-clear sweeps used (see below)
        MAX_PASSES = 4     # keep sweeping while balls remain (MAX_BALLS still bounds)

        def note_miss(spot):
            # give a missed ball ONE retry before abandoning it, so a single fumble
            # doesn't strand a ball (but we still can't loop on it forever). The
            # tight ABANDON_GATE keeps this about THIS ball -- a distinct neighbour
            # stays targetable instead of being blacklisted by association.
            if any(np.hypot(spot[0] - r[0], spot[1] - r[1]) < ABANDON_GATE for r in retried):
                abandoned.append(spot)   # already retried -> give up on this ball
            else:
                retried.append(spot)     # first miss -> it can still be re-targeted
        for attempt in range(MAX_BALLS):
            servo.DELIVER_PHASE = 'scan'
            frame, _ = cam.read()
            pose = servo.bot_pose(frame, pe)
            if pose is None:
                time.sleep(0.3); continue
            bu, bv, _ = pose

            # Reject detections sitting on the cross/wall. With a calibration we
            # use the (raw, un-inflated) cross footprint so wall-hugging balls are
            # still chased; without one we fall back to the red walls_mask.
            walls = None if boundary.ready() else walls_mask(frame)

            def reachable(b):
                # Reject the cross, and balls OUTSIDE the field (e.g. balls scored
                # out the goal -- they re-detect on the floor past the wall but
                # can't be driven to).
                if boundary.ready():
                    return boundary.in_field(b['u'], b['v']) and not boundary.on_cross(b['u'], b['v'])
                u, v = int(b['u']), int(b['v'])
                return not (0 <= v < walls.shape[0] and 0 <= u < walls.shape[1]
                            and walls[v, u] > 0)

            balls = scan_balls(cam)                    # multi-frame union (beats flicker)
            servo._last_balls = balls
            cand = [b for b in balls
                    if reachable(b)                    # in-field, not on the cross
                    and all(np.hypot(b['u']-d[0], b['v']-d[1]) > DONE_GATE for d in done)
                    and all(np.hypot(b['u']-a[0], b['v']-a[1]) > ABANDON_GATE for a in abandoned)]
            if not cand:
                # Balls can still be VISIBLE but blacklisted (missed twice, then
                # knocked to a new spot). Never declare the field clear while
                # reachable balls remain -- clear the miss list and sweep again.
                visible = [b for b in balls if reachable(b)]
                if visible and passes < MAX_PASSES:
                    passes += 1
                    print("  scan: %d ball(s) visible but blacklisted -- retry sweep %d/%d"
                          % (len(visible), passes, MAX_PASSES))
                    done.clear(); abandoned.clear(); retried.clear(); empty = 0
                    continue
                empty += 1
                print("  scan: no reachable ball ({}/{} before stopping)".format(empty, CLEAR_SCANS))
                if empty >= CLEAR_SCANS:
                    print("\n=== field clear, caught {} ===".format(caught)); break
                time.sleep(0.4); continue
            empty = 0
            # PRIORITISE non-wall balls: catch every reachable open-field ball before ANY
            # wall-hugging one (wall balls are ~mechanically capped without the funnel). Only
            # when no open ball remains do we go after the wall balls.
            def near_wall(b):
                return boundary.ready() and boundary.wall_approach(
                    (b['u'], b['v']), near_cm=WALL_PRIORITY_CM) is not None
            open_balls = [b for b in cand if not near_wall(b)]
            group = open_balls if open_balls else cand   # all non-wall first, wall balls last
            oranges = [b for b in group if b['color'] == 'orange']
            pool = oranges if oranges else group         # VIP orange first WITHIN the group
            tgt = min(pool, key=lambda b: np.hypot(b['u']-bu, b['v']-bv))
            servo._last_target = (tgt['u'], tgt['v'], tgt['color'])
            servo.DELIVER_PHASE = "b%d approach %s" % (caught + 1, tgt['color'])
            print("\n=== target {} ({:.0f},{:.0f}) -- {} left ({} open, {} wall) ===".format(
                tgt['color'], tgt['u'], tgt['v'], len(cand),
                len(open_balls), len(cand) - len(open_balls)))

            # Wall-hugging ball -> perpendicular FLUSH approach (drive dead-straight at
            # the wall, never at an angle that clips a corner). Returns None if the ball
            # isn't near a wall, in which case use the normal approach + capture.
            servo.DELIVER_PHASE = "b%d wall-grab" % (caught + 1)
            captured = servo.capture_wall_ball(bot, cam, pe, tgt['color'], (tgt['u'], tgt['v']))
            if captured is None:
                servo.route_around_cross(bot, cam, pe, (tgt['u'], tgt['v']))   # detour past the cross
                ok, uv = servo.servo_to_ball(bot, cam, pe, tgt['color'], (tgt['u'], tgt['v']), timeout=25.0)
                if ok:
                    servo.DELIVER_PHASE = "b%d arm-up" % (caught + 1)
                    bot.scoop_to(180, speed=60); time.sleep(0.9)   # arm UP at the ball (~25cm)
                    servo.DELIVER_PHASE = "b%d capture" % (caught + 1)
                    captured = servo.capture(bot, cam, pe, tgt['color'], uv)
                else:
                    # The angled approach got keep-out-blocked. If the ball sits in
                    # the 13-28cm near-wall band (too far out for the strict wall-
                    # ball test, too close for an angled run-in), retry with the
                    # PERPENDICULAR flush approach before giving up on the spot.
                    servo.DELIVER_PHASE = "b%d wall-fallback" % (caught + 1)
                    bot.drive(-20, -20); time.sleep(0.5); bot.stop()
                    captured = servo.capture_wall_ball(bot, cam, pe, tgt['color'],
                                                       (tgt['u'], tgt['v']), near_cm=28)
                    if captured is None:
                        servo.DELIVER_PHASE = "b%d approach FAILED" % (caught + 1)
                        print("  approach failed, skipping this spot")
                        note_miss((tgt['u'], tgt['v'])); continue
            if captured:
                caught += 1
                print("  CAUGHT {} (total {})".format(tgt['color'], caught))
                # In release-in-place mode, remember the drop spot so we don't
                # re-grab it. When DELIVERING, the ball leaves the field through
                # the goal -- blacklisting the catch spot would only create dead
                # zones that swallow OTHER balls sitting or knocked there.
                if not DELIVER_GOAL:
                    fr, _ = cam.read(); p2 = servo.bot_pose(fr, pe)
                    if p2:
                        fh = np.radians(servo.forward_heading(p2[2]))
                        done.append((p2[0] + servo.SCOOP_FWD_PX*np.cos(fh),
                                     p2[1] + servo.SCOOP_FWD_PX*np.sin(fh)))
                # deliver the caught ball to the goal (arm stays closed while
                # carrying; deliver_to_goal drops + pushes it through, ends arm
                # down). DELIVER_GOAL=None falls back to releasing in place.
                goal = choose_goal(cam, pe) if DELIVER_GOAL else None
                if goal:
                    servo.DELIVER_PHASE = "b%d deliver %s" % (caught, goal)
                    print("  deliver -> goal %s (nearest to catch spot)" % goal)
                    servo.deliver_to_goal(bot, cam, pe, goal, tgt['color'])
                else:
                    bot.scoop_to(180, speed=70); time.sleep(0.5)
                    bot.drive(-24, -24); time.sleep(0.9); bot.stop()
                    bot.scoop_to(0, speed=50); time.sleep(0.4)
            else:
                servo.DELIVER_PHASE = "b%d capture FAILED" % (caught + 1)
                print("  capture failed, backing up")
                bot.drive(-20, -20); time.sleep(0.6); bot.stop()
                bot.scoop_to(0, speed=50); time.sleep(0.4)   # arm down for next approach
                note_miss((tgt['u'], tgt['v']))
        print("\n=== DONE, caught {} balls ===".format(caught))
    finally:
        servo.DELIVER_PHASE = 'done'
        bot.stop(); bot.scoop_to(0, 40)
        if rec is not None:
            try:
                print("run recording ->", rec.stop())
            except Exception as e:
                print("recorder stop failed:", e)
        bot.close(); cam.stop()
        print("=== stopped ===")


if __name__ == '__main__':
    main()
