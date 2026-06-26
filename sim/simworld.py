"""Offline GolfBot simulator: drives the REAL servo.py / collect_all.py control
code with a physics-ish world instead of the robot + camera.

What is real here: every line of servo.py and collect_all.py, and all of
boundary.py (fed a synthetic calibration via set_calibration). What is simulated:
the EV3 (diff-drive kinematics + motor lag + stiction), the camera (latency,
12Hz-ish), perception (pose/ball detections with MEASURED-level noise: close-range
centroid wander, occlusion dropouts, heading jitter) and ball contact physics
(funnel-under-the-arm vs knock-away, tied to contact alignment -- the mechanical
~50% scoop reality).

Units: world is in field cm (x 0..167 long wall, y 0..121.5 short wall, +y down
to match image coords); the camera maps cm -> px through a slightly oblique quad
so boundary's homography path is exercised. Headings in deg, image convention.
"""
import numpy as np
import cv2

# --- field / rig geometry --------------------------------------------------
FIELD_W = 167.0          # cm, long walls
FIELD_H = 121.5          # cm, short walls (hold the goals)
FRAME_W, FRAME_H = 1920, 1080
# slightly oblique field quad in px (TL, TR, BR, BL) -- like the real C920 view
QUAD_PX = np.float32([[280, 90], [1640, 75], [1690, 1000], [230, 1015]])
_CM_RECT = np.float32([[0, 0], [FIELD_W, 0], [FIELD_W, FIELD_H], [0, FIELD_H]])
H_CM2PX = cv2.getPerspectiveTransform(_CM_RECT, QUAD_PX)
H_PX2CM = np.linalg.inv(H_CM2PX)

GOAL_B = {'wall': 'left', 'cy': FIELD_H / 2, 'half': 8.0}    # 16cm easy goal
GOAL_A = {'wall': 'right', 'cy': FIELD_H / 2, 'half': 4.0}   # 8cm hard goal

# --- robot geometry (cm; px figures from the real rig / 8.4 px-per-cm) -------
BODY_LEN = 30.0          # detection box length (254px)
BODY_W = 20.0            # detection box width
POCKET_FWD = 15.5        # cage pocket centre ahead of pose centre (SCOOP_FWD_PX 130)
FRONT_KP_FWD = 8.0       # ML front keypoint sits ~68px ahead of centre
BACK_KP_FWD = -7.7
MOUTH_HALF = 7.0         # scoop mouth half-width
FUNNEL_LAT = 3.5         # |lat| under this at contact -> ball goes under the arm
MARGINAL_LAT = 5.5       # 3.5..this -> 50/50 (the mechanical scoop-lip coin flip)
TURN_KNOCK = 25.0        # deg/s: turning faster than this at contact knocks the ball
BALL_R = 2.0

# --- actuation model ---------------------------------------------------------
K_CMD = 0.5              # drive cmd unit -> cm/s wheel speed
WHEELBASE = 13.0         # cm
MOTOR_TAU = 0.12         # s, first-order lag to commanded speed
STICTION_CMD = 6         # |cmd| below this does not move the wheel
CAM_LATENCY = 0.18       # s, frame age when read
PHYS_DT = 0.005          # s, physics step

ARM_RATE = 260.0         # scoop deg/s at speed 60 (scaled by speed/60)


class Clock:
    """Virtual time. sleep() advances the physics."""
    def __init__(self, world):
        self.t = 0.0
        self.world = world

    def time(self):
        return self.t

    def sleep(self, dt):
        steps = max(1, int(round(dt / PHYS_DT)))
        for _ in range(steps):
            self.t += PHYS_DT
            self.world.step(PHYS_DT)


def cm2px(x, y):
    p = cv2.perspectiveTransform(np.float32([[[x, y]]]), H_CM2PX)[0, 0]
    return float(p[0]), float(p[1])


def px2cm(u, v):
    p = cv2.perspectiveTransform(np.float32([[[u, v]]]), H_PX2CM)[0, 0]
    return float(p[0]), float(p[1])


def heading_cm2px(x, y, hdg_deg):
    """Map a heading at (x,y) through the cm->px warp (small-step finite diff)."""
    a = np.radians(hdg_deg)
    u0, v0 = cm2px(x, y)
    u1, v1 = cm2px(x + 5 * np.cos(a), y + 5 * np.sin(a))
    return float(np.degrees(np.arctan2(v1 - v0, u1 - u0)))


BALL_DECEL = 8.0         # cm/s^2 -- a ping-pong ball rolls far on the grey floor


class Ball:
    __slots__ = ('x', 'y', 'vx', 'vy', 'color', 'state', 'last_knock')
    # state: 'free' | 'under' (in the open scoop) | 'caged' | 'scored' | 'out'

    def __init__(self, x, y, color):
        self.x, self.y, self.vx, self.vy = x, y, 0.0, 0.0
        self.color = color
        self.state = 'free'
        self.last_knock = -10.0


class World:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.clock = Clock(self)
        self.balls = []
        self.events = []            # (t, kind, detail)
        # robot state
        self.x, self.y, self.hdg = 40.0, 90.0, 0.0
        self.vl = self.vr = 0.0     # actual wheel speeds (cm/s)
        self.cl = self.cr = 0.0     # commanded
        self.arm = 0.0              # 0 = down/closed, 180 = up/open
        self.arm_target = 0.0
        self.arm_speed = 60.0
        self.turn_rate = 0.0        # deg/s, latest
        self._wall_in = True        # for touch-event edges
        self._last_wall_t = -10.0
        self._cross_in = False
        self.pose_bias = float(self.rng.uniform(-3, 3))   # per-run heading bias
        self.history = []           # (t, snapshot) for camera latency
        self.cmd_log = []           # (t, l, r) every drive() for oscillation metric
        self.record = False         # set True to keep a decimated render log
        self.render_log = []
        self._last_rec = -1.0
        self.phase_fn = lambda: ''  # run_match wires this to servo.DELIVER_PHASE
        # cross: + shape near centre, offset up to 10cm, random rotation
        cx = FIELD_W / 2 + self.rng.uniform(-10, 10)
        cy = FIELD_H / 2 + self.rng.uniform(-10, 10)
        ang = self.rng.uniform(0, 90)
        self.cross_c = (cx, cy)
        self.cross_poly_cm = self._cross_poly(cx, cy, ang)
        self._snapshot()

    # ---- setup -------------------------------------------------------------
    def _cross_poly(self, cx, cy, ang_deg):
        """12-corner + footprint: ~20cm total span, 4cm-wide arms (the real cross)."""
        a, w = 10.0, 2.0
        pts = [(+w, +w), (+a, +w), (+a, -w), (+w, -w), (+w, -a), (-w, -a),
               (-w, -w), (-a, -w), (-a, +w), (-w, +w), (-w, +a), (+w, +a)]
        r = np.radians(ang_deg)
        c, s = np.cos(r), np.sin(r)
        return [(cx + px * c - py * s, cy + px * s + py * c) for px, py in pts]

    def place_balls(self, n_white=10, wall_hug=2, near_band=1):
        """10 white + 1 orange: some pressed at walls, one in the awkward
        13-28cm near-wall band, the rest scattered clear of the cross."""
        def free_spot(min_wall, max_wall=None):
            for _ in range(400):
                x = self.rng.uniform(8, FIELD_W - 8)
                y = self.rng.uniform(8, FIELD_H - 8)
                d = min(x, FIELD_W - x, y, FIELD_H - y)
                if d < min_wall or (max_wall and d > max_wall):
                    continue
                if self._on_cross(x, y, margin=8):
                    continue
                if any(np.hypot(b.x - x, b.y - y) < 15 for b in self.balls):
                    continue
                if np.hypot(self.x - x, self.y - y) < 35:
                    continue
                return x, y
            return None
        placed = 0
        for i in range(wall_hug):                      # pressed to a wall (~2.5cm)
            sp = free_spot(0, 0)                       # min_wall 0 trick below
            # force onto a wall: pick a wall and slide to 2.5cm off it
            x = self.rng.uniform(15, FIELD_W - 15)
            y = self.rng.uniform(15, FIELD_H - 15)
            w = self.rng.integers(0, 4)
            if w == 0: x = 2.5
            elif w == 1: x = FIELD_W - 2.5
            elif w == 2: y = 2.5
            else: y = FIELD_H - 2.5
            self.balls.append(Ball(x, y, 'white')); placed += 1
        for i in range(near_band):                     # the 13-28cm awkward band
            sp = free_spot(15, 24)
            if sp:
                self.balls.append(Ball(sp[0], sp[1], 'white')); placed += 1
        while placed < n_white:
            sp = free_spot(10)
            if sp:
                self.balls.append(Ball(sp[0], sp[1], 'white')); placed += 1
        sp = free_spot(12)
        self.balls.append(Ball(sp[0], sp[1], 'orange'))

    # ---- geometry helpers ----------------------------------------------------
    def _on_cross(self, x, y, margin=0.0):
        poly = np.array(self.cross_poly_cm, np.float32).reshape(-1, 1, 2)
        return cv2.pointPolygonTest(poly, (float(x), float(y)), True) >= -margin

    def _body_corners(self, x=None, y=None, hdg=None):
        x = self.x if x is None else x
        y = self.y if y is None else y
        hdg = self.hdg if hdg is None else hdg
        a = np.radians(hdg)
        c, s = np.cos(a), np.sin(a)
        # body extends from -BODY_LEN/2-2 (back) to +BODY_LEN/2+2... centre it:
        out = []
        for df, dl in ((BODY_LEN / 2, BODY_W / 2), (BODY_LEN / 2, -BODY_W / 2),
                       (-BODY_LEN / 2, -BODY_W / 2), (-BODY_LEN / 2, BODY_W / 2)):
            out.append((x + df * c - dl * s, y + df * s + dl * c))
        return out

    def _pocket(self):
        a = np.radians(self.hdg)
        return (self.x + POCKET_FWD * np.cos(a), self.y + POCKET_FWD * np.sin(a))

    def ball_robot_frame(self, b):
        """Ball position in the robot frame: (fwd, lat) cm."""
        a = np.radians(self.hdg)
        du, dv = b.x - self.x, b.y - self.y
        fwd = du * np.cos(a) + dv * np.sin(a)
        lat = -du * np.sin(a) + dv * np.cos(a)
        return fwd, lat

    # ---- physics -------------------------------------------------------------
    def step(self, dt):
        # motors: first-order lag + stiction
        tl = 0.0 if abs(self.cl) < STICTION_CMD else self.cl * K_CMD
        tr = 0.0 if abs(self.cr) < STICTION_CMD else self.cr * K_CMD
        self.vl += (tl - self.vl) * min(1.0, dt / MOTOR_TAU)
        self.vr += (tr - self.vr) * min(1.0, dt / MOTOR_TAU)
        v = (self.vl + self.vr) / 2.0
        w = np.degrees((self.vl - self.vr) / WHEELBASE)   # left>right -> +heading
        self.turn_rate = w
        a = np.radians(self.hdg)
        nx = self.x + v * np.cos(a) * dt
        ny = self.y + v * np.sin(a) * dt
        nh = self.hdg + w * dt
        # wall containment: body must stay in the field (walls are solid wood)
        corners = self._body_corners(nx, ny, nh)
        out = max(max(0 - cx, cx - FIELD_W, 0 - cy, cy - FIELD_H)
                  for cx, cy in corners)
        if out > 0:
            if self._wall_in:
                # one touch EPISODE per contact; contacts during the SHOOT /
                # back-off at the goal are expected delivery behaviour (body stops
                # at the wall) -- tagged separately from avoidable hits
                phase = str(self.phase_fn())
                kind = 'goal_contact' if ('SHOOT' in phase or 'back-off' in phase) \
                    else 'wall_touch'
                if self.clock.t - self._last_wall_t > 1.0:
                    self.events.append((self.clock.t, kind, round(out, 1)))
                self._last_wall_t = self.clock.t
                self._wall_in = False
            # slide: cancel the outward motion component, keep rotation
            self.hdg = nh
        else:
            self._wall_in = True
            self.x, self.y, self.hdg = nx, ny, nh
        # cross touch
        on = any(self._on_cross(cx, cy) for cx, cy in self._body_corners())
        if on and not self._cross_in:
            self.events.append((self.clock.t, 'cross_touch', 0))
        self._cross_in = on
        # arm
        if self.arm != self.arm_target:
            step = ARM_RATE * (self.arm_speed / 60.0) * dt
            d = self.arm_target - self.arm
            self.arm += np.sign(d) * min(abs(d), step)
        # balls
        self._ball_physics(dt, v)
        self._snapshot()
        if self.record and self.clock.t - self._last_rec > 0.066:
            self._last_rec = self.clock.t
            self.render_log.append(
                (self.clock.t, self.x, self.y, self.hdg, self.arm,
                 [(b.x, b.y, b.color, b.state) for b in self.balls],
                 str(self.phase_fn())))

    def _ball_physics(self, dt, v):
        px, py = self._pocket()
        for b in self.balls:
            if b.state == 'caged':
                if self.arm > 90:                      # hatch opened -> release
                    b.state = 'free'
                    a = np.radians(self.hdg)
                    sp = max(v, 0.0)
                    b.vx, b.vy = (sp * 1.15) * np.cos(a), (sp * 1.15) * np.sin(a)
                    self.events.append((self.clock.t, 'release', b.color))
                else:
                    b.x, b.y = px, py
            elif b.state == 'under':
                if self.arm > 150 and v < -0.5:
                    # an OPEN mouth cannot pull a ball backwards -- reversing
                    # leaves it where it lies (only a closed cage drags it)
                    b.state = 'free'; b.vx = b.vy = 0.0
                    continue
                b.x, b.y = px, py
                if self.arm < 25:                      # hatch closed on it -> caged
                    b.state = 'caged'
                    self.events.append((self.clock.t, 'caged', b.color))
                elif abs(self.turn_rate) > 70:         # violent spin shakes it out
                    b.state = 'free'
                    self.events.append((self.clock.t, 'shaken_out', b.color))
            elif b.state == 'free':
                self._contact(b, v)
                # roll + decel
                sp = np.hypot(b.vx, b.vy)
                if sp > 0:
                    dec = min(sp, BALL_DECEL * dt)
                    b.vx -= dec * b.vx / sp
                    b.vy -= dec * b.vy / sp
                    b.x += b.vx * dt
                    b.y += b.vy * dt
                self._ball_walls(b)

    def _contact(self, b, v):
        fwd, lat = self.ball_robot_frame(b)
        moving_fwd = v > 0.5
        ball_sp = np.hypot(b.vx, b.vy)
        if self.arm > 150:                              # scoop OPEN
            if POCKET_FWD - 3.5 < fwd < POCKET_FWD + 2.5 and abs(lat) < MOUTH_HALF and moving_fwd:
                if ball_sp > 5.0:
                    # a ball already rolling away (the shoot) is PUSHED by the open
                    # scoop, never re-funnelled -- match the real follow-through
                    a = np.radians(self.hdg)
                    sp = max(ball_sp, v * 1.05)
                    b.vx, b.vy = sp * np.cos(a), sp * np.sin(a)
                    return
                straight = abs(self.turn_rate) < TURN_KNOCK
                if abs(lat) < FUNNEL_LAT and straight:
                    b.state = 'under'; b.vx = b.vy = 0.0
                    self.events.append((self.clock.t, 'funnel', b.color))
                elif abs(lat) < MARGINAL_LAT and straight and self.rng.random() < 0.5:
                    b.state = 'under'; b.vx = b.vy = 0.0
                    self.events.append((self.clock.t, 'funnel_marginal', b.color))
                else:
                    self._knock(b, lat, v)
                return
        # any other body overlap shoves the ball out (front push, side sweep
        # while turning, the scoop's side lips when open)
        if -BODY_LEN / 2 - BALL_R < fwd < BODY_LEN / 2 + BALL_R and \
                abs(lat) < BODY_W / 2 + BALL_R and \
                (moving_fwd or abs(self.turn_rate) > 12):
            if self.arm > 150 and fwd > BODY_LEN / 2 - 4 and abs(lat) < MOUTH_HALF:
                return                                   # that region IS the mouth
            self._knock(b, lat, max(v, 4.0))

    def _knock(self, b, lat, v):
        a = np.radians(self.hdg)
        side = np.sign(lat) if lat != 0 else self.rng.choice([-1.0, 1.0])
        push = max(8.0, 1.6 * v + 0.18 * abs(self.turn_rate))
        dir_a = a + side * np.radians(35 + self.rng.uniform(0, 25))
        b.vx, b.vy = push * np.cos(dir_a), push * np.sin(dir_a)
        if self.clock.t - b.last_knock > 0.8:           # one EVENT per contact
            self.events.append((self.clock.t, 'knock_away', b.color))
        b.last_knock = self.clock.t

    def _ball_walls(self, b):
        # goal openings are HOLES in the wall: a ball reaching the wall line
        # inside the gap band rolls through (nothing there to stop it)
        if b.x < BALL_R and abs(b.y - GOAL_B['cy']) < GOAL_B['half'] - 1.0 and b.vx < 0:
            b.state = 'scored'; b.vx = b.vy = 0.0
            self.events.append((self.clock.t, 'scored_B', b.color)); return
        if b.x > FIELD_W - BALL_R and abs(b.y - GOAL_A['cy']) < GOAL_A['half'] - 1.0 and b.vx > 0:
            b.state = 'scored'; b.vx = b.vy = 0.0
            self.events.append((self.clock.t, 'scored_A', b.color)); return
        # otherwise walls stop it
        b.x = min(max(b.x, BALL_R), FIELD_W - BALL_R)
        b.y = min(max(b.y, BALL_R), FIELD_H - BALL_R)

    # ---- camera-latency snapshots ---------------------------------------------
    def _snapshot(self):
        snap = (self.clock.t, self.x, self.y, self.hdg, self.arm,
                [(b.x, b.y, b.color, b.state) for b in self.balls])
        self.history.append(snap)
        if len(self.history) > 400:
            del self.history[:200]

    def delayed(self):
        """World state as the camera sees it now (CAM_LATENCY old)."""
        tcut = self.clock.t - CAM_LATENCY
        for s in reversed(self.history):
            if s[0] <= tcut:
                return s
        return self.history[0]


# === the Bot / Camera / perception adapters ==================================

_FRAME = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)   # shape-only dummy frame


class SimBot:
    """bot.Bot drop-in driving the world."""
    def __init__(self, world, time_limit=None):
        self.w = world
        self.time_limit = time_limit

    def _check_clock(self):
        if self.time_limit and self.w.clock.t > self.time_limit:
            raise TimeoutError('match clock expired')

    def drive(self, l, r):
        self._check_clock()
        self.w.cl, self.w.cr = float(l), float(r)
        self.w.cmd_log.append((self.w.clock.t, float(l), float(r)))

    def stop(self):
        self.w.cl = self.w.cr = 0.0

    def sonar(self):
        # nearest ball ahead of the scoop, else a wandering open-field baseline
        best = None
        for b in self.w.balls:
            if b.state in ('free', 'under'):
                fwd, lat = self.w.ball_robot_frame(b)
                if fwd > 0 and abs(lat) < 8:
                    d = max(2.0, fwd - POCKET_FWD + 10)
                    best = d if best is None else min(best, d)
        if best is None:
            return float(35 + self.w.rng.normal(0, 12))
        return float(best + self.w.rng.normal(0, 1.0))

    def scoop_to(self, target, speed=40):
        self.w.arm_target = float(target)
        self.w.arm_speed = float(speed)

    def scoop_reset(self):
        return None

    def gyro(self):
        return float(self.w.hdg)

    def gyro_reset(self):
        return None

    def ping(self):
        return {'ok': True}

    def close(self):
        return None


class SimCamera:
    """camera.Camera drop-in: returns the dummy frame + virtual timestamp."""
    def __init__(self, world):
        self.w = world

    def start(self):
        return self

    def read(self):
        # give the world a nudge so spin-waits that read frames make progress
        self.w.clock.sleep(0.012)
        return _FRAME, self.w.clock.t

    def stop(self):
        return None


def make_perception(world):
    """find_balls_px / robot_pose_ml_full / cage_state with measured-level noise."""
    rng = world.rng

    def find_balls_px(frame, conf=0.35):
        t, rx, ry, rh, arm, balls = world.delayed()
        a = np.radians(rh)
        out = []
        for (bx, by, color, state) in balls:
            if state in ('scored', 'out'):
                continue
            du, dv = bx - rx, by - ry
            fwd = du * np.cos(a) + dv * np.sin(a)
            near = 0 < fwd < 25 and abs(-du * np.sin(a) + dv * np.cos(a)) < 15
            if state in ('under', 'caged'):
                if rng.random() < 0.75:          # mostly occluded under the arm
                    continue
                sig, shift = 5.0, 6.0            # and what shows is shifted
            elif near:
                if rng.random() < 0.15:          # close-range dropout
                    continue
                sig = 5.0
                shift = 0.0
                if rng.random() < 0.08:          # the measured 30-50px outlier
                    shift = rng.uniform(4, 7)
            else:
                if rng.random() < 0.02:
                    continue
                sig, shift = 0.6, 0.0
            ang = rng.uniform(0, 2 * np.pi)
            u, v = cm2px(bx + shift * np.cos(ang), by + shift * np.sin(ang))
            u += rng.normal(0, sig)
            v += rng.normal(0, sig)
            out.append({'color': color, 'u': float(u), 'v': float(v),
                        'r': 17.0, 'conf': float(rng.uniform(0.55, 0.93))})
        return out

    def robot_pose_ml_full(frame, conf=0.40):
        if rng.random() < 0.02:
            return None
        t, rx, ry, rh, arm, balls = world.delayed()
        hdg = rh + world.pose_bias + rng.normal(0, 2.5)
        u, v = cm2px(rx, ry)
        u += rng.normal(0, 2.5); v += rng.normal(0, 2.5)
        hpx = heading_cm2px(rx, ry, hdg)            # scoop-forward heading, px frame
        ar = np.radians(rh)
        fx, fy = cm2px(rx + FRONT_KP_FWD * np.cos(ar), ry + FRONT_KP_FWD * np.sin(ar))
        bx, by = cm2px(rx + BACK_KP_FWD * np.cos(ar), ry + BACK_KP_FWD * np.sin(ar))
        cs = [cm2px(*c) for c in world._body_corners(rx, ry, rh)]
        xs = [c[0] for c in cs]; ys = [c[1] for c in cs]
        box = (min(xs), min(ys), max(xs), max(ys))
        return (float(u), float(v), float(hpx), 0.9,
                (float(fx), float(fy)), (float(bx), float(by)),
                tuple(float(z) for z in box))

    class SimCage:
        @staticmethod
        def ready():
            return True

        @staticmethod
        def warmup():
            return None

        @staticmethod
        def cage_state(frame, pose):
            # truth from the CURRENT world (the classifier sees the live cage)
            inball = None
            for b in world.balls:
                if b.state in ('under', 'caged'):
                    inball = b.color
                    break
            err = 0.05 if world.arm > 90 else 0.015   # arm-up reads are OOD
            if rng.random() < err:
                inball = None if inball else 'white'
            return (inball or 'empty'), 0.95

    class SimRobotDetect:
        pass

    SimRobotDetect.robot_pose_ml_full = staticmethod(robot_pose_ml_full)
    SimRobotDetect.robot_pose_ml = staticmethod(
        lambda frame, conf=0.40: (lambda p: None if p is None else p[:4])(
            robot_pose_ml_full(frame, conf)))
    SimRobotDetect.warmup = staticmethod(lambda: None)

    return find_balls_px, SimRobotDetect, SimCage


def calibrate_boundary(world):
    """Feed boundary.py the synthetic field (same code path as the live tool)."""
    import boundary
    quad = QUAD_PX.astype(np.int32)
    cross_px = np.array([cm2px(x, y) for x, y in world.cross_poly_cm], np.int32)

    def goal_pts(g):
        x = 0.0 if g['wall'] == 'left' else FIELD_W
        c = cm2px(x, g['cy'])
        e1 = cm2px(x, g['cy'] - g['half'])
        e2 = cm2px(x, g['cy'] + g['half'])
        return np.array([c, e1, e2], float)

    boundary.set_calibration(quad, cross_px, size=(FRAME_W, FRAME_H),
                             goals={'A': goal_pts(GOAL_A), 'B': goal_pts(GOAL_B)},
                             clear_cm=5.0)
    boundary.load = lambda path=None: True       # collect_all calls this
    return boundary
