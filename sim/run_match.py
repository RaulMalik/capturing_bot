"""Run a full simulated GolfBot match through the REAL control code.

    python3 -m sim.run_match --servo new --seed 3
    python3 -m sim.run_match --servo old --seed 3 --json /tmp/old3.json

--servo old loads the older control code (sim/servo_old.py + the collect_all
backup) so old/new is a true A/B; everything else (world, noise, seeds) is
identical.
"""
import argparse
import importlib.util
import json
import sys
import os
import io
import contextlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MATCH_S = 480.0          # 8 minutes


def _load_as(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def run(seed, which, verbose=False, render_to=None):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if which == 'old':
        servo = _load_as('servo', os.path.join(root, 'sim', 'servo_old.py'))
        collect = _load_as('collect_all',
                           os.path.join(root, 'collect_all_pre_matchday.bak.py'))
    else:
        import servo
        import collect_all as collect

    from sim import simworld
    world = simworld.World(seed=seed)
    world.place_balls()
    boundary = simworld.calibrate_boundary(world)
    world.phase_fn = lambda: getattr(servo, 'DELIVER_PHASE', '')
    if render_to:
        world.record = True

    find_balls_px, SimRobotDetect, SimCage = simworld.make_perception(world)
    bot = simworld.SimBot(world, time_limit=MATCH_S)
    cam = simworld.SimCamera(world)

    class TimeShim:
        time = staticmethod(world.clock.time)
        sleep = staticmethod(world.clock.sleep)

    class FakeRecorder:
        def __init__(self, *a, **k): pass
        def start(self): return self
        def stop(self): return 'sim'

    # patch the control modules onto the sim world
    servo.time = TimeShim
    servo.find_balls_px = find_balls_px
    servo.robot_detect = SimRobotDetect
    servo.cage_detect = SimCage
    servo.CAPTURE_DBG_DIR = None
    collect.time = TimeShim
    collect.Bot = lambda: bot
    collect.Camera = lambda: cam
    collect.PoseEstimator = lambda: None
    collect.Recorder = FakeRecorder
    collect.find_balls_px = find_balls_px
    collect.warmup = lambda: None
    collect.cage_detect = SimCage
    collect.robot_detect = SimRobotDetect

    buf = io.StringIO()
    status = 'finished'
    try:
        if verbose:
            collect.main()
        else:
            with contextlib.redirect_stdout(buf):
                collect.main()
    except TimeoutError:
        status = 'clock'
    except Exception as e:                       # control bug = report, not crash
        status = 'error: %r' % (e,)

    # ---- metrics ------------------------------------------------------------
    ev = world.events
    n = lambda kind: sum(1 for e in ev if e[1] == kind)
    scored = [e for e in ev if e[1] in ('scored_A', 'scored_B')]
    caged = n('caged')
    knocks = n('knock_away')
    funnels = n('funnel') + n('funnel_marginal')
    walls = n('wall_touch')
    goalc = n('goal_contact')
    cross = n('cross_touch')
    t_end = scored[-1][0] if scored else world.clock.t
    orange_first = bool(scored) and scored[0][2] == 'orange'
    all11 = len(scored) >= len(world.balls)
    score = (100 * n('scored_B') + 150 * n('scored_A')
             + (200 if orange_first else 0)
             + (int(3 * max(0.0, MATCH_S - t_end)) if all11 else 0)
             - 50 * (walls + cross))
    # steering oscillation: sign flips of the commanded turn while driving
    flips = 0
    prev = 0
    drive_t = 0.0
    last_t = None
    for t, l, r in world.cmd_log:
        turn = l - r
        # only count turns big enough to physically move the wheels (stiction)
        s = 1 if turn > 8 else (-1 if turn < -8 else 0)
        if s and prev and s != prev:
            flips += 1
        if s:
            prev = s
        if last_t is not None:
            drive_t += min(0.2, t - last_t)
        last_t = t
    if render_to:
        from sim import render as renderer
        renderer.render(world, render_to,
                        sheet=render_to.replace('.mp4', '_sheet.jpg'))
    global last_world
    last_world = world
    res = dict(seed=seed, servo=which, status=status,
               balls_total=len(world.balls),
               scored=len(scored), scored_B=n('scored_B'), scored_A=n('scored_A'),
               caged=caged, funnels=funnels, knock_aways=knocks,
               wall_touches=walls, goal_contacts=goalc, cross_touches=cross,
               orange_first=orange_first,
               t_last_score=round(t_end, 1), t_total=round(world.clock.t, 1),
               match_score=score,
               turn_flips_per_min=round(60 * flips / max(world.clock.t, 1), 1))
    return res, buf.getvalue()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--servo', choices=('old', 'new'), default='new')
    ap.add_argument('--json', default=None)
    ap.add_argument('--render', default=None, help='write an mp4 of the run')
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()
    res, log = run(args.seed, args.servo, args.verbose, render_to=args.render)
    print(json.dumps(res, indent=2))
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(res, f)
