# GolfBot

Autonomous LEGO EV3 robot that collects table-tennis balls on a ~180x120 cm
course and delivers them into goals, built for the DTU 62410 CDIO competition.

Perception and control are fully camera-based. A single overhead webcam feeds
three trained models (ball detection, markerless robot pose, and a cage-state
classifier) plus a calibrated keep-out map of the walls, the central cross and
the goals. A closed-loop controller drives the robot in image (pixel) space:
there are no markers on the robot and no world-coordinate calibration at run
time, which keeps setup fast when the field or camera is moved.

## Layout

- `config.py` - camera and field constants
- `camera.py` - threaded frame capture
- `robot_detect.py` - markerless robot pose (YOLO11n-pose), `ml/robot.pt`
- `detect_balls.py`, `ml/detect_ml.py` - ball detection (YOLO11n), `ml/golfbot.pt`
- `boundary.py` - field/cross/goal keep-out, goal geometry, routing around the cross
- `ml/cage_detect.py` - cage-state classifier (caught/empty), `ml/cage.pt`
- `servo.py` - visual servoing, ball capture and goal delivery
- `collect_all.py` - main routine: catch every ball, deliver to the nearest goal
- `calibrate_boundary.py` - per-venue keep-out and goal calibration tool
- `ml/` - training and auto-labelling pipeline plus the model weights
- `sim/` - offline simulator that drives the real control code
- `bot.py` - EV3 client (the EV3 runs a small server, not in this repo)

## Run

    python3 -m venv env && source env/bin/activate
    pip install opencv-python numpy torch ultralytics

    # Start the server on the EV3, then on the PC:
    python3 calibrate_boundary.py   # drag the corners onto the wall/floor seam, place the goals
    python3 collect_all.py          # run the match

Per-venue calibration files (e.g. `boundary.npz`) are produced by the calibrate
scripts and depend on the camera position, so re-run calibration whenever the
camera or field moves.

## Authors

Gruppe 13, DTU 62410 CDIO (Foraar 2026): Raul Malik, Alexander Kraigberg Bjerre, Hamail Azam.
