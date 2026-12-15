# GolfBot

An autonomous LEGO EV3 robot that collects table-tennis balls and delivers them through two goals, steered by one
overhead webcam and three YOLO11 models I trained on my own data. There are no markers on the robot and no world
coordinates at run time: the whole control loop works in image pixels. Built for the DTU 62410 CDIO competition,
spring 2026.

<p align="center"><img src="docs/run.gif" width="640" alt="Overhead view of GolfBot catching table-tennis balls and delivering them to a goal, with the controller's overlays"></p>

<p align="center"><a href="https://raulmalik.com/golfbot"><b>Full write-up on raulmalik.com</b></a></p>

| | |
|---|---|
| **3** | YOLO11 models trained from scratch: ball detector, markerless pose, cage classifier |
| **0.985** | ball detector mAP50 on held-out frames, white and orange |
| **99.4%** | cage classifier accuracy on 155 independent crops, with no false catches |
| **8** | balls caught in the full lab run on 22 June: field cleared, both goals scored |

## The task

The course is about 180 × 120 cm, with ten white balls, one orange VIP ball, a red cross that can sit anywhere near
the centre, and two goals of different widths. Eight minutes on the clock. Touching a wall or the cross costs 50
points, so position accuracy near obstacles and an honest answer to "is the ball actually in the cage" matter more
than speed.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/fig02-system-architecture-dark.webp">
  <img src="docs/fig02-system-architecture-light.webp" alt="System overview: an overhead webcam feeds three YOLO11 models and a calibrated keep-out map; the strategy and image-space controller send motor commands to the EV3 as JSON over TCP">
</picture>

- **One camera, no markers.** The robot's position and heading, the balls, the keep-out zones and every steering
  error live in the camera's 1920 × 1080 frame. The only setup per venue is dragging four corners onto the
  wall-to-floor seam and placing the two goals, which takes under a minute.
- **Three models**, each a YOLO11 nano variant:

  | Model | What it does | Result |
  |---|---|---|
  | Ball detector | white and orange balls at 1280 px input, since a ball is only ~30 px across | mAP50 0.985, ~20 ms a frame |
  | Markerless pose | two keypoints, scoop front and chassis back; heading is the line between them | mAP50-95 ~0.99 |
  | Cage classifier | a 128 px crop around the scoop: empty, white or orange | 99.4% on 155 crops, no false catches |

- **My own data pipeline.** A teleoperation script records frames while I drive, an auto-labelling pass proposes
  boxes and keypoints, and I correct them before training. A new floor to retrained models takes about an hour.
- **Control at 12 Hz in pixel space.** Steering on the angle to the ball, not the raw pixel offset, with a PD term
  to damp camera and inference lag. Seven-frame scans keep a ball that flickers out and drop one-frame glare.
- **Catch, confirm, deliver.** The robot creeps over the ball, closes the hatch, backs up and asks the cage
  classifier five times whether the ball is inside. Then it routes around the cross and releases the ball in front
  of the nearest goal while still moving.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/fig03-camera-view-dark.webp">
  <img src="docs/fig03-camera-view-light.webp" alt="What the controller sees: ball detections, the robot's pose from two keypoints, keep-out zones and a planned detour around the cross">
</picture>

## Competition day

On 22 June the robot cleared the field in our lab and scored in both goals. Three days later, on the competition
course, it caught nothing: a much darker floor, a different camera in a different place, and spectators around the
walls. The root cause was one design choice. All perception rests on one camera with a fixed exposure, feeding
three models trained in one room, so on a dark floor all three lost contrast at once. What I would do differently,
in order of leverage: train across floors and lighting, keep one camera-independent sense such as odometry, test the
scariest assumption first, and buy mechanical margin with a wider cage mouth. The
[write-up](https://raulmalik.com/golfbot) has the full post-mortem.

## Repository

- `collect_all.py`: the main routine. Catch every ball, deliver each to the nearest goal
- `servo.py`: visual servoing, ball capture and goal delivery
- `robot_detect.py`: markerless robot pose (YOLO11n-pose), `ml/robot.pt`
- `detect_balls.py`, `ml/detect_ml.py`: ball detection (YOLO11n), `ml/golfbot.pt`
- `ml/cage_detect.py`: cage-state classifier, `ml/cage.pt`
- `boundary.py`: keep-out for walls, cross and goals, goal geometry, routing around the cross
- `calibrate_boundary.py`: per-venue keep-out and goal calibration
- `camera.py`: threaded frame capture, so the loop always reads the newest frame
- `ml/`: training and auto-labelling pipeline, and the model weights
- `sim/`: offline simulator that drives the real control code
- `bot.py`: EV3 client (the EV3 runs a small server, not in this repo)

## Run

```sh
python3 -m venv env && source env/bin/activate
pip install opencv-python numpy torch ultralytics

# start the server on the EV3, then on the PC:
python3 calibrate_boundary.py   # drag the corners onto the wall/floor seam, place the goals
python3 collect_all.py          # run the match
```

Calibration files such as `boundary.npz` depend on where the camera sits, so calibrate again whenever the camera
or the field moves.

## Team

A group of three in DTU 62410 CDIO, spring 2026. I was project lead and built the robot, the perception stack, the
controller, capture and delivery, and the integration into one autonomous run. My teammates owned the routing
around the cross, risk management and the PC to EV3 link.
