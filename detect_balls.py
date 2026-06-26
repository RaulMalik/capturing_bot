import cv2
import cv2.aruco as aruco
import numpy as np

H = np.load('homography.npy')
H_inv = np.linalg.inv(H)

FIELD_W = 180
FIELD_H = 120
WALL_INSET = 8
BOT_MASK_RADIUS_CM = 18  # mask out a circle around the bot
CROSS_MIN_AREA = 3500    # px: a red blob bigger than a ball is the cross
CROSS_DILATE = 12        # px: pad the cross mask so its arm edges don't leak balls
BALL_R_MIN_PX = 14       # ping-pong ball radius range in the overhead frame
BALL_R_MAX_PX = 42       # above this it's cross residue, not a ball
ORANGE_FILL_MIN = 0.30   # matched orange area / enclosing-circle area; a specular
                         # crescent of a ball still fills >0.3, a wall sliver does not

# ArUco for bot location
params = aruco.DetectorParameters()
d_5x5 = aruco.getPredefinedDictionary(aruco.DICT_5X5_100)
det_5x5 = aruco.ArucoDetector(d_5x5, params)


def world_to_pixel(x, y):
    p = np.array([[[x, y]]], dtype=np.float32)
    return cv2.perspectiveTransform(p, H_inv)[0][0]


def pixel_to_world(u, v):
    p = np.array([[[u, v]]], dtype=np.float32)
    return cv2.perspectiveTransform(p, H)[0][0]


def find_bot_pixel(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = det_5x5.detectMarkers(gray)
    if ids is None: return None
    for i, id_arr in enumerate(ids):
        if int(id_arr[0]) == 4:
            return corners[i][0].mean(axis=0)
    return None


def build_field_mask(frame_shape, bot_pixel=None):
    mask = np.zeros(frame_shape[:2], dtype=np.uint8)
    corners_w = [
        (WALL_INSET,           WALL_INSET),
        (FIELD_W - WALL_INSET, WALL_INSET),
        (FIELD_W - WALL_INSET, FIELD_H - WALL_INSET),
        (WALL_INSET,           FIELD_H - WALL_INSET),
    ]
    pts = np.array([world_to_pixel(x, y) for x, y in corners_w], dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)

    # cut out a circle around the bot
    if bot_pixel is not None:
        # estimate radius in pixels — convert cm to px via known field
        p1 = world_to_pixel(0, 0)
        p2 = world_to_pixel(BOT_MASK_RADIUS_CM, 0)
        radius_px = int(np.linalg.norm(p2 - p1))
        cv2.circle(mask, tuple(bot_pixel.astype(int)), radius_px, 0, -1)

    return mask


def red_mask(frame):
    """Mask of all red structures (walls + cross) in image space.

    Used by the calibration-free controller to see boundaries and the cross
    without a homography. Morphologically cleaned so thin noise drops out.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 80, 60), (8, 255, 255)),
        cv2.inRange(hsv, (165, 80, 60), (180, 255, 255)))
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return red


def walls_mask(frame):
    """Large red STRUCTURES only (walls + cross) for obstacle avoidance.

    red_mask() also catches the robot's own small red scoop parts, which sit
    right where a forward look-ahead lands and cause false 'wall ahead' stops.
    Keeping only large connected components excludes those while retaining the
    boundary walls and the cross.
    """
    red = red_mask(frame)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(red, 8)
    out = np.zeros_like(red)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > 1500:
            out[lbl == i] = 255
    return out


def find_cross_mask(hsv, field_mask):
    """Locate the red cross and return a mask of it (dilated) to exclude.

    The cross reads as roughly the same hue as the orange ball under our white
    balance, so colour alone cannot separate them. What separates them is size:
    the cross is one large connected red structure, the ball a small isolated
    circle. We take red blobs above CROSS_MIN_AREA as the cross. Walls get the
    same treatment if any of their red leaks inside the field inset.
    """
    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 70, 60), (26, 255, 255)),
        cv2.inRange(hsv, (160, 70, 60), (180, 255, 255)))
    red = cv2.bitwise_and(red, field_mask)
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = np.zeros_like(red)
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        if cv2.contourArea(c) >= CROSS_MIN_AREA:
            cv2.drawContours(mask, [c], -1, 255, -1)
    if CROSS_DILATE > 0 and mask.any():
        mask = cv2.dilate(mask, np.ones((CROSS_DILATE, CROSS_DILATE), np.uint8))
    return mask


def find_balls(frame, field_mask):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Remove the red cross from the searchable field so it cannot register as
    # an orange ball (it reads as the same hue under our white balance).
    field_mask = cv2.bitwise_and(field_mask, cv2.bitwise_not(find_cross_mask(hsv, field_mask)))

    # ORANGE — HSV. Thresholds measured from real frames under locked -6
    # exposure: the ball sits at hue ~12-16, S ~67-123, V ~95-167, area
    # ~1300-2400px. The red cross is masked out above; remaining red walls are
    # excluded by the hue floor of 9.
    orange_mask = cv2.inRange(hsv, (9, 55, 75), (26, 255, 255))
    orange_mask = cv2.bitwise_and(orange_mask, field_mask)
    kernel = np.ones((5, 5), np.uint8)
    # CLOSE first to fill the glossy specular highlight hole, then OPEN for noise.
    orange_mask = cv2.morphologyEx(orange_mask, cv2.MORPH_CLOSE, kernel)
    orange_mask = cv2.morphologyEx(orange_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    balls = []
    contours, _ = cv2.findContours(orange_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        (x, y), r = cv2.minEnclosingCircle(cnt)
        # Judge by ball radius + how much of the circle is filled, not contour
        # circularity: a glossy ball's specular highlight falls out of hue range
        # and leaves a crescent (circ ~0.5) that a strict circularity test drops.
        if r < BALL_R_MIN_PX or r > BALL_R_MAX_PX: continue
        fill = cv2.contourArea(cnt) / (np.pi * r * r)
        if fill < ORANGE_FILL_MIN: continue
        wx, wy = pixel_to_world(x, y)
        balls.append({'color': 'orange', 'x': float(wx), 'y': float(wy),
                      'px': (int(x), int(y)), 'r': int(r), 'fill': float(fill)})

    # WHITE — simple blob detector on gray, restricted to field
    bp = cv2.SimpleBlobDetector_Params()
    bp.filterByColor = True
    bp.blobColor = 255
    bp.filterByArea = True
    bp.minArea = 80
    bp.maxArea = 1500
    bp.filterByCircularity = True
    bp.minCircularity = 0.65
    bp.filterByConvexity = True
    bp.minConvexity = 0.85
    bp.filterByInertia = True
    bp.minInertiaRatio = 0.5
    bp.minThreshold = 100
    bp.maxThreshold = 240
    bp.thresholdStep = 10
    detector = cv2.SimpleBlobDetector_create(bp)

    gray_masked = cv2.bitwise_and(gray, gray, mask=field_mask)
    # exclude orange pixels so the orange ball doesn't also register as white
    sat = hsv[:, :, 1]
    not_orange = cv2.bitwise_not(cv2.inRange(sat, 60, 255))
    gray_masked = cv2.bitwise_and(gray_masked, gray_masked, mask=not_orange)

    keypoints = detector.detect(gray_masked)
    white_mask = np.zeros_like(gray)
    for kp in keypoints:
        x, y = kp.pt
        r = kp.size / 2
        cv2.circle(white_mask, (int(x), int(y)), int(r), 255, -1)
        wx, wy = pixel_to_world(x, y)
        balls.append({'color': 'white', 'x': float(wx), 'y': float(wy),
                      'px': (int(x), int(y)), 'r': int(r), 'circ': 1.0})

    return balls, orange_mask, white_mask


if __name__ == '__main__':
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    cap.set(cv2.CAP_PROP_EXPOSURE, -4)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)

    print("Press 'q' to quit, 'm' to toggle mask preview.")
    show_mask = False

    while True:
        ret, frame = cap.read()
        if not ret: continue

        bot_px = find_bot_pixel(frame)
        field_mask = build_field_mask(frame.shape, bot_px)
        balls, om, wm = find_balls(frame, field_mask)

        contours, _ = cv2.findContours(field_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(frame, contours, -1, (0, 255, 0), 1)

        for b in balls:
            col = (0, 165, 255) if b['color'] == 'orange' else (255, 255, 255)
            cv2.circle(frame, b['px'], max(b['r'], 12), col, 2)
            cv2.circle(frame, b['px'], 3, col, -1)
            cv2.putText(frame, "{} ({:.0f},{:.0f})".format(b['color'], b['x'], b['y']),
                        (b['px'][0]+10, b['px'][1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)

        cv2.putText(frame, "balls: {}".format(len(balls)),
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        if show_mask:
            combo = cv2.cvtColor(cv2.bitwise_or(om, wm), cv2.COLOR_GRAY2BGR)
            small = cv2.resize(combo, (480, 270))
            frame[10:280, frame.shape[1]-490:frame.shape[1]-10] = small

        cv2.imshow('balls', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        if key == ord('m'): show_mask = not show_mask

    cap.release()
    cv2.destroyAllWindows()