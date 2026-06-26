"""Shared configuration for GolfBot.

Single source of truth for camera setup, field geometry, and marker
dictionaries. Every other module imports from here to avoid duplicating
the magic numbers.
"""
import cv2
import cv2.aruco as aruco

# --- Camera ---------------------------------------------------------------
CAM_INDEX = 0
FRAME_W = 1920
FRAME_H = 1080
# Locked exposure/focus keep ArUco stable during bot rotation. Do not enable
# auto-exposure: it causes motion blur that destroys detection.
EXPOSURE = -6
AUTO_EXPOSURE = 0.25  # 0.25 == "manual" on the macOS AVFoundation backend


def open_camera(index=CAM_INDEX):
    """Open the webcam with our locked settings applied."""
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, AUTO_EXPOSURE)
    cap.set(cv2.CAP_PROP_EXPOSURE, EXPOSURE)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    # Smallest buffer the backend allows, so cap.read() returns a fresh frame.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


# --- Field geometry (cm, origin top-left, x right, y down) ----------------
FIELD_W = 180
FIELD_H = 120
WALL_INSET = 8           # ignore this border band when masking the field
BOT_MASK_RADIUS_CM = 18  # blank a circle this big around the bot in ball search

GOAL_B = (0, 60)         # left wall, 200mm opening (easy)
GOAL_A = (180, 60)       # right wall, 80mm opening (hard)

HOMOGRAPHY_PATH = 'homography.npy'

# --- ArUco ----------------------------------------------------------------
BOT_MARKER_ID = 4
CORNER_IDS = (0, 1, 2, 3)


def make_bot_detector():
    """Detector for the bot's 5x5 marker (ID 4)."""
    params = aruco.DetectorParameters()
    d = aruco.getPredefinedDictionary(aruco.DICT_5X5_100)
    return aruco.ArucoDetector(d, params)


def make_corner_detector():
    """Detector for the 4x4 corner markers (IDs 0-3)."""
    params = aruco.DetectorParameters()
    d = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    return aruco.ArucoDetector(d, params)
