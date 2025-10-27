import cv2

ROTATION = {
    "Mozilla": None,
    "PCKM80": cv2.ROTATE_180,
    "M2103K19C": cv2.ROTATE_180,
    "iPhone14,5": None
}

COMPRESSION = {
    "Mozilla": None,
    "PCKM80": (720, 1280),
    "M2103K19C": (720, 1280),
    "iPhone14,5": (1280, 720)
}