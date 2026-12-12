"""Helper functions used by the preprocessing scripts."""
import cv2
import numpy as np

DARK_THRESH = 10


def detect_content_bbox(bgr, dark_thresh=DARK_THRESH):
    """Returns the bbox (x, y, w, h) of the non black area. Used only for the unlabeled images."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = (gray > dark_thresh).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0, 0, bgr.shape[1], bgr.shape[0]
    biggest = max(contours, key=cv2.contourArea)
    return cv2.boundingRect(biggest)  # x, y, w, h


# Some images have an overlay: a teal box at the bottom left and sometimes
# a text panel (patient info, time) at the top left.
# We only search in the corner because when I searched the whole image it also
# found green mucosa / bile (it gave ~43% hits on the labeled images, which is wrong).
TEAL_LOWER = (75, 100, 60)
TEAL_UPPER = (100, 255, 255)
CORNER_FRAC = 0.35
MIN_ICON_FILL = 0.10  # blob must cover at least 10% of the corner window

# The text panel has no clear color so we cant detect it by color.
# If we find the teal box we assume the text panel is also there and we exclude
# a fixed area at the top left. The size is approximate (from the examples I looked at).
# TODO: maybe detect it properly
TEXT_PANEL_REL_SIZE = (0.32, 0.34)  # (w, h) as fraction of the image size


def detect_panel_boxes(bgr):
    """Returns a list of boxes (x, y, w, h) to exclude, in pixels of this image."""
    h_img, w_img = bgr.shape[:2]
    cw, ch = int(w_img * CORNER_FRAC), int(h_img * CORNER_FRAC)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    bl_region = hsv[h_img - ch : h_img, 0:cw]
    mask = cv2.inRange(bl_region, TEAL_LOWER, TEAL_UPPER)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    biggest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(biggest) / (cw * ch) < MIN_ICON_FILL:
        return []

    x, y, w, h = cv2.boundingRect(biggest)
    boxes = [(x, h_img - ch + y, w, h)]  # convert to full image coords

    # text panel at the top left (fixed size)
    tw, th = int(w_img * TEXT_PANEL_REL_SIZE[0]), int(h_img * TEXT_PANEL_REL_SIZE[1])
    boxes.append((0, 0, tw, th))

    return boxes


def mean_luminance(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())
