import sys
import os
import csv
import cv2
import numpy as np

HUD_H, HUD_W = 130, 290
MIN_AREA = 40
MAX_SIDE = 150
COUNTER_Y0, COUNTER_Y1, COUNTER_X0, COUNTER_X1 = 200, 280, 50, 200

MIN_SAT = 215
MAX_ROUGH = 3.0
MAX_ROUGH_BUNCH = 3.6
MAX_GREEN = 0.25
GREEN_MARGIN = 8
SMALL_MAX_AREA = 120
SMALL_MIN_THICK = 3.0
SMALL_MAX_FILL = 0.9


def load_images(folder):
    images = {}
    img_dir = os.path.join(folder, "images")
    for name in sorted(os.listdir(img_dir)):
        img = cv2.imread(os.path.join(img_dir, name))
        if img is not None:
            images[name] = img
    return images


def yellow_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (20, 180, 180), (35, 255, 255))


def get_candidates(img):
    mask = yellow_mask(img)
    mask[:HUD_H, :HUD_W] = 0
    mask[COUNTER_Y0:COUNTER_Y1, COUNTER_X0:COUNTER_X1] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

    cands = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < MIN_AREA:
            continue
        if max(w, h) > MAX_SIDE:
            continue
        cands.append((i, x, y, w, h, area))

    return closed, labels, cands


def green_ring(hsv, labels, cand):
    i, x, y, w, h, area = cand
    H, W = labels.shape

    x0, y0 = max(x - GREEN_MARGIN, 0), max(y - GREEN_MARGIN, 0)
    x1, y1 = min(x + w + GREEN_MARGIN, W), min(y + h + GREEN_MARGIN, H)
    comp = (labels[y0:y1, x0:x1] == i).astype(np.uint8)

    size = 2 * GREEN_MARGIN + 1
    dilated = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    ring = (dilated > 0) & (comp == 0)
    if ring.sum() == 0:
        return 0.0

    sub = hsv[y0:y1, x0:x1]
    is_green = (sub[..., 0] >= 35) & (sub[..., 0] <= 90) & (sub[..., 1] >= 60) & (sub[..., 2] >= 40)
    return float(is_green[ring].mean())


def candidate_features(hsv, labels, cand):
    i, x, y, w, h, area = cand

    comp = (labels[y:y + h, x:x + w] == i).astype(np.uint8)

    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(contours, key=cv2.contourArea)
    hull_area = cv2.contourArea(cv2.convexHull(cnt))

    solidity = min(area / hull_area, 1.0) if hull_area > 0 else 0
    fill = area / (w * h)
    aspect = w / h
    thickness = cv2.distanceTransform(comp, cv2.DIST_L2, 5).max()

    perimeter = cv2.arcLength(cnt, True)
    rough = perimeter * perimeter / (4 * np.pi * area)

    sat = hsv[y:y + h, x:x + w, 1][comp > 0].mean()
    green = green_ring(hsv, labels, cand)

    return dict(area=int(area), w=int(w), h=int(h), aspect=round(float(aspect), 2),
                fill=round(float(fill), 2), solidity=round(float(solidity), 2),
                thickness=round(float(thickness), 1), rough=round(float(rough), 2),
                sat=round(float(sat), 1), green=round(float(green), 2))


def classify_candidate(f):
    if f["area"] < 40:
        return 0

    if (0.8 <= f["aspect"] <= 1.25 and f["fill"] >= 0.65
            and f["solidity"] >= 0.9 and f["thickness"] >= 11):
        return 10

    if f["sat"] < MIN_SAT or f["green"] > MAX_GREEN:
        return 0

    if (f["area"] >= 180 and f["fill"] >= 0.40 and f["thickness"] >= 5
            and f["rough"] <= MAX_ROUGH_BUNCH):
        return 5

    if f["rough"] > MAX_ROUGH:
        return 0

    if f["solidity"] < 0.9 and f["fill"] < 0.45 and f["thickness"] >= 2.5:
        return 1

    if (f["area"] <= SMALL_MAX_AREA and f["thickness"] >= SMALL_MIN_THICK
            and f["fill"] <= SMALL_MAX_FILL):
        return 1

    return 0


def predict_image(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    _, labels, cands = get_candidates(img)
    total = 0
    for cand in cands:
        features = candidate_features(hsv, labels, cand)
        total += classify_candidate(features)
    return total


def load_truth(folder):
    truth = {}
    with open(os.path.join(folder, "count.csv")) as f:
        for row in csv.DictReader(f):
            truth[row["image_name"]] = int(row["bananas_value"])
    return truth


def compute_mae(folder):
    gt = load_truth(folder)
    errors = []
    for name, img in load_images(folder).items():
        pred = predict_image(img)
        errors.append(abs(pred - gt[name]))
    return float(np.mean(errors))


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    print(compute_mae(folder))