import cv2
import numpy as np
import os
import glob
from collections import deque

INPUT_FOLDER   = "input_images"
OUTPUT_FOLDER  = "output_images"
CALIB_FILE     = "calib_data.npz"   # produced by calibrate.py
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def load_calibration():
    if not os.path.exists(CALIB_FILE):
        print(f"No {CALIB_FILE} found — skipping undistortion.")
        return None, None
    data = np.load(CALIB_FILE)
    mtx, dist = data["mtx"], data["dist"]
    if np.all(np.abs(dist) < 1e-4):
        print("Distortion near zero — undistortion skipped.")
        return None, None
    print(f"Loaded calibration  dist={dist.ravel().round(5)}")
    return mtx, dist

MTX, DIST = load_calibration()


# ─── Bilateral filter ────────────────────────────────────────────
BILATERAL_D     = 9
BILATERAL_SIGMA = 75

# ─── CLAHE ───────────────────────────────────────────────────────
CLAHE_CLIP      = 4.0        
CLAHE_TILE      = (8, 8)

# ─── HSV white range ─────────────────────────────────────────────
WHITE_S_MAX     = 70
WHITE_V_MIN     = 140

# ─── Canny ───────────────────────────────────────────────────────
CANNY_LOW       = 40
CANNY_HIGH      = 120

# ─── Hough ───────────────────────────────────────────────────────
H_THRESHOLD     = 10
H_MIN_LEN       = 15
H_MAX_GAP       = 150

# ─── Geometry ────────────────────────────────────────────────────
MIN_SLOPE       = 0.2
MAX_SLOPE       = 10.0

# ─── Spatial zones ───────────────────────────────────────────────
LEFT_ZONE_L     = 0.00
LEFT_ZONE_R     = 0.45
RIGHT_ZONE_L    = 0.68   
RIGHT_ZONE_R    = 1.00
ROI_TOP_Y       = 0.58   # vertical ROI top for the left side


ROI_TOP_Y_RIGHT       = 0.52
RIGHT_ZONE_L_TOP      = 0.65   # inner boundary at the top of the right ROI
H_MAX_GAP_RIGHT       = 200

# ─── Right line top-x clamp ──────────────────────────────────────

RIGHT_TOP_X_MIN       = 0.65   # top of right line never goes left of 65% width

# ─── Asymmetric weight thresholds — improvement 2 ────────────────
MIN_WEIGHT_LEFT  = 25   # left edge is usually clear and long
MIN_WEIGHT_RIGHT = 15   # right edge is often partially cropped

# ─── Temporal smoothing — improvement 3 ──────────────────────────
SMOOTH_N        = 5     # frames in sliding window 
_left_hist      = deque(maxlen=SMOOTH_N)
_right_hist     = deque(maxlen=SMOOTH_N)

# ─── Visual ──────────────────────────────────────────────────────
LANE_COLOR      = (0, 0, 255)
LANE_THICKNESS  = 6
CENTER_COLOR    = (0, 255, 255)
CENTER_RADIUS   = 14

SAVE_DEBUG      = False


# ════════════════════════════════════════════
#  ROI mask — separate per side (unchanged)
# ════════════════════════════════════════════
def make_side_roi(shape, zone_l, zone_r, roi_top=None, zone_l_top=None):
    h, w  = shape[:2]
    mask  = np.zeros((h, w), dtype=np.uint8)
    xl_b  = int(zone_l * w)
    xr_b  = int(zone_r * w)
    yt    = int((roi_top if roi_top is not None else ROI_TOP_Y) * h)
    # If zone_l_top is given, the inner edge tapers inward at the top
    # This prevents centre-dash leakage near the horizon
    xl_t  = int((zone_l_top if zone_l_top is not None else zone_l) * w)
    xr_t  = xr_b
    poly  = np.array([[
        (xl_b, h), (xl_t, yt), (xr_t, yt), (xr_b, h)
    ]], dtype=np.int32)
    cv2.fillPoly(mask, poly, 255)
    return mask


# ════════════════════════════════════════════
#  Preprocessing (unchanged except CLAHE clip)
# ════════════════════════════════════════════
def preprocess(image):
    bil   = cv2.bilateralFilter(image, BILATERAL_D,
                                BILATERAL_SIGMA, BILATERAL_SIGMA)

    gray  = cv2.cvtColor(bil, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    gray  = clahe.apply(gray)
    blurG = cv2.GaussianBlur(gray, (5, 5), 0)
    edgeG = cv2.Canny(blurG, CANNY_LOW, CANNY_HIGH)

    hsv   = cv2.cvtColor(bil, cv2.COLOR_BGR2HSV)
    wmask = cv2.inRange(hsv,
                        np.array([0,   0,         WHITE_V_MIN]),
                        np.array([180, WHITE_S_MAX, 255       ]))
    k3    = np.ones((3, 3), np.uint8)
    k5    = np.ones((5, 5), np.uint8)
    wmask = cv2.morphologyEx(wmask, cv2.MORPH_CLOSE,  k3, iterations=2)
    wmask = cv2.morphologyEx(wmask, cv2.MORPH_DILATE, k5, iterations=1)
    blurW = cv2.GaussianBlur(wmask, (5, 5), 0)
    edgeW = cv2.Canny(blurW, 30, 100)

    edges = cv2.bitwise_or(edgeG, edgeW)
    return edges, wmask, gray


# ════════════════════════════════════════════
#  Hough on a masked edge map (unchanged)
# ════════════════════════════════════════════
def hough(edges, roi, thr=None, mlen=None, mgap=None):
    masked = cv2.bitwise_and(edges, roi)
    return cv2.HoughLinesP(
        masked,
        rho=1, theta=np.pi / 180,
        threshold=thr  or H_THRESHOLD,
        minLineLength=mlen or H_MIN_LEN,
        maxLineGap=mgap    or H_MAX_GAP,
    )


# ════════════════════════════════════════════
#  Collect weighted points (unchanged)
# ════════════════════════════════════════════
def collect(lines, side, zone_l, zone_r, img_w):
    pts, wts = [], []
    if lines is None:
        return pts, wts
    for seg in lines:
        x1, y1, x2, y2 = seg.reshape(4)
        if x1 == x2:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < MIN_SLOPE or abs(slope) > MAX_SLOPE:
            continue
        norm = (x1 + x2) / 2.0 / img_w
        if not (zone_l <= norm <= zone_r):
            continue
        if side == 'left'  and slope > 0: continue
        if side == 'right' and slope < 0: continue
        length = np.hypot(x2 - x1, y2 - y1)
        pts.extend([(x1, y1), (x2, y2)])
        wts.extend([length, length])
    return pts, wts


# ════════════════════════════════════════════
#  Weighted polyfit (now takes min_weight arg)
# ════════════════════════════════════════════
def fit(pts, wts, y_top, y_bot, img_w, min_weight, x_top_min=None):
    if not pts or sum(wts) < min_weight:
        return None
    xs, ys = zip(*pts)
    coef   = np.polyfit(ys, xs, 1, w=wts)
    xb     = int(np.clip(np.polyval(coef, y_bot), 0, img_w - 1))
    xt     = int(np.polyval(coef, y_top))
    # Clamp top-x so the right line never drifts too far left
    if x_top_min is not None:
        xt = max(xt, int(x_top_min * img_w))
    xt = int(np.clip(xt, 0, img_w - 1))
    return [xb, y_bot, xt, y_top]


# ════════════════════════════════════════════
#  Cascade per side (now passes min_weight)
# ════════════════════════════════════════════
def find_side(edges, side, zone_l, zone_r, y_top, y_bot, img_w, img_h):
    is_right   = side == 'right'
    roi_top    = ROI_TOP_Y_RIGHT if is_right else ROI_TOP_Y
    zone_l_top = RIGHT_ZONE_L_TOP if is_right else None
    roi        = make_side_roi((img_h, img_w), zone_l, zone_r, roi_top, zone_l_top)
    min_weight = MIN_WEIGHT_LEFT if not is_right else MIN_WEIGHT_RIGHT
    gap0       = H_MAX_GAP_RIGHT if is_right else H_MAX_GAP

    passes = [
        (H_THRESHOLD, H_MIN_LEN, gap0      ),
        (8,           10,        gap0 + 50 ),
        (5,            8,        gap0 + 100),
        (4,            6,        gap0 + 150),
    ]
    for thr, mlen, mgap in passes:
        lines    = hough(edges, roi, thr, mlen, mgap)
        pts, wts = collect(lines, side, zone_l, zone_r, img_w)
        x_top_min = RIGHT_TOP_X_MIN if is_right else None
        result   = fit(pts, wts, y_top, y_bot, img_w, min_weight, x_top_min)
        if result is not None:
            return result
    return None


# ════════════════════════════════════════════
#  Improvement 3: smooth endpoints over time
#  Stores (x_bot, x_top) tuples in a deque
#  and returns the running mean.
# ════════════════════════════════════════════
def smooth(raw_line, history, y_bot, y_top):
    if raw_line is not None:
        # Store only the x values; y values are fixed constants
        history.append((raw_line[0], raw_line[2]))
    if not history:
        return None
    xb = int(np.mean([h[0] for h in history]))
    xt = int(np.mean([h[1] for h in history]))
    return [xb, y_bot, xt, y_top]


# ════════════════════════════════════════════
#  Main detection (unchanged)
# ════════════════════════════════════════════
def average_lines(image, edges):
    h, w     = image.shape[:2]
    y_top_l  = int(h * ROI_TOP_Y)
    y_top_r  = int(h * ROI_TOP_Y_RIGHT)
    y_bot    = h
    left     = find_side(edges, 'left',  LEFT_ZONE_L,  LEFT_ZONE_R,
                          y_top_l, y_bot, w, h)
    right    = find_side(edges, 'right', RIGHT_ZONE_L, RIGHT_ZONE_R,
                          y_top_r, y_bot, w, h)
    return left, right, y_top_l, y_top_r, y_bot


# ════════════════════════════════════════════
#  Center point (unchanged)
# ════════════════════════════════════════════
def compute_center(left, right):
    if left is None or right is None:
        return None
    return ((left[0] + right[0]) // 2,
            (left[1] + right[1]) // 2)


# ════════════════════════════════════════════
#  Draw (unchanged)
# ════════════════════════════════════════════
def draw_results(image, left, right, center):
    out = image.copy()
    for line in (left, right):
        if line is not None:
            x1, y1, x2, y2 = line
            cv2.line(out, (x1, y1), (x2, y2), LANE_COLOR, LANE_THICKNESS)
    if center is not None:
        cv2.circle(out, center, CENTER_RADIUS,     CENTER_COLOR, -1)
        cv2.circle(out, center, CENTER_RADIUS + 4, LANE_COLOR,   2)
    return out


# ════════════════════════════════════════════
#  Per-image pipeline
# ════════════════════════════════════════════
def process_image(image_path, output_path):
    image = cv2.imread(image_path)
    if image is None:
        print(f"  [skip] cannot read: {image_path}")
        return

    # Undistort if calibration data was loaded
    # Straight road edges → more Hough votes per line → better polyfit
    if MTX is not None and DIST is not None:
        h, w   = image.shape[:2]
        newmtx, roi = cv2.getOptimalNewCameraMatrix(MTX, DIST, (w, h), 1, (w, h))
        image  = cv2.undistort(image, MTX, DIST, None, newmtx)

    edges, wmask, gray              = preprocess(image)
    left, right, y_top_l, y_top_r, y_bot = average_lines(image, edges)

    # Apply temporal smoothing — improvement 3
    left_s  = smooth(left,  _left_hist,  y_bot, y_top_l)
    right_s = smooth(right, _right_hist, y_bot, y_top_r)

    center = compute_center(left_s, right_s)
    result = draw_results(image, left_s, right_s, center)

    cv2.imwrite(output_path, result)
    name = os.path.basename(output_path)
    print(f"  {name}  left={'OK  ' if left_s else 'MISS'}  "
          f"right={'OK' if right_s else 'MISS'}")

    if SAVE_DEBUG:
        base  = os.path.splitext(output_path)[0]
        roi_l = make_side_roi(image.shape, LEFT_ZONE_L,  LEFT_ZONE_R)
        roi_r = make_side_roi(image.shape, RIGHT_ZONE_L, RIGHT_ZONE_R,
                              ROI_TOP_Y_RIGHT, RIGHT_ZONE_L_TOP)
        cv2.imwrite(base + "_1_gray_clahe.jpg",  gray)
        cv2.imwrite(base + "_2_white_mask.jpg",  wmask)
        cv2.imwrite(base + "_3_edges_full.jpg",  edges)
        cv2.imwrite(base + "_4_edges_left.jpg",  cv2.bitwise_and(edges, roi_l))
        cv2.imwrite(base + "_5_edges_right.jpg", cv2.bitwise_and(edges, roi_r))


# ════════════════════════════════════════════
#  Main
# ════════════════════════════════════════════
def main():
    _left_hist.clear()
    _right_hist.clear()

    image_paths = sorted(glob.glob(os.path.join(INPUT_FOLDER, "*.jpg")))
    if not image_paths:
        print(f"No .jpg images found in '{INPUT_FOLDER}/'")
        return
    print(f"Processing {len(image_paths)} image(s)…\n")
    for path in image_paths:
        out = os.path.join(OUTPUT_FOLDER, "detected_" + os.path.basename(path))
        process_image(path, out)
    print("\nDone.")


if __name__ == "__main__":
    main()