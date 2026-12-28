"""
Orbiting-gem detector for The Tower autoclicker.

Finds the magenta-bordered gem box that orbits the tower. The box is
tidally locked (one face always points toward the tower), so it can
appear at any rotation — this detector is rotation-invariant via
cv2.minAreaRect + circularity filter + contour-to-edge alignment.

Also provides:
- find_tower_center(): grayscale Hough circle on the orbit ring to locate
  the tower center (needed because the bottom menu shifts the tower when open).
- screencap_raw():     ~2x faster than `screencap -p` since it skips
  on-device PNG encoding.
- predict_tap(): extrapolate the gem's orbital position forward to
  compensate for the screencap+detect+tap pipeline latency.
"""
import math
import os
import subprocess
import threading
import time
from collections import deque

import cv2
import numpy as np


# ---------- gem detector ----------

# Magenta outline HSV range (OpenCV H is 0-180). S>=120 drops the soft halo
# glow so the clean bright-magenta outline dominates the mask — this is
# what lets contour fitting recover a tight rotated square.
MAGENTA_LO = np.array([135, 120, 100])
MAGENTA_HI = np.array([160, 255, 255])

# Expected gem side length (pixels) on native 1080x2400 frames.
# Real floating-gem boxes are ~70–80px; sub-60 candidates have been
# diamond-shaped enemies / FX with a bright rim.
MIN_SIDE = 60
MAX_SIDE = 120

# Side-length uniformity: max(side)/min(side) <= this.
MAX_SIDE_RATIO = 1.35

# Max deviation from 90° at each corner.
MAX_ANGLE_DEV_DEG = 22

# Max contour circularity (4πA/P²). The floating gem is a rotated square
# outline (~0.785); healing enemies (circle + 4 nubs) are ~0.79+. Raised to
# 0.85 to let the gem through; interior density filter catches hollow enemies.
MAX_CIRCULARITY = 0.85

# Fraction of contour points that must lie within CONTOUR_MATCH_DIST of a
# fitted-rectangle edge. Rotation-invariant (no rasterization artifacts).
# 0.65 rejected real gems on busy waves when magenta particles broke the
# outline (align≈0.45–0.55 while the diamond was still clearly on-orbit).
CONTOUR_MATCH_DIST = 3.0
MIN_EDGE_ALIGN = 0.48

# Interior magenta density bounds (eroded polygon). Gem icon reliably puts
# 0.13-0.55; circle-with-nubs enemies have 0.05-0.15.
MIN_INTERIOR = 0.13
MAX_INTERIOR = 0.60

# Fraction of the *deep* interior that must be near-white (high V, low S).
# Real floating gems have a white faceted-diamond icon that survives heavy
# erosion (~0.23–0.28 at erode=5). Diamond-shaped enemies are hollow white
# rings — after erode=3–5 their white fraction collapses to ~0.05.
MIN_WHITE_CORE = 0.12
WHITE_ERODE_ITERS = 5

# The gemstone icon is one large connected white blob (~4k px at 1080p).
# Enemy/FX FPs that pass the white-fraction gate are scattered speckles
# (many components, largest blob only ~100–250 px).
MIN_WHITE_BLOB_AREA = 800
MAX_WHITE_BLOBS = 5

# After stripping the border ring, real gem icons sit at ~0.23–0.25 white.
# Diamond enemies with a bright bloom wash the interior to ~0.35–0.50 white.
MAX_INNER_WHITE = 0.30


def magenta_mask(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, MAGENTA_LO, MAGENTA_HI)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)


def _interior_white_mask(img_bgr, pts, erode_iters=None):
    """Deep-interior near-white mask and its pixel count."""
    if erode_iters is None:
        erode_iters = WHITE_ERODE_ITERS
    H, W = img_bgr.shape[:2]
    filled = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(filled, [pts.astype(np.int32)], 255)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    interior = cv2.erode(filled, k, iterations=erode_iters)
    ip = int((interior > 0).sum())
    if ip == 0:
        return None, 0, 0.0
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    white = (
        (hsv[:, :, 2] >= 180)
        & (hsv[:, :, 1] <= 90)
        & (interior > 0)
    )
    return white.astype(np.uint8) * 255, ip, int(white.sum()) / ip


def _interior_white_fraction(img_bgr, pts):
    """Share of the deep interior that is near-white (gem diamond icon)."""
    _, _, frac = _interior_white_mask(img_bgr, pts)
    return frac


def _white_icon_ok(img_bgr, pts):
    """True if deep-interior white looks like one solid gemstone icon."""
    # Milder erode so the icon stays one connected component for blob stats.
    white, _, frac = _interior_white_mask(img_bgr, pts, erode_iters=2)
    if white is None or frac < MIN_WHITE_CORE:
        return False
    # Bloom-filled diamond enemies light up the whole interior; the real
    # gemstone icon is denser line-art at a lower white fill fraction.
    # Check at erode=3 where the gap is clean (~0.23 real vs ~0.36 bloom).
    _, _, deep_frac = _interior_white_mask(img_bgr, pts, erode_iters=3)
    if deep_frac > MAX_INNER_WHITE:
        return False
    cnts, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts or len(cnts) > MAX_WHITE_BLOBS:
        return False
    area = max(cv2.contourArea(c) for c in cnts)
    return area >= MIN_WHITE_BLOB_AREA


def _quad_geometry(pts):
    p = pts.reshape(-1, 2).astype(np.float64)
    cx, cy = p.mean(axis=0)
    order = np.argsort(np.arctan2(p[:, 1] - cy, p[:, 0] - cx))
    p = p[order]
    sides = [float(np.linalg.norm(p[(i + 1) % 4] - p[i])) for i in range(4)]
    corner_angles = []
    for i in range(4):
        v1 = p[(i - 1) % 4] - p[i]
        v2 = p[(i + 1) % 4] - p[i]
        cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        corner_angles.append(math.degrees(math.acos(max(-1.0, min(1.0, cosang)))))
    return sides, corner_angles, p


def _score_quad(sides, angles):
    mn, mx = min(sides), max(sides)
    side_ratio = mx / max(mn, 1e-9)
    max_angle_dev = max(abs(a - 90.0) for a in angles)
    if side_ratio > MAX_SIDE_RATIO or max_angle_dev > MAX_ANGLE_DEV_DEG:
        return 0.0
    side_score = 1.0 - (side_ratio - 1.0) / (MAX_SIDE_RATIO - 1.0)
    angle_score = 1.0 - max_angle_dev / MAX_ANGLE_DEV_DEG
    return 0.6 * side_score + 0.4 * angle_score


def _edge_alignment(contour, pts):
    c = contour.reshape(-1, 2).astype(np.float64)
    edges = []
    for i in range(4):
        a, b = pts[i], pts[(i + 1) % 4]
        v = b - a
        L = np.linalg.norm(v)
        if L < 1e-6:
            continue
        t = v / L
        n = np.array([-t[1], t[0]])
        edges.append((a, b, t, n, L))
    if not edges:
        return 0.0
    dists = []
    for p in c:
        best = 1e9
        for (a, b, t, n, L) in edges:
            ap = p - a
            proj = np.dot(ap, t)
            if proj < 0:
                d = np.linalg.norm(p - a)
            elif proj > L:
                d = np.linalg.norm(p - b)
            else:
                d = abs(np.dot(ap, n))
            if d < best:
                best = d
        dists.append(best)
    return float((np.array(dists) <= CONTOUR_MATCH_DIST).mean())


def _interior_magenta_density(mask, pts):
    H, W = mask.shape
    filled = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(filled, [pts.astype(np.int32)], 255)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    interior = cv2.erode(filled, k, iterations=2)
    ip = int((interior > 0).sum())
    if ip == 0:
        return 0.0
    inter = cv2.bitwise_and(interior, mask)
    return int((inter > 0).sum()) / ip


def detect_gem_near(img_bgr, predicted_xy, search_r=None):
    """Lightweight gem locator for tracking: find the magenta centroid
    within search_r pixels of predicted_xy. Returns (cx, cy, score) or None.
    Uses blob centroid instead of contour fitting so it works on H.264
    compressed frames where the gem outline is too fragmented for the
    full contour-based detector."""
    px, py = int(predicted_xy[0]), int(predicted_xy[1])
    H, W = img_bgr.shape[:2]
    if search_r is None:
        search_r = int(W * 130 / 1080)
    x0, y0 = max(0, px - search_r), max(0, py - search_r)
    x1, y1 = min(W, px + search_r), min(H, py + search_r)
    roi = img_bgr[y0:y1, x0:x1]
    mask = magenta_mask(roi)
    # Centroid of the whole mask gets pulled onto the tower and nearby
    # enemies whenever the window holds more than the gem. Use the blob
    # closest to the prediction instead.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Blob area scales with the frame. 180 px² and a full score at 600 px²
    # are the 1080×2400 calibration.
    area_scale = (W / 1080.0) * (H / 2400.0)
    min_area = 180.0 * area_scale
    full_area = 600.0 * area_scale
    best = None
    best_d = None
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"]) + x0
        cy = int(M["m01"] / M["m00"]) + y0
        d = math.hypot(cx - px, cy - py)
        if best_d is None or d < best_d:
            best_d = d
            best = (cx, cy, min(1.0, area / full_area))
    return best


def detect_gem_orbit_blob(img_bgr, tower):
    """Fallback when the square outline merges with nearby magenta particles.

    The contour detector needs a clean rotated square. During busy waves the
    gem's magenta halo joins enemy glow and every shape check fails, while the
    blob centroid is still on the gem. Pick the largest on-orbit magenta blob
    in the gem size band. `tower` is (cx, cy, ring_r).
    """
    if tower is None:
        return None
    tx, ty, ring_r = tower
    H, W = img_bgr.shape[:2]
    area_scale = (W / 1080.0) * (H / 2400.0)
    # Clean gem outline ~1.5–2.5k px; merged halo with particles up to ~8k.
    # Smaller blobs are enemy glow near the tower.
    min_area = 1500.0 * area_scale
    max_area = 9000.0 * area_scale
    mask = magenta_mask(img_bgr)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        radius = math.hypot(cx - tx, cy - ty)
        # Real gem rides ~0.55–0.65 of ring_r (~250px at 1080 wide). Inner
        # blobs are tower/enemy glow; a too-small Hough ring must not let
        # those through. Floor is 18% of frame width.
        r_min = max(W * 0.18, ring_r * 0.48)
        if not (r_min <= radius <= ring_r * 0.72):
            continue
        # Largest blob in band — a merged halo is still the gem.
        if best is None or area > best[0]:
            best = (area, cx, cy)
    if best is None:
        return None
    area, cx, cy = best
    # Floor above the usual gem min_score (0.70) so a confirmed on-orbit
    # blob is never dropped for a soft area score.
    return 0.75, cx, cy, math.sqrt(area)


def detect_gem(img_bgr):
    """
    Return (score, cx, cy, side) for the best gem candidate, or None.
    """
    mask = magenta_mask(img_bgr)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    best = None
    for c in contours:
        peri = cv2.arcLength(c, True)
        if peri < 4 * MIN_SIDE * 0.7 or peri > 4 * MAX_SIDE * 1.8:
            continue
        area = cv2.contourArea(c)
        if area <= 0:
            continue
        circularity = 4 * math.pi * area / (peri * peri)
        if circularity > MAX_CIRCULARITY:
            continue

        rect = cv2.minAreaRect(c)
        (_, _), (rw, rh), _ = rect
        rw, rh = max(rw, rh), min(rw, rh)
        if rh < 1 or not (MIN_SIDE <= rh <= MAX_SIDE and MIN_SIDE <= rw <= MAX_SIDE):
            continue
        if rw / rh > MAX_SIDE_RATIO:
            continue

        pts = cv2.boxPoints(rect).astype(np.float64)
        sides, angles, pts = _quad_geometry(pts)
        quad_score = _score_quad(sides, angles)
        if quad_score <= 0:
            continue

        align = _edge_alignment(c, pts)
        if align < MIN_EDGE_ALIGN:
            continue

        interior = _interior_magenta_density(mask, pts)
        if interior < MIN_INTERIOR or interior > MAX_INTERIOR:
            continue

        white = _interior_white_fraction(img_bgr, pts)
        if white < MIN_WHITE_CORE:
            continue
        if not _white_icon_ok(img_bgr, pts):
            continue

        score = (
            0.30 * quad_score
            + 0.30 * align
            + 0.20 * min(1.0, interior / 0.30)
            + 0.20 * min(1.0, white / 0.20)
        )
        cx = int(pts[:, 0].mean())
        cy = int(pts[:, 1].mean())
        side = sum(sides) / 4.0
        if best is None or score > best[0]:
            best = (score, cx, cy, side)

    return best


# ---------- Nuke button ----------

# White bomb glyph with three small circles, at a reference height of 1024 px.
# The glyph identifies the button; its border distinguishes ready from disabled.
_NUKE_GLYPH = cv2.GaussianBlur(np.array([
    [255 if pixel == "#" else 0 for pixel in row] for row in (
        "................................",
        "..........###.###.###...........",
        "..........#.##...#..#...........",
        "..........##.#...#.##...........",
        "...........###...###............",
        ".............#####..............",
        "............##...##.............",
        "...........#......##............",
        "...........#.......#............",
        "...........#.......#............",
        "...........#.......#............",
        "...........#.......#.....##.....",
        "...........#.......#...#....#...",
        "...........#.......#..#......#..",
        "...........#.......#..#..##..#..",
        "...........#.......#..#...#.....",
        "...........#.......#..#......#..",
        "............#.....#..........#..",
        ".....####....#####.....##..##...",
        "....#....#......................",
        "...#......#.....................",
        "...#..##..#.....##..##..........",
        "...#...#..#....#.....#..........",
        "...#......#....#..##..#.........",
        "....#....#.....#......#.........",
        ".....####......#..#...#.........",
        "...............#......#.........",
        "................#....#..........",
        ".................###............",
        "................................",
    )
], dtype=np.uint8), (5, 5), 1.0)


def detect_nuke_button(img_bgr):
    """Return ((x, y), ready), or None if the Nuke button isn't visible."""
    h, w = img_bgr.shape[:2]
    ref_w = round(w * 1024 / h)
    if ref_w < 75:
        return None
    scaled = cv2.resize(img_bgr, (ref_w, 1024), interpolation=cv2.INTER_AREA)
    # Upgrade tabs move the HUD up, but the button stays near the left edge.
    roi = scaled[500:900, :round(ref_w * 0.18)]
    th, tw = _NUKE_GLYPH.shape
    if roi.shape[1] < tw:
        return None
    white = cv2.subtract(roi.min(axis=2), 65)
    white = cv2.GaussianBlur(white, (5, 5), 1.0)
    scores = cv2.matchTemplate(white, _NUKE_GLYPH, cv2.TM_CCOEFF_NORMED)
    # Ignore nearly empty patches, where normalization can amplify rounding.
    ink_count = cv2.matchTemplate(
        (white > 20).astype(np.uint8), np.ones((th, tw), np.uint8), cv2.TM_CCORR,
    )
    scores[ink_count < 45] = 0
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    if score < 0.75:
        return None
    y += 500

    def lit_border(y0, y1):
        # Require a long, bright yellow-green line. Particles or the dim
        # Intro Sprint border shouldn't pass this test on both edges.
        border = scaled[y0:y1, max(0, x - 9):x + tw + 8]
        blue, green, red = cv2.split(border)
        rg = np.minimum(red, green)
        lit = (rg >= 145) & (blue <= 0.75 * rg)
        return bool(lit.mean(axis=1).max() >= 0.65)

    ready = lit_border(y - 9, y - 1) and lit_border(y + th, y + th + 10)
    return (round((x + tw / 2) * w / ref_w), round((y + th / 2) * h / 1024)), ready


# ---------- tower center ----------


def _ring_mean_brightness(gray, cx, cy, r, n_samples=32):
    """Sample n_samples pixels on the circumference, return mean grayscale value."""
    h, w = gray.shape
    angles = np.linspace(0, 2 * np.pi, n_samples, endpoint=False)
    xs = np.clip(np.round(cx + r * np.cos(angles)).astype(int), 0, w - 1)
    ys = np.clip(np.round(cy + r * np.sin(angles)).astype(int), 0, h - 1)
    return float(gray[ys, xs].mean())


def find_tower_center(img_bgr, min_ring_brightness=60):
    """Orbit-ring Hough circle → tower center, or None if not found.

    Detects a concentric ring around the tower for (cx, cy). Color-agnostic
    (grayscale). Filters to circles whose center x is within 12% of the
    screen's horizontal midpoint and whose ring fits entirely within the
    image. Among candidates in the mid-screen play band, picks the brightest
    ring nearest mid-height. Radius range: 14%–50% of screen width.

    Returned ring_r is clamped into the gem-orbit band (18–32% of width).
    Busy waves draw huge outer FX rings that used to inflate r_max (letting
    particle blobs through) or, when an inner brick wall won, reject real
    gems at r≈200–270. Orbit gating in the automator also uses a screen-
    fraction band so a wrong Hough radius can't starve detection.

    Runs Hough on a 0.4× downscale — full-res was taking ~10s/frame in the
    automator container and poisoning gem-tap lead predictions.

    Hough is intentionally a bit loose — on busy waves the stricter settings
    missed every ring and the automator treated that as "menu mode".
    """
    h, w = img_bgr.shape[:2]
    scale = 0.4
    sw, sh = max(1, int(w * scale)), max(1, int(h * scale))
    small = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.5)
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(40, int(200 * scale)),
        param1=50, param2=40,
        minRadius=max(1, sw * 14 // 100), maxRadius=max(2, sw // 2),
    )
    if circles is None:
        return None
    # Lift candidates back to full-res coords for brightness sampling / return.
    full_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    cx_screen = w / 2
    # 8% x tolerance — 12% let through off-center FX rings; 6% missed the
    # real tower too often on busy waves (14/18 polls).
    tolerance = w * 0.08
    candidates = []
    for c in circles[0]:
        fx, fy, fr = float(c[0]) / scale, float(c[1]) / scale, float(c[2]) / scale
        if abs(fx - cx_screen) > tolerance:
            continue
        if not (fr <= fx <= w - fr and fr <= fy <= h - fr):
            continue
        if _ring_mean_brightness(full_gray, fx, fy, fr) < min_ring_brightness:
            continue
        candidates.append((fx, fy, fr))
    if not candidates:
        return None
    # Orbit center is near mid-screen (~0.47 of height). Reject high decorative
    # rings and low menu rings even if they are bright.
    play = [c for c in candidates if 0.43 * h <= c[1] <= 0.51 * h]
    if not play:
        # Soft fallback — busy waves sometimes nudge the ring slightly out
        # of the tight band; don't treat that as "menu mode".
        play = [c for c in candidates if 0.38 * h <= c[1] <= 0.54 * h]
    if not play:
        return None
    mid_y = 0.47 * h
    # Prefer geometric center over raw brightness — bright FX rings often
    # sit off-tower and used to win the max-brightness ranking.
    c = min(
        play,
        key=lambda c: (
            (c[0] - cx_screen) ** 2 + (c[1] - mid_y) ** 2,
            -_ring_mean_brightness(full_gray, c[0], c[1], c[2]),
        ),
    )
    # Clamp ring_r into the gem-orbit band. Center comes from whichever
    # concentric ring Hough locked onto; radius is normalized for gating.
    r = min(max(c[2], w * 0.18), w * 0.32)
    return int(round(c[0])), int(round(c[1])), int(round(r))


# ---------- prediction ----------

def predict_tap(gem_xy, tower_xy, latency_s, period_s=12.0, omega=None, clockwise=True):
    """
    Extrapolate the gem's position forward by `latency_s` seconds, assuming
    it moves at constant angular velocity along a circle centered on the
    tower. In image coordinates with y pointing down, clockwise motion on
    screen means atan2 angle INCREASES.

    Pass `omega` (rad/s) directly to override the period_s default — used
    when the caller has measured angular velocity from consecutive frames.
    """
    dx = gem_xy[0] - tower_xy[0]
    dy = gem_xy[1] - tower_xy[1]
    r = math.hypot(dx, dy)
    theta = math.atan2(dy, dx)
    w = omega if omega is not None else (2 * math.pi / period_s)
    if not clockwise:
        w = -w
    theta_future = theta + w * latency_s
    return (
        int(round(tower_xy[0] + r * math.cos(theta_future))),
        int(round(tower_xy[1] + r * math.sin(theta_future))),
    )


# ---------- screencap ----------

def screencap_raw(adb_cmd=None):
    """
    Raw-format screencap over ADB (RGBA). ~2x faster than `screencap -p`
    because the device doesn't PNG-encode. Returns a BGR numpy array.

    `adb_cmd` lets callers supply a custom adb prefix (e.g. running adb
    in a different container); defaults to plain `adb` in $PATH.
    """
    cmd = (adb_cmd or ["adb"]) + ["exec-out", "screencap"]
    r = subprocess.run(cmd, capture_output=True, timeout=15)
    buf = r.stdout
    if len(buf) < 16:
        raise RuntimeError(f"screencap returned only {len(buf)} bytes")
    w = int.from_bytes(buf[0:4], "little")
    h = int.from_bytes(buf[4:8], "little")
    # Modern Android uses a 16-byte header (width, height, format, color-space).
    header = 16
    expected = w * h * 4
    if len(buf) - header != expected:
        # Fallback for older 12-byte header.
        header = 12
        if len(buf) - header != expected:
            raise RuntimeError(
                f"unexpected screencap size: {len(buf)} bytes, want {expected}+12 or +16"
            )
    arr = np.frombuffer(buf[header:header + expected], dtype=np.uint8).reshape(h, w, 4)
    return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)


# ---------- live stream reader ----------

class FrameStream:
    """
    Connects to the droidctrl WebSocket stream, decodes H.264 via ffmpeg,
    and keeps only the latest frame in a deque(maxlen=1). Intended for
    short-lived use during the gem tracking loop.

    Usage:
        with FrameStream("ws://droidctrl:6080/ws", width, height) as fs:
            ts, bgr = fs.latest()   # None if no frame yet
    """

    def __init__(self, ws_url, width, height):
        self._url = ws_url
        self._w = width
        self._h = height
        self._buf = deque(maxlen=1)
        self._stop = threading.Event()
        self._ffmpeg = None
        self._threads = []

    def __enter__(self):
        frame_size = self._w * self._h * 3
        sps_event = threading.Event()
        # Protected by sps_event: written before set(), read after wait().
        sps_initial: list[bytes] = []

        def _ws_reader():
            import websocket
            # Buffer until SPS NAL (00 00 00 01 67 or 00 00 01 67) —
            # the start of a clean GOP. Writing mid-stream slices to ffmpeg
            # before it has SPS/PPS causes "non-existing PPS" decode errors.
            pre_buf = bytearray()
            synced = False

            def _has_sps(data):
                for i in range(len(data) - 4):
                    # 4-byte start code
                    if data[i:i+4] == b'\x00\x00\x00\x01' and (data[i+4] & 0x1f) == 7:
                        return i
                    # 3-byte start code
                    if i + 3 < len(data) and data[i:i+3] == b'\x00\x00\x01' and (data[i+3] & 0x1f) == 7:
                        return i
                return -1

            def _on_message(ws, msg):
                nonlocal pre_buf, synced
                if self._stop.is_set():
                    ws.close()
                    return
                if not isinstance(msg, (bytes, bytearray)):
                    return  # skip JSON control messages
                if synced:
                    if self._ffmpeg is not None:
                        try:
                            self._ffmpeg.stdin.write(msg)
                            self._ffmpeg.stdin.flush()
                        except (BrokenPipeError, OSError):
                            ws.close()
                else:
                    pre_buf += msg
                    idx = _has_sps(pre_buf)
                    if idx >= 0:
                        synced = True
                        chunk = bytes(pre_buf[idx:])
                        print(f"[~] FrameStream: SPS at offset {idx} ({len(chunk)} bytes), starting ffmpeg", flush=True)
                        sps_initial.append(chunk)
                        sps_event.set()
                        pre_buf = bytearray()

            def _on_error(ws, err):
                if not self._stop.is_set():
                    print(f"[!] FrameStream WS error: {err}", flush=True)

            token = os.environ.get("DROIDCTRL_TOKEN", "").strip()
            header = [f"X-Droidctrl-Token: {token}"] if token else None
            ws_app = websocket.WebSocketApp(
                self._url, on_message=_on_message, on_error=_on_error, header=header,
            )
            ws_app.run_forever()
            # Signal that no more data is coming (WS closed before SPS found).
            sps_event.set()
            try:
                if self._ffmpeg is not None:
                    self._ffmpeg.stdin.close()
            except OSError:
                pass

        def _frame_reader():
            # Exit on EOF only. Stopping on the flag between frames leaves
            # ffmpeg's stdout pipe full, and the process then blocks forever
            # in a stdin write while this thread is already gone.
            try:
                while True:
                    data = b""
                    while len(data) < frame_size:
                        try:
                            chunk = self._ffmpeg.stdout.read(frame_size - len(data))
                        except OSError:
                            return
                        if not chunk:
                            return
                        data += chunk
                    arr = np.frombuffer(data, dtype=np.uint8).reshape(self._h, self._w, 3)
                    now = time.monotonic()
                    # Still drain ffmpeg, but don't copy a frame the tracker will
                    # not read. 8 Hz tracking only needs a frame every ~80ms.
                    if self._buf and now - self._buf[-1][0] < 0.08:
                        continue
                    self._buf.append((now, arr.copy()))
            except Exception as e:
                print(f"[!] FrameStream reader: {e}", flush=True)

        # Start WS reader first; it buffers until SPS then signals sps_event.
        t_ws = threading.Thread(target=_ws_reader, daemon=True)
        t_ws.start()
        self._threads.append(t_ws)

        # Wait for first SPS before starting ffmpeg so it gets clean input
        # and doesn't error on "unspecified size" from an empty/mid-stream pipe.
        if not sps_event.wait(timeout=15):
            print("[!] FrameStream: timeout waiting for SPS", flush=True)
            self._stop.set()
            return self

        if not sps_initial:
            # WS closed without SPS
            print("[!] FrameStream: WS closed before SPS received", flush=True)
            self._stop.set()
            return self

        self._ffmpeg = subprocess.Popen(
            [
                "ffmpeg", "-loglevel", "warning",
                "-f", "h264",
                "-i", "pipe:0",
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{self._w}x{self._h}",
                "pipe:1",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
        )
        # Feed the buffered SPS immediately so ffmpeg can parse codec params
        self._ffmpeg.stdin.write(sps_initial[0])
        self._ffmpeg.stdin.flush()

        t_fr = threading.Thread(target=_frame_reader, daemon=True)
        t_fr.start()
        self._threads.append(t_fr)

        return self

    def latest(self):
        """Return (timestamp, bgr_array) or None if no frame received yet."""
        return self._buf[-1] if self._buf else None

    def __exit__(self, *_):
        ffmpeg = self._ffmpeg
        # Kill before closing stdin. The websocket thread may be blocked
        # inside stdin.write() while ffmpeg is blocked on a full stdout
        # pipe. close() needs that same buffer lock and never returns,
        # so the poll loop never comes back to claim or the next gem.
        if ffmpeg is not None and ffmpeg.poll() is None:
            ffmpeg.kill()
        self._stop.set()
        if ffmpeg is not None:
            try:
                if ffmpeg.stdin:
                    ffmpeg.stdin.close()
            except OSError:
                pass
            try:
                ffmpeg.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
