"""
Automates clicking the orbiting gem, CLAIM, and RETRY in The Tower (Tech
Tree Games) on Android. Each tick takes a raw screenshot via ADB and:

  1. Runs the CV gem detector (rotation-invariant contour match, see
     gem.py). If a gem is found within the orbit-radius tolerance, taps
     the predicted *future* position that compensates for the screenshot
     + detect + tap pipeline latency.
  2. Runs Tesseract OCR for CLAIM and taps if found.
  3. OCRs for RETRY on the death screen.

Priority order: gem > claim > retry. At most one tap per tick so that
we don't accidentally double-input on the phone.

Why OCR for CLAIM/RETRY but CV for gem: The Tower is a Unity game that
renders its UI inside a single SurfaceView, so Android's accessibility
tree sees nothing useful. Text labels OCR cleanly; the gem is a pure
sprite with no text so it needs shape-based detection.
"""
import io
import math
import os
import re
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import requests

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

import gem

POLL_INTERVAL = int(os.environ.get("POLL_INTERVAL", "10"))
RETRY_WAIT = int(os.environ.get("RETRY_WAIT", "180"))
UPDATE_TIMEOUT = int(os.environ.get("UPDATE_TIMEOUT", str(6 * 24 * 3600)))
STREAM_URL = os.environ.get("STREAM_URL", "ws://droidctrl:6080/ws?passive=1")
STREAM_TAP_URL = os.environ.get("STREAM_TAP_URL", "http://droidctrl:6080/tap")
# Phone resolution — used to size the ffmpeg decoder in FrameStream.
PHONE_W = int(os.environ.get("SCREEN_WIDTH", "1080"))
PHONE_H = int(os.environ.get("SCREEN_HEIGHT", "2400"))

RETRY_WEBHOOK = os.environ.get("RETRY_WEBHOOK", "")
RETRY_WEBHOOK_MESSAGE = os.environ.get(
    "RETRY_WEBHOOK_MESSAGE",
    "Run ended — retry pending (waiting {wait}s).",
)
RETRY_WEBHOOK_AVATAR = os.environ.get(
    "RETRY_WEBHOOK_AVATAR",
    "https://raw.githubusercontent.com/crognlie/droidctrl/main/favicons/droidctrl-64x64.png",
)
UPDATE_WEBHOOK = os.environ.get("UPDATE_WEBHOOK", "")
UPDATE_WEBHOOK_AVATAR = os.environ.get("UPDATE_WEBHOOK_AVATAR", RETRY_WEBHOOK_AVATAR)
BACKUP_DIR = os.environ.get("BACKUP_DIR", "")
try:
    _st = os.stat("/backup")
    _backup_uid, _backup_gid = _st.st_uid, _st.st_gid
except OSError:
    _backup_uid, _backup_gid = -1, -1


def _chown(path):
    try:
        os.chown(path, _backup_uid, _backup_gid)
    except OSError:
        pass
RETURN_WAIT = 180  # seconds before auto-tapping "return to game" overlay

PLAYERINFO_SRC = "/sdcard/Android/data/com.TechTreeGames.TheTower/files/playerInfo.dat"

TOWER_PACKAGE = "com.TechTreeGames.TheTower"
TOWER_ACTIVITY = f"{TOWER_PACKAGE}/com.unity3d.player.UnityPlayerActivity"

MIN_CONFIDENCE = int(os.environ.get("MIN_CONFIDENCE", "80"))
SCALE = int(os.environ.get("SCALE", "3"))
# Tesseract normally returns in well under a second; occasionally the
# subprocess itself wedges for minutes with no OS-level explanation. Without
# a timeout this blocks the whole poll loop indefinitely (observed hang: one
# ocr_find call sat for 5+ minutes). pytesseract kills the process and raises
# RuntimeError on expiry, which the run() loop's try/except already handles.
OCR_TIMEOUT = int(os.environ.get("OCR_TIMEOUT", "10"))

GEM_MIN_SCORE = float(os.environ.get("GEM_MIN_SCORE", "0.70"))
GEM_PERIOD = float(os.environ.get("GEM_PERIOD", "12.0"))
# Image-capture-to-tap latency (seconds). The gem moves at 2π·radius /
# period ≈ 160 px/s on a 1080x2400 frame, so a ~900 ms latency requires
# predicting ~27° of orbital rotation forward.
PIPELINE_LATENCY = float(os.environ.get("PIPELINE_LATENCY", "0.9"))
# Extra headroom on top of measured post-screencap elapsed. Includes typical
# on-device screencap start→bytes latency that t_cap cannot see.
GEM_TAP_LATENCY = float(os.environ.get("GEM_TAP_LATENCY", "0.40"))
# Hard cap — full-res Hough used to take ~10s and a 10s lead (≈1 orbit) with
# a slightly wrong omega lands nowhere near the gem. Prefer a fresh frame.
GEM_MAX_LEAD = float(os.environ.get("GEM_MAX_LEAD", "2.0"))
# Tower center is stable in-run; long cache avoids Hough on most polls.
TOWER_CACHE_SECS = float(os.environ.get("TOWER_CACHE_SECS", "45.0"))
_cached_tower = None  # (cx, cy, r, monotonic_time)
# Latency for the live-stream tracking path (decode, HTTP tap, adb shell).
STREAM_LATENCY = float(os.environ.get("STREAM_LATENCY", "0.45"))
# Orbit is ~12s; an 8 Hz sample is enough for the magenta centroid lock.
TRACK_INTERVAL = 0.125
# When a real tower is on screen, return/retry OCR is cheap after cropping
# but still not worth every poll. Never stretch this to RETRY_INTERVAL (300s)
# or a Hough false-positive on the death dialog hides RETRY for minutes.
OVERLAY_SCAN_GAP = 20.0

# Hard safety floor, independent of orbit-radius filtering: never tap a
# detected or predicted gem position above this y coordinate. The top HUD
# (gem count row, wave/boss progress bar) lives up here, and the gem-shape
# detector has no region/shape filter — it can latch onto static UI (e.g.
# the progress bar's magenta icon) and produce a tap that opens a menu and
# pauses the game (seen 2026-08-27: tap at y=188 opened the Modules/Perks
# menu and left the game paused for hours). The orbit-radius check alone
# doesn't catch this because a large enough tower ring makes that y still
# "on-orbit" by radius. Expressed as a fraction of screen height so it
# holds across phone resolutions.
GEM_SAFE_Y_FRAC = float(os.environ.get("GEM_SAFE_Y_FRAC", "0.17"))
GEM_SAFE_Y_MIN = PHONE_H * GEM_SAFE_Y_FRAC

# Matching hard ceiling at the bottom of the play area: never tap at or below
# this y coordinate either. The zoom stepper (-/x/+) and the Tier/Wave stat
# box live down here, and tapping the stat box opens a menu the same way the
# top-HUD false positive did (seen 2026-08-28: tap at y=1488 landed on the
# Tier/Wave box while the Attack Upgrades panel was open). Measured stepper
# top edge is y=1375 with the upgrades panel open vs. y=2058 with it closed;
# use the more restrictive (smaller) value as a flat, state-independent bound
# since the orbit ring itself never gets anywhere close to that low.
GEM_SAFE_Y_MAX_FRAC = float(os.environ.get("GEM_SAFE_Y_MAX_FRAC", "0.573"))
GEM_SAFE_Y_MAX = PHONE_H * GEM_SAFE_Y_MAX_FRAC

# Angular velocity estimate updated from consecutive gem detections.
# Starts at the GEM_PERIOD default; EMA-smoothed (α=0.25) toward the
# measured value each time we observe the gem on back-to-back polls.
_smoothed_omega = 2 * math.pi / GEM_PERIOD  # rad/s
_last_gem_obs = None  # (angle_rad, monotonic_time) of previous detection


def _update_omega(gem_x, gem_y, tower, obs_time):
    """Update _smoothed_omega from any two gem observations.

    Works across orbit boundaries: N full orbits elapsed between observations
    is estimated from the current smoothed period, then the total angular
    displacement (N·2π + fractional remainder) is divided by dt to get the
    measured omega.
    """
    global _smoothed_omega, _last_gem_obs
    angle = math.atan2(gem_y - tower[1], gem_x - tower[0])
    if _last_gem_obs is not None:
        last_angle, last_t = _last_gem_obs
        dt = obs_time - last_t
        est_period = 2 * math.pi / _smoothed_omega
        # Reject if too short (same detection re-processed) or too stale (period
        # estimate might be too far off to resolve N correctly)
        if dt >= 2.0 and dt <= est_period * 8:
            # Number of complete orbits elapsed
            n_orbits = round(dt / est_period)
            # Clockwise in screen coords → angle increases; fractional displacement
            frac = (angle - last_angle) % (2 * math.pi)
            total_rotation = n_orbits * 2 * math.pi + frac
            if total_rotation > 0.1:
                measured = total_rotation / dt
                # Sanity gate: reject implied period outside 4–30 s
                if (2 * math.pi / 30) <= measured <= (2 * math.pi / 4):
                    prev_period = est_period
                    _smoothed_omega = 0.25 * measured + 0.75 * _smoothed_omega
                    new_period = 2 * math.pi / _smoothed_omega
                    print(
                        f"[~] gem omega: measured={2*math.pi/measured:.1f}s (n={n_orbits}, dt={dt:.0f}s)  "
                        f"smoothed {prev_period:.1f}s → {new_period:.1f}s",
                        flush=True,
                    )
    _last_gem_obs = (angle, obs_time)


def bgr_to_pil(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def preprocess_for_ocr(img_pil):
    img = img_pil.resize((img_pil.width * SCALE, img_pil.height * SCALE), Image.LANCZOS)
    img = img.filter(ImageFilter.SHARPEN)
    img = img.convert("L")
    # Button outlines (long horizontal/vertical white runs) confuse Tesseract's
    # layout analysis and cause it to skip the text inside — notably RETRY/HOME
    # on the post-death screen. Morphologically extract those long lines and
    # subtract them, leaving the glyph strokes intact.
    arr = np.where(np.array(img) > 140, 255, 0).astype(np.uint8)
    line_len = 40 * SCALE
    h_lines = cv2.morphologyEx(arr, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (line_len, 1)))
    v_lines = cv2.morphologyEx(arr, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, line_len)))
    arr = cv2.subtract(arr, cv2.bitwise_or(h_lines, v_lines))
    return Image.fromarray(arr)


def ocr_find(img_pil, word):
    """Return (cx, cy) of the first high-confidence OCR match of `word`, or None."""
    processed = preprocess_for_ocr(img_pil)
    data = pytesseract.image_to_data(
        processed,
        config="--psm 11",
        output_type=pytesseract.Output.DICT,
        timeout=OCR_TIMEOUT,
    )
    for i, text in enumerate(data["text"]):
        if text.lower().strip() == word and int(data["conf"][i]) >= MIN_CONFIDENCE:
            cx = (data["left"][i] + data["width"][i] // 2) // SCALE
            cy = (data["top"][i] + data["height"][i] // 2) // SCALE
            return (cx, cy)
    return None


def ocr_find_in_region(img_pil, word, x0_frac=0.0, y0_frac=0.0, x1_frac=1.0, y1_frac=1.0):
    """Like ocr_find but restricted to a fractional region of the image.
    Returns coordinates in full-image space."""
    w, h = img_pil.size
    x0, y0 = int(w * x0_frac), int(h * y0_frac)
    x1, y1 = int(w * x1_frac), int(h * y1_frac)
    crop = img_pil.crop((x0, y0, x1, y1))
    pos = ocr_find(crop, word)
    if pos is None:
        return None
    return (pos[0] + x0, pos[1] + y0)


def is_tower_focused():
    r = subprocess.run(
        ["adb", "shell", "dumpsys", "window"],
        capture_output=True, text=True, timeout=5,
    )
    return any(
        TOWER_PACKAGE in line
        for line in r.stdout.splitlines()
        if "mCurrentFocus" in line
    )


def tap(x, y):
    subprocess.run(["adb", "shell", "input", "tap", str(x), str(y)], timeout=5)


def exit_tower():
    """Press Home and wait for playerInfo.dat to update (game saved)."""
    def get_mtime():
        r = subprocess.run(["adb", "shell", "stat", "-c", "%Y", PLAYERINFO_SRC],
                           capture_output=True, text=True, timeout=5)
        try:
            return int(r.stdout.strip())
        except ValueError:
            return 0

    mtime_before = get_mtime()
    print("[*] exit_tower: pressing Home — waiting for game to save", flush=True)
    subprocess.run(["adb", "shell", "input", "keyevent", "KEYCODE_HOME"],
                   capture_output=True, timeout=5)
    for _ in range(10):
        time.sleep(1)
        if get_mtime() > mtime_before:
            print("[*] exit_tower: save detected", flush=True)
            return
    print("[!] exit_tower: no save detected after 10s", flush=True)


def kill_tower():
    """Kill the Tower process and wait for it to exit."""
    print("[*] kill_tower: killing process", flush=True)
    subprocess.run(["adb", "shell", "am", "kill", TOWER_PACKAGE],
                   capture_output=True, timeout=5)
    for _ in range(10):
        r = subprocess.run(["adb", "shell", "pidof", TOWER_PACKAGE],
                           capture_output=True, text=True, timeout=5)
        if not r.stdout.strip():
            print("[*] kill_tower: Tower exited", flush=True)
            return
        time.sleep(1)
    print("[!] kill_tower: Tower still running after 10s — continuing anyway", flush=True)


def start_tower():
    """Launch Tower and wait up to 15s for it to become focused."""
    print("[*] restart: launching Tower", flush=True)
    subprocess.run(["adb", "shell", "am", "start", "-n", TOWER_ACTIVITY],
                   capture_output=True, timeout=5)
    for _ in range(15):
        if is_tower_focused():
            print("[*] restart: Tower is focused — done", flush=True)
            return
        time.sleep(1)
    print("[!] restart: Tower didn't focus within 15s", flush=True)


_PLAYSTORE_CROP = (540, 635, 1040, 715)  # right-button row on The Tower's Play Store page


def _read_playstore_button(img_pil):
    """Return (text, tap_x, tap_y) for the right action button, or (None, None, None)."""
    cx0, cy0 = _PLAYSTORE_CROP[0], _PLAYSTORE_CROP[1]
    crop = img_pil.crop(_PLAYSTORE_CROP)
    crop = ImageEnhance.Contrast(crop).enhance(3)
    data = pytesseract.image_to_data(crop, config="--psm 11", output_type=pytesseract.Output.DICT,
                                      timeout=OCR_TIMEOUT)
    for i, word in enumerate(data["text"]):
        w = word.strip().lower()
        if w in ("update", "play", "open"):
            x, y, bw, bh = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            tap_x = cx0 + x + bw // 2
            tap_y = cy0 + y + bh // 2
            return word.strip(), tap_x, tap_y
    return None, None, None


def _save_update_check_shot(img_pil, label, tap_xy=None):
    """Save a screenshot of an update-check step to /backup/update_check/ for verification.
    Annotates the detected tap point (if any) and the OCR crop box."""
    if not BACKUP_DIR:
        return
    shot_dir = Path("/backup") / "update_check"
    shot_dir.mkdir(exist_ok=True)
    _chown(shot_dir)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ann = img_pil.copy()
    draw = ImageDraw.Draw(ann)
    draw.rectangle(_PLAYSTORE_CROP, outline=(0, 255, 255), width=2)
    if tap_xy is not None:
        px, py = tap_xy
        r = 30
        draw.line([(px - r, py), (px + r, py)], fill=(0, 255, 0), width=2)
        draw.line([(px, py - r), (px, py + r)], fill=(0, 255, 0), width=2)
        draw.ellipse([(px - r, py - r), (px + r, py + r)], outline=(0, 255, 0), width=2)
    img_path = shot_dir / f"{ts}_{label}.png"
    ann.save(str(img_path))
    _chown(img_path)
    print(f"[*] update check: saved {img_path.name}", flush=True)


_last_update_check = time.monotonic() - UPDATE_TIMEOUT  # seeded expired so the first check runs


def check_and_install_update():
    """Open Play Store page for The Tower; if Update button is present, tap it and wait for install."""
    global _last_update_check
    _last_update_check = time.monotonic()
    print("[*] update check: opening Play Store", flush=True)
    subprocess.run(["adb", "shell", "am", "start", "-a", "android.intent.action.VIEW",
                    "-d", "market://details?id=com.TechTreeGames.TheTower"],
                   capture_output=True, timeout=5)
    time.sleep(4)

    img = bgr_to_pil(gem.screencap_raw())
    btn_text, tap_x, tap_y = _read_playstore_button(img)
    print(f"[*] update check: button='{btn_text}' at ({tap_x},{tap_y})", flush=True)
    tap_xy = (tap_x, tap_y) if tap_x is not None else None
    _save_update_check_shot(img, "opened", tap_xy)

    if btn_text is None or btn_text.lower() != "update":
        print("[*] update check: no update available", flush=True)
        return

    old_version = get_tower_version()
    print(f"[*] update check: tapping Update at ({tap_x},{tap_y}) — current version {old_version}", flush=True)
    subprocess.run(["adb", "shell", "input", "tap", str(tap_x), str(tap_y)],
                   capture_output=True, timeout=5)

    # Wait up to 5 minutes for the button to change from Update → Play/Open
    for i in range(60):
        time.sleep(5)
        img = bgr_to_pil(gem.screencap_raw())
        btn_text, tap_x, tap_y = _read_playstore_button(img)
        print(f"[*] update check: waiting for install ({i*5}s)… button='{btn_text}'", flush=True)
        if i % 6 == 0:  # ~every 30s, avoid flooding /backup with 60 near-identical shots
            _save_update_check_shot(img, f"installing_{i*5}s",
                                     (tap_x, tap_y) if tap_x is not None else None)
        if btn_text is not None and btn_text.lower() in ("play", "open"):
            new_version = get_tower_version()
            print(f"[*] update check: install complete — now version {new_version}", flush=True)
            _save_update_check_shot(img, "install_complete", (tap_x, tap_y))
            send_update_webhook(old_version, new_version, img)
            return

    print("[!] update check: timed out waiting for install", flush=True)
    _save_update_check_shot(img, "timed_out")


def wait_for_device(timeout=60):
    print("[*] Waiting for ADB device...", flush=True)
    for _ in range(timeout):
        r = subprocess.run(["adb", "devices"], capture_output=True, text=True)
        if "device\n" in r.stdout:
            print("[*] Device ready", flush=True)
            return
        time.sleep(1)
    raise RuntimeError("Timed out waiting for ADB device")


def detect_on_orbit(img_bgr, tower):
    """Return (cx, cy, score, radius) if a gem is on-orbit, else None."""
    if tower is None:
        return None
    # Shape detector only. The orbit-blob fallback was tapping magenta
    # particle clusters and burning every poll while the real gem sat.
    g = gem.detect_gem(img_bgr)
    if g is None:
        return None
    score, cx, cy, side = g
    if score < GEM_MIN_SCORE:
        return None
    if cy < GEM_SAFE_Y_MIN:
        print(f"[-] gem-shape at ({cx},{cy}) rejected — inside top-HUD safety band (y<{GEM_SAFE_Y_MIN:.0f})", flush=True)
        return None
    if cy >= GEM_SAFE_Y_MAX:
        print(f"[-] gem-shape at ({cx},{cy}) rejected — inside bottom-menu safety band (y>={GEM_SAFE_Y_MAX:.0f})", flush=True)
        return None
    dx, dy = cx - tower[0], cy - tower[1]
    radius = (dx * dx + dy * dy) ** 0.5
    # Gate on screen-fraction orbit band. Hough ring_r is clamped in
    # find_tower_center; real gems sit at ~0.18–0.28 of screen width.
    w = img_bgr.shape[1]
    r_min, r_max = w * 0.16, w * 0.30
    if not (r_min <= radius <= r_max):
        print(f"[-] gem-shape at ({cx},{cy}) rejected — r={radius:.0f} off-orbit (band={r_min:.0f}-{r_max:.0f})", flush=True)
        return None
    return cx, cy, score, radius


def try_gem(img_bgr, tower, lead_s=None):
    """Detect gem and return (adb_pred, cx, cy, score, radius), or None.

    Safety uses the gem's current position, not the led tap — a long lead
    into the bottom menu used to skip gems that were still on-orbit.
    `lead_s` should be measured screencap→now (+ small pad); falls back to
    GEM_TAP_LATENCY only when the caller has no timestamp.
    """
    det = detect_on_orbit(img_bgr, tower)
    if det is None:
        return None
    cx, cy, score, radius = det
    if cy < GEM_SAFE_Y_MIN:
        print(f"[-] gem at ({cx},{cy}) rejected — inside top-HUD safety band (y<{GEM_SAFE_Y_MIN:.0f})", flush=True)
        return None
    if cy >= GEM_SAFE_Y_MAX:
        print(f"[-] gem at ({cx},{cy}) rejected — inside bottom-menu safety band (y>={GEM_SAFE_Y_MAX:.0f})", flush=True)
        return None
    if lead_s is None:
        lead_s = GEM_TAP_LATENCY
    pred = gem.predict_tap((cx, cy), tower, lead_s, omega=_smoothed_omega)
    print(
        f"[+] gem at ({cx},{cy}) score={score:.2f} r={radius:.0f} "
        f"tower=({tower[0]},{tower[1]}) lead={lead_s:.2f}s → tap ({pred[0]},{pred[1]})",
        flush=True,
    )
    return pred, cx, cy, score, radius


def _gem_tap(x, y):
    """Short ADB dwell-swipe — matched the last confirmed floating-gem hit."""
    x, y = int(x), int(y)
    subprocess.run(
        ["adb", "shell", "input", "swipe", str(x), str(y), str(x), str(y), "80"],
        timeout=5,
    )
    return time.monotonic()


def _gem_tap_predicted(cx, cy, tower, lead_s):
    """Single dwell-swipe at the lead-predicted point."""
    pred = gem.predict_tap((cx, cy), tower, lead_s, omega=_smoothed_omega)
    px, py = pred
    if not (GEM_SAFE_Y_MIN <= py < GEM_SAFE_Y_MAX):
        if GEM_SAFE_Y_MIN <= cy < GEM_SAFE_Y_MAX:
            px, py = cx, cy
            pred = (cx, cy)
        else:
            return pred
    _gem_tap(px, py)
    return pred


def _get_tower(img_bgr):
    """Hough tower center with a short cache to keep gem polls fast."""
    global _cached_tower
    now = time.monotonic()
    if _cached_tower is not None:
        cx, cy, r, t0 = _cached_tower
        if now - t0 <= TOWER_CACHE_SECS:
            return (cx, cy, r)
    tower = gem.find_tower_center(img_bgr)
    if tower is not None:
        _cached_tower = (tower[0], tower[1], tower[2], now)
    return tower


def gem_tracking_loop(first_img_bgr, first_tower, first_det, loop_start):
    """
    Rapid tracking loop using the live H.264 stream for low-latency frames.
    Connects to STREAM_URL (WebSocket) only for the duration of this loop.

    Uses position-assisted detection (orbit-predicted search window + magenta
    centroid) rather than the full contour detector because H.264 compression
    fragments the gem outline, breaking contour-based scoring.

    Taps after first frame where we have a confirmed gem position and omega.
    Exits after 4 consecutive frames with no gem.
    """
    global _smoothed_omega, _last_gem_obs

    cx0, cy0, score0, r0 = first_det
    tower_cx, tower_cy, ring_r = first_tower
    prev_angle = math.atan2(cy0 - tower_cy, cx0 - tower_cx)
    prev_time = time.monotonic()
    prev_r = r0

    miss_streak = 0
    last_frame_ts = None
    last_tap_time = None
    loop_deadline = time.monotonic() + 30.0

    with gem.FrameStream(STREAM_URL, PHONE_W, PHONE_H) as fs:
        print(f"[~] gem tracking: stream connected", flush=True)
        deadline = time.monotonic() + 10.0
        while fs.latest() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        if fs.latest() is None:
            print("[!] gem tracking: no frames from stream after 10s — falling back to ADB", flush=True)
            return

        first_lock = False  # True after first successful gem detection
        last_tower_check = time.monotonic()
        next_tick = time.monotonic()
        last_new_frame = time.monotonic()

        while True:
            now_tick = time.monotonic()
            if now_tick < next_tick:
                time.sleep(next_tick - now_tick)
            next_tick += TRACK_INTERVAL
            if next_tick < time.monotonic():
                next_tick = time.monotonic() + TRACK_INTERVAL

            if time.monotonic() > loop_deadline:
                print("[~] gem tracking: 30s limit reached — exiting", flush=True)
                return

            frame = fs.latest()
            if frame is None:
                if time.monotonic() - last_new_frame > 2.0:
                    print("[!] gem tracking: no stream frames for 2s — exiting", flush=True)
                    return
                continue

            ts, img_bgr = frame
            if ts == last_frame_ts:
                if time.monotonic() - last_new_frame > 2.0:
                    print("[!] gem tracking: stream frozen for 2s — exiting", flush=True)
                    return
                continue
            last_frame_ts = ts
            last_new_frame = time.monotonic()

            # detect_gem_near has no shape filter — it'll happily latch onto any
            # magenta-ish UI (e.g. the Perks-selection modal's purple rows) if the
            # orbit ring disappears mid-track. Re-check the ring periodically and
            # bail rather than blind-tap for up to 30s more. Also refresh
            # tower_cx/tower_cy/ring_r from this reading rather than just checking
            # liveness — otherwise a bad first_tower reading (e.g. Hough grabbing an
            # oversized decorative background ring instead of the real orbit ring,
            # seen on boss-event screens with concentric spiral backgrounds) stays
            # in effect for the full 30s, letting its inflated ring_r pass off-orbit
            # detections (like a tap landing on the top HUD bar) as "on-orbit."
            now_mono = time.monotonic()
            if now_mono - last_tower_check >= 0.8:
                last_tower_check = now_mono
                fresh_tower = gem.find_tower_center(img_bgr)
                if fresh_tower is None:
                    print("[~] gem tracking: tower lost (menu/modal?) — aborting tracking", flush=True)
                    return
                tower_cx, tower_cy, ring_r = fresh_tower

            dt = ts - prev_time

            # Predict gem's current position along the orbit using smoothed omega.
            pred_angle = prev_angle + _smoothed_omega * dt
            pred_cx = int(tower_cx + prev_r * math.cos(pred_angle))
            pred_cy = int(tower_cy + prev_r * math.sin(pred_angle))

            # Detect via magenta centroid near predicted position — works on
            # H.264 frames where the contour is too fragmented for detect_gem.
            # Use a wider window before first lock-on to absorb startup timing
            # uncertainty (stream setup delay can shift the gem by 100-200px).
            # Search window as a fraction of frame width (130px / 250px at 1080 wide).
            fw = img_bgr.shape[1]
            search_r = int(fw * (130 / 1080 if first_lock else 250 / 1080))
            det = gem.detect_gem_near(img_bgr, (pred_cx, pred_cy), search_r=search_r)

            if det is None:
                miss_streak += 1
                print(f"[~] gem tracking: no gem ({miss_streak}/4) pred=({pred_cx},{pred_cy})", flush=True)
                if miss_streak >= 4:
                    return
                # Advance prediction so the next frame's window stays on-orbit.
                prev_angle = pred_angle
                prev_time = ts
                continue

            cx, cy, det_score = det
            radius = math.hypot(cx - tower_cx, cy - tower_cy)

            # Hard safety floor — independent of the ring-radius check below,
            # which can pass a top-HUD false positive through if ring_r is
            # large enough (this is exactly how the 2026-08-27 Modules/Perks-
            # menu incident happened: r=444 was inside ring_r). See
            # GEM_SAFE_Y_MIN definition for details.
            if cy < GEM_SAFE_Y_MIN:
                miss_streak += 1
                print(f"[~] gem tracking: detection ({cx},{cy}) inside top-HUD safety band "
                      f"(y<{GEM_SAFE_Y_MIN:.0f}) — ignoring ({miss_streak}/4)", flush=True)
                if miss_streak >= 4:
                    return
                prev_angle = pred_angle
                prev_time = ts
                continue

            # Bottom of the orbit sits near the menu band. An on-orbit lock
            # there is the real gem — keep the angle, just don't tap yet.
            if cy >= GEM_SAFE_Y_MAX:
                if abs(radius - r0) <= r0 * 0.15:
                    prev_angle = math.atan2(cy - tower_cy, cx - tower_cx)
                    prev_time = ts
                    prev_r = radius
                    first_lock = True
                    miss_streak = 0
                    continue
                miss_streak += 1
                print(f"[~] gem tracking: detection ({cx},{cy}) inside bottom-menu safety band "
                      f"(y>={GEM_SAFE_Y_MAX:.0f}) — ignoring ({miss_streak}/4)", flush=True)
                if miss_streak >= 4:
                    return
                prev_angle = pred_angle
                prev_time = ts
                continue

            # detect_gem_near has no shape filter, so a stray magenta-ish UI
            # element (e.g. the top "View Perks" bar) can get accepted as the
            # gem. Reject anything outside the orbit ring — real gem hits are
            # never seen past ring_r (empirically maxes out well under it).
            if not (PHONE_W * 0.05 <= radius <= ring_r):
                miss_streak += 1
                print(f"[~] gem tracking: off-orbit detection ({cx},{cy}) r={radius:.0f} "
                      f"outside ring_r={ring_r} — ignoring ({miss_streak}/4)", flush=True)
                if miss_streak >= 4:
                    return
                prev_angle = pred_angle
                prev_time = ts
                continue

            # Stay on the radius the shape detector locked. A centroid that
            # slides inward is still inside the tower ring; 15% of that radius
            # is enough wobble, and it scales with the frame.
            if abs(radius - r0) > r0 * 0.15:
                miss_streak += 1
                print(f"[~] gem tracking: radius {radius:.0f} left the orbit r0={r0:.0f} "
                      f"— ignoring ({miss_streak}/4)", flush=True)
                if miss_streak >= 4:
                    return
                prev_angle = pred_angle
                prev_time = ts
                continue

            miss_streak = 0
            first_lock = True
            angle = math.atan2(cy - tower_cy, cx - tower_cx)

            # Update omega from consecutive detections.
            if dt > 0.02:
                delta = (angle - prev_angle) % (2 * math.pi)
                if 0.01 < delta < math.pi:  # sane range: <180° per frame
                    measured = delta / dt
                    if (2 * math.pi / 30) <= measured <= (2 * math.pi / 4):
                        _smoothed_omega = 0.3 * measured + 0.7 * _smoothed_omega
                        _last_gem_obs = (angle, ts)
                        print(
                            f"[~] gem tracking: dt={dt:.3f}s Δ={math.degrees(delta):.1f}° "
                            f"→ period={2*math.pi/_smoothed_omega:.2f}s",
                            flush=True,
                        )

            prev_angle = angle
            prev_time = ts
            prev_r = radius

            # Skip tap if we fired one recently (wait ~80% of one orbit period to avoid
            # re-tapping before the previous tap has had time to register).
            orbit_period = 2 * math.pi / _smoothed_omega
            if last_tap_time is not None and (ts - last_tap_time) < orbit_period * 0.8:
                continue

            # Stream frame is fresh; ADB tap is quick. STREAM_LATENCY is the lead.
            tap_pos = gem.predict_tap((cx, cy), (tower_cx, tower_cy),
                                     STREAM_LATENCY, omega=_smoothed_omega)
            # Gem is still valid — the lead just hasn't cleared the menu yet.
            # Waiting is correct; counting these as misses aborted the track.
            if tap_pos[1] < GEM_SAFE_Y_MIN or tap_pos[1] >= GEM_SAFE_Y_MAX:
                continue
            elapsed = ts - loop_start
            # Gem count is only needed to score the tap, not to follow the orbit.
            img_pil = bgr_to_pil(img_bgr)
            count = read_gem_count(img_pil)
            print(
                f"[+] gem tracking tap: ({cx},{cy}) → ({tap_pos[0]},{tap_pos[1]}) "
                f"period={orbit_period:.2f}s count={count}",
                flush=True,
            )
            _gem_tap(*tap_pos)
            last_tap_time = time.monotonic()
            # Wait 2s for tap to land and any gem-collection animation to settle,
            # then read count_after from a stream frame.
            time.sleep(2.0)
            count_after = None
            for _ in range(4):  # up to ~2s more if first read fails
                frame2 = fs.latest()
                if frame2 is not None:
                    count_after = read_gem_count(bgr_to_pil(frame2[1]))
                    if count_after is not None:
                        break
                time.sleep(0.5)
            # Floating gem gives +2. Accept +1 or +2 only; larger jumps are
            # coincidental CLAIM rewards landing in the count-after window.
            delta = (count_after - count) if (count is not None and count_after is not None) else None
            success = delta in (1, 2)
            print(
                f"[{'hit' if success else 'miss'}] gem tracking: count {count}→{count_after}",
                flush=True,
            )
            log_gem_attempt(img_pil, (cx, cy), tap_pos, det_score, radius,
                            count, count_after, elapsed, success)
            if success:
                return
            # Miss: keep tracking and try again on the next orbit.


def read_gem_count(img_pil):
    """Read the gem count beside the diamond in the upper-left HUD. Returns int or None.

    The box and the gap that cuts off battlefield ink are fractions of the
    frame, calibrated on 1080×2400 (x 78–460, y 320–376, gap 14px). The
    diamond sits just left of the box; including it made Tesseract glue
    extra digits onto the count.
    """
    w, h = img_pil.size
    crop = img_pil.crop((
        int(w * 78 / 1080), int(h * 320 / 2400),
        int(w * 460 / 1080), int(h * 376 / 2400),
    )).convert("L")
    arr = np.where(np.array(crop) > 200, 255, 0).astype(np.uint8)
    cols = np.flatnonzero(arr.max(axis=0) > 0)
    if cols.size == 0:
        return None
    gap = max(2, int(w * 14 / 1080))
    splits = np.flatnonzero(np.diff(cols) > gap)
    start = int(cols[0])
    end = int(cols[splits[0]]) if splits.size else int(cols[-1])
    if end - start < max(4, int(w * 16 / 1080)):
        return None
    pad = max(1, int(w * 6 / 1080))
    digit = arr[:, max(0, start - pad):min(arr.shape[1], end + 1 + pad)]
    img = Image.fromarray(digit).resize((digit.shape[1] * 3, digit.shape[0] * 3), Image.LANCZOS)
    text = pytesseract.image_to_string(
        img,
        config="--psm 8 -c tessedit_char_whitelist=0123456789",
        timeout=OCR_TIMEOUT,
    )
    m = re.search(r"\d+", text)
    if not m:
        return None
    val = int(m.group())
    return val if 0 < val <= 999_999 else None


def log_gem_attempt(img_pil, detected, pred, score, radius,
                    count_before, count_after, elapsed_s, success):
    """Log every gem tap attempt (success or miss) with timing to /backup/gem_taps.log.
    On miss, also saves a screenshot to /backup/false_positives/."""
    if not BACKUP_DIR:
        return
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    result = "hit" if success else "miss"
    elapsed_str = f"{elapsed_s:.1f}" if elapsed_s is not None else "?"
    count_str = f"{count_before}→{count_after}" if (count_before is not None and count_after is not None) else "?"
    line = (f"{ts} {result} elapsed={elapsed_str}s "
            f"detected=({detected[0]},{detected[1]}) score={score:.2f} r={radius:.0f} "
            f"tap=({pred[0]},{pred[1]}) count={count_str}\n")
    log_path = Path("/backup") / "gem_taps.log"
    with open(log_path, "a") as f:
        f.write(line)
    _chown(log_path)
    if success:
        print(f"[+] gem hit! +{(count_after or 0)-(count_before or 0)} gems in {elapsed_str}s", flush=True)
    else:
        fp_dir = Path("/backup") / "false_positives"
        fp_dir.mkdir(exist_ok=True)
        _chown(fp_dir)
        img_path = fp_dir / f"{ts}_fp.png"
        ann = img_pil.copy()
        draw = ImageDraw.Draw(ann)
        # Green = tap target; cyan = detection (when they differ).
        for (px, py), color in ((pred, (0, 255, 0)), (detected, (0, 220, 255))):
            r = 50
            draw.line([(px - r, py), (px + r, py)], fill=color, width=2)
            draw.line([(px, py - r), (px, py + r)], fill=color, width=2)
            draw.ellipse([(px - r, py - r), (px + r, py + r)], outline=color, width=2)
        ann.save(str(img_path))
        _chown(img_path)
        print(f"[!] gem miss logged → {img_path.name}", flush=True)


def get_tower_version():
    """Return the installed Tower app's versionName (e.g. '28.3.2'), or None."""
    r = subprocess.run(["adb", "shell", "dumpsys", "package", TOWER_PACKAGE],
                       capture_output=True, text=True, timeout=5)
    m = re.search(r"versionName=(\S+)", r.stdout)
    return m.group(1) if m else None


def send_update_webhook(old_version, new_version, img_pil=None):
    if not UPDATE_WEBHOOK:
        return
    msg = f"The Tower updated: {old_version or '?'} → {new_version or '?'}"
    try:
        kwargs = dict(
            data={"content": msg, "avatar_url": UPDATE_WEBHOOK_AVATAR},
            timeout=10,
        )
        if img_pil is not None:
            buf = io.BytesIO()
            img_pil.save(buf, format="PNG")
            buf.seek(0)
            kwargs["files"] = {"file": ("screenshot.png", buf, "image/png")}
        requests.post(UPDATE_WEBHOOK, **kwargs)
    except Exception as e:
        print(f"[!] update webhook failed: {e}", flush=True)


def send_retry_webhook(img_pil):
    if not RETRY_WEBHOOK:
        return
    buf = io.BytesIO()
    img_pil.save(buf, format="PNG")
    buf.seek(0)
    msg = RETRY_WEBHOOK_MESSAGE.format(wait=RETRY_WAIT)
    try:
        resp = requests.post(
            RETRY_WEBHOOK,
            data={"content": msg, "avatar_url": RETRY_WEBHOOK_AVATAR},
            files={"file": ("screenshot.png", buf, "image/png")},
            timeout=10,
        )
        print(f"[*] retry webhook: OK {resp.status_code}", flush=True)
    except Exception as e:
        print(f"[!] webhook failed: {e}", flush=True)


DROIDCTRL_URL = "http://droidctrl:6080"
# Same optional token as the stream server. Unset means no header is sent.
_DROIDCTRL_TOKEN = os.environ.get("DROIDCTRL_TOKEN", "").strip()
_http = requests.Session()
if _DROIDCTRL_TOKEN:
    _http.headers["X-Droidctrl-Token"] = _DROIDCTRL_TOKEN


def _ws_header():
    if not _DROIDCTRL_TOKEN:
        return None
    return [f"X-Droidctrl-Token: {_DROIDCTRL_TOKEN}"]

ROUND_END_CLIP_SECONDS = float(os.environ.get("ROUND_END_CLIP_SECONDS", "30"))


def save_round_end_clip():
    """Best-effort: pull the last ROUND_END_CLIP_SECONDS from droidctrl's
    rolling clip buffer (GET /clip) and save it under /backup/round_end_videos/.
    Runs on a background thread — a slow remux/transfer shouldn't stall the
    main poll loop right when RETRY needs to be watched."""
    if not BACKUP_DIR:
        return
    try:
        r = _http.get(f"{DROIDCTRL_URL}/clip",
                          params={"seconds": ROUND_END_CLIP_SECONDS}, timeout=25)
    except Exception as e:
        print(f"[!] round-end clip: request failed: {e}", flush=True)
        return
    if r.status_code != 200:
        print(f"[!] round-end clip: droidctrl returned {r.status_code} — {r.text[:200]}", flush=True)
        return
    clip_dir = Path("/backup") / "round_end_videos"
    clip_dir.mkdir(exist_ok=True)
    _chown(clip_dir)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    clip_path = clip_dir / f"{ts}_round_end.mp4"
    clip_path.write_bytes(r.content)
    _chown(clip_path)
    print(f"[+] round-end clip saved → {clip_path.name} ({len(r.content)/1e6:.1f} MB)", flush=True)


def clip_buffer_keepalive():
    """Hold a persistent passive WebSocket connection to droidctrl so its
    screenrecord (and rolling clip buffer) stays alive continuously. Without
    this, droidctrl only streams while a client is attached — and the
    existing passive connection (gem.FrameStream) is intentionally
    short-lived, opened only during active gem-tracking bursts. That leaves
    the buffer empty most of the time, right when a round-end clip needs
    the preceding N seconds. This connection is deliberately dumb: it never
    decodes, just drains and discards bytes to keep the socket (and
    droidctrl's `clients` set) non-empty."""
    if not BACKUP_DIR:
        return
    import websocket
    while True:
        try:
            ws = websocket.create_connection(STREAM_URL, timeout=10, header=_ws_header())
            print("[~] clip buffer keepalive: connected", flush=True)
            ws.settimeout(30)
            while True:
                ws.recv()
        except Exception as e:
            print(f"[!] clip buffer keepalive: {e} — reconnecting in 5s", flush=True)
        finally:
            try:
                ws.close()
            except Exception:
                pass
        time.sleep(5)


_item_states = {
    "automator":      True,
    "gem_click":      True,
    "auto_nuke":      False,
    "claim_click":    True,
    "tower_focus":    True,
    "return_to_game": True,
    "backup":         True,
    "resume_round":   True,
    "save_game":      False,
    "check_update":   False,
    "restart_game":   False,
    "retry_wait":     float(RETRY_WAIT),
    "return_wait":    float(RETURN_WAIT),
}
_item_lock = threading.Lock()
_wakeup = threading.Event()  # set by poll thread on any state change; clears at top of main loop

ITEMS = [
    {"id": "automator",      "type": "toggle",  "desc": "Automator on/off",              "state": "true",             "preserve_state": "true",  "order": "0"},
    {"id": "tower_focus",    "type": "toggle",  "desc": "Require Tower in foreground",   "state": "true",             "preserve_state": "true",  "order": "10"},
    {"id": "resume_round",   "type": "toggle",  "desc": "Start/Resume round",     "state": "true",             "preserve_state": "true",  "order": "20"},
    {"id": "retry_wait",     "type": "numeric", "desc": "Autostart delay (s)",          "state": str(RETRY_WAIT),    "preserve_state": "true",  "order": "25"},
    {"id": "return_to_game", "type": "toggle",  "desc": "Return to game (from menus)",   "state": "true",             "preserve_state": "true",  "order": "30"},
    {"id": "return_wait",    "type": "numeric", "desc": "Return delay (s)",      "state": str(RETURN_WAIT),   "preserve_state": "true",  "order": "35"},
    {"id": "claim_click",    "type": "toggle",  "desc": "Ad Gem claiming",            "state": "true",             "preserve_state": "true",  "order": "40"},
    {"id": "gem_click",      "type": "toggle",  "desc": "Floating gem claiming",         "state": "true",             "preserve_state": "true",  "order": "50"},
    {"id": "auto_nuke",      "type": "toggle",  "desc": "Auto-Nuke (fire when ready)", "state": "false",            "preserve_state": "true",  "order": "55"},
    {"id": "backup",         "type": "toggle",  "desc": "playerInfo.dat backup",         "state": "true",             "preserve_state": "true",  "order": "60"},
    {"id": "save_game",      "type": "button",  "desc": "Save game",         "state": "false",                                         "order": "65"},
    {"id": "check_update",   "type": "button",  "desc": "Update",                        "state": "false",                                         "order": "67"},
    {"id": "restart_game",   "type": "button",  "desc": "Restart Tower (graceful)",      "state": "false",                                         "order": "70"},
]


def flag(name, default=True):
    with _item_lock:
        return bool(_item_states.get(name, default))


def val(name, default=None):
    with _item_lock:
        return _item_states.get(name, default)


def _set_item(item_id, state):
    try:
        _http.get(f"{DROIDCTRL_URL}/item/set",
                     params={"id": item_id, "state": state}, timeout=5)
    except Exception:
        pass
    with _item_lock:
        _item_states[item_id] = state
    print(f"[*] item {item_id} → {state}", flush=True)


def _register_items():
    for item in ITEMS:
        try:
            _http.get(f"{DROIDCTRL_URL}/item/register", params=item, timeout=5)
        except Exception:
            pass
    try:
        states = _http.get(f"{DROIDCTRL_URL}/item/states", timeout=5).json()
        with _item_lock:
            for key, val in states.items():
                if key in _item_states and _item_states[key] != val:
                    print(f"[*] item {key}: {_item_states[key]} → {val}", flush=True)
                _item_states[key] = val
        print(f"[*] Item states: {states}", flush=True)
    except Exception:
        pass


def _do_save():
    """Save Tower state and return to game: called from poll thread within ~1s of button press."""
    print("[*] save_game — saving and returning", flush=True)
    _set_item("save_game", "false")
    prev_focus = flag("tower_focus")
    if prev_focus:
        _set_item("tower_focus", "false")
    try:
        exit_tower()
        start_tower()
        subprocess.run(["python3", "/backup.py"], check=False)
    finally:
        if prev_focus:
            _set_item("tower_focus", "true")
    print("[*] save_game complete", flush=True)


def _do_restart():
    """Graceful Tower restart: called from the poll thread within ~1s of button press."""
    print("[*] restart_game — starting graceful restart", flush=True)
    _set_item("restart_game", "false")  # acknowledge before the long wait
    prev_focus = flag("tower_focus")
    if prev_focus:
        _set_item("tower_focus", "false")
    try:
        exit_tower()
        check_and_install_update()
        kill_tower()
        start_tower()
    finally:
        if prev_focus:
            _set_item("tower_focus", "true")
    print("[*] restart_game complete", flush=True)


def _do_check_update():
    """Manual Play Store update check: called from the poll thread within ~1s of button press."""
    print("[*] check_update — checking Play Store", flush=True)
    _set_item("check_update", "false")  # acknowledge before the long wait
    prev_focus = flag("tower_focus")
    if prev_focus:
        _set_item("tower_focus", "false")
    try:
        exit_tower()
        # No kill_tower() here: an installed update kills/replaces the process
        # on its own, and if no update was found the process is still alive,
        # so start_tower() just brings it back to the foreground (resume)
        # instead of forcing a full restart.
        check_and_install_update()
        start_tower()
    finally:
        if prev_focus:
            _set_item("tower_focus", "true")
    print("[*] check_update complete", flush=True)


def _heartbeat_items():
    """Runs on its own thread so a long-running button handler blocking
    _poll_items() (e.g. a multi-minute check_update) can't starve the
    heartbeat and trip droidctrl's item decay."""
    while True:
        try:
            _http.get(f"{DROIDCTRL_URL}/item/heartbeat", timeout=5)
        except Exception as e:
            print(f"[!] heartbeat: {e}", flush=True)
        time.sleep(1)


def _update_check_label():
    remaining_h = (UPDATE_TIMEOUT - (time.monotonic() - _last_update_check)) / 3600
    if remaining_h <= 0:
        return "Update (will check on next round end)"
    return f"Update ({remaining_h:.1f}h to next check)"


_pushed_update_label = None


def _push_update_label():
    """Re-registers check_update's desc with the current elapsed/interval
    hours if it changed since the last push. preserve_state keeps whatever
    state droidctrl currently has (e.g. a pending click) untouched."""
    global _pushed_update_label
    label = _update_check_label()
    if label == _pushed_update_label:
        return
    try:
        _http.get(f"{DROIDCTRL_URL}/item/register",
                     params={"id": "check_update", "type": "button", "desc": label,
                             "preserve_state": "true"}, timeout=5)
        _pushed_update_label = label
    except Exception:
        pass


def _poll_items():
    while True:
        try:
            _push_update_label()
            states = _http.get(f"{DROIDCTRL_URL}/item/states", timeout=5).json()
            changed = False
            with _item_lock:
                for key, new_val in states.items():
                    if key in _item_states and _item_states[key] != new_val:
                        print(f"[*] item {key}: {_item_states[key]} → {new_val}", flush=True)
                        changed = True
                    _item_states[key] = new_val
            if changed:
                _wakeup.set()
            if _item_states.get("save_game"):
                _do_save()
            if _item_states.get("check_update"):
                _do_check_update()
            if _item_states.get("restart_game"):
                _do_restart()
        except Exception as e:
            print(f"[!] poll: {e}", flush=True)
        time.sleep(1)


class _AutoNuke:
    def __init__(self):
        self.round_ended()

    def round_ended(self):
        self.attempted = False
        self.absent_frames = 0

    def poll(self, img_bgr):
        if not flag("auto_nuke", False):
            return
        button = gem.detect_nuke_button(img_bgr)
        if button is None:
            if self.attempted:
                self.absent_frames += 1
                if self.absent_frames >= 2:
                    self.attempted = False
            return
        self.absent_frames = 0
        if self.attempted or not button[1]:
            return

        # OCR and other actions may have run since the poll frame. Check
        # again so a menu opening or a manual Nuke doesn't leave a stale tap.
        current = gem.detect_nuke_button(gem.screencap_raw())
        if (current is None or not current[1] or not is_tower_focused()
                or not flag("automator") or not flag("auto_nuke", False)):
            return
        self.attempted = True
        pos = current[0]
        print(f"[+] Auto-Nuke: ready at {pos} — tapping", flush=True)
        tap(*pos)
        time.sleep(0.6)
        if gem.detect_nuke_button(gem.screencap_raw()) is None:
            print("[hit] Auto-Nuke: button disappeared", flush=True)
        else:
            print("[!] Auto-Nuke: button still visible — won't tap it again until it clears", flush=True)


def run():
    wait_for_device()
    _register_items()
    threading.Thread(target=_poll_items, daemon=True).start()
    threading.Thread(target=_heartbeat_items, daemon=True).start()
    threading.Thread(target=clip_buffer_keepalive, daemon=True).start()

    print(
        f"[*] Automator started — poll every {POLL_INTERVAL}s "
        f"(retry_wait={val("retry_wait", RETRY_WAIT):.0f}s, gem min_score={GEM_MIN_SCORE}, "
        f"latency={PIPELINE_LATENCY}s)",
        flush=True,
    )

    retry_time = 0.0
    # Discord "run ended" ping. Stays latched until a live round is back
    # (tower seen, and retry OCR actually ran and missed). One frame is not
    # enough: the death dialog's rounded border false-positives as a tower,
    # and a single missed "retry" read would re-arm and spam again.
    retry_alerted = False
    live_scans = 0
    round_end_clip_saved = False
    return_time = 0.0
    last_overlay_scan = 0.0
    battle_time = 0.0
    last_dat_mtime = 0
    auto_nuke = _AutoNuke()
    gem_first_seen = None
    last_gem_tap_time = None
    status_time = time.monotonic()
    tower_ticks = 0
    total_ticks = 0

    while True:
        _wakeup.clear()
        try:
            if not flag("automator"):
                _wakeup.wait(timeout=POLL_INTERVAL)
                continue

            if flag("tower_focus") and not is_tower_focused():
                start_tower()
                # A failed focus used to fall straight back into am start.
                time.sleep(2)
                continue

            img_bgr = gem.screencap_raw()
            t_cap = time.monotonic()
            tower = _get_tower(img_bgr)
            # Hough on cache miss still takes ~1–2s. Detecting on that stale
            # frame and capping lead at GEM_MAX_LEAD still lands far off the
            # gem — refresh so detect+tap only pay screencap+shape latency.
            if tower is not None and (time.monotonic() - t_cap) > 0.6:
                img_bgr = gem.screencap_raw()
                t_cap = time.monotonic()
            img_pil = bgr_to_pil(img_bgr)

            total_ticks += 1
            if tower is not None:
                tower_ticks += 1
            now = time.monotonic()
            if now - status_time >= 300:
                gem_ago = f"{(now - last_gem_tap_time) / 60:.1f}m ago" if last_gem_tap_time else "never"
                gem_count = read_gem_count(img_pil)
                count_str = f" | gems: {gem_count}" if gem_count is not None else ""
                update_age_d = (now - _last_update_check) / 86400
                update_str = f" | update check: {update_age_d:.1f}d/{UPDATE_TIMEOUT/86400:.0f}d"
                print(f"[~] tower found {tower_ticks}/{total_ticks} polls | last gem tap: {gem_ago}{count_str}{update_str}", flush=True)
                tower_ticks = 0
                total_ticks = 0
                status_time = now

            # Gem path runs before any OCR — tesseract was adding ~1s+ of
            # latency on top of Hough, so a fixed 0.35s lead always landed short.
            if tower is not None:
                lead = min(time.monotonic() - t_cap + GEM_TAP_LATENCY, GEM_MAX_LEAD)
                result = try_gem(img_bgr, tower, lead_s=lead)
                if result:
                    tap_pos, det_x, det_y, det_score, det_r = result
                    _update_omega(det_x, det_y, tower, time.monotonic())
                    if gem_first_seen is None:
                        gem_first_seen = time.monotonic()
                    if flag("gem_click"):
                        hit = False
                        pre_tap_pil = img_pil
                        # Tap FIRST — gem-count OCR before the tap was adding
                        # invisible latency on top of the logged lead.
                        lead = min(time.monotonic() - t_cap + GEM_TAP_LATENCY, GEM_MAX_LEAD)
                        tap_pos = _gem_tap_predicted(det_x, det_y, tower, lead)
                        print(f"[~] gem tapped lead={lead:.2f}s at {tap_pos}", flush=True)
                        time.sleep(0.9)
                        img_bgr = gem.screencap_raw()
                        t_cap = time.monotonic()
                        img_pil = bgr_to_pil(img_bgr)
                        count_before = read_gem_count(pre_tap_pil)
                        count_after = read_gem_count(img_pil)
                        delta = (count_after - count_before
                                 if count_before is not None and count_after is not None
                                 else None)
                        hit = delta in (1, 2)
                        print(
                            f"[{'hit' if hit else 'miss'}] gem initial tap: "
                            f"count {count_before}→{count_after}",
                            flush=True,
                        )
                        log_gem_attempt(
                            pre_tap_pil if not hit else img_pil,
                            (det_x, det_y), tap_pos, det_score, det_r,
                            count_before, count_after,
                            time.monotonic() - gem_first_seen, hit,
                        )
                        if not hit:
                            # Claim can appear while we retry gems — don't let
                            # a stuck floating-gem miss starve the +6 button.
                            claim_pos = ocr_find_in_region(img_pil, "claim", y0_frac=0.5, x1_frac=0.5)
                            if claim_pos and flag("claim_click"):
                                cb = read_gem_count(img_pil)
                                tap(*claim_pos)
                                time.sleep(1)
                                ca = read_gem_count(bgr_to_pil(gem.screencap_raw()))
                                delta = (f"+{ca - cb}" if (cb is not None and ca is not None) else "?")
                                print(f"[+] 'claim' at {claim_pos} — tapping during gem retry ({cb}→{ca}, {delta})", flush=True)
                                img_bgr = gem.screencap_raw()
                                t_cap = time.monotonic()
                                img_pil = bgr_to_pil(img_bgr)
                            for attempt in range(5):
                                time.sleep(0.35)
                                img_bgr = gem.screencap_raw()
                                t_cap = time.monotonic()
                                img_pil = bgr_to_pil(img_bgr)
                                fresh_tower = _get_tower(img_bgr) or tower
                                lead = min(time.monotonic() - t_cap + GEM_TAP_LATENCY, GEM_MAX_LEAD)
                                retry = try_gem(img_bgr, fresh_tower, lead_s=lead)
                                if not retry:
                                    print(f"[~] gem ADB retry {attempt+1}/5: no gem", flush=True)
                                    continue
                                r_pred, rx, ry, rscore, rr = retry
                                pre_tap_pil = img_pil
                                lead = min(time.monotonic() - t_cap + GEM_TAP_LATENCY, GEM_MAX_LEAD)
                                print(f"[~] gem ADB retry {attempt+1}/5 tap lead={lead:.2f}s", flush=True)
                                r_pred = _gem_tap_predicted(rx, ry, fresh_tower, lead)
                                time.sleep(0.9)
                                img_bgr = gem.screencap_raw()
                                t_cap = time.monotonic()
                                img_pil = bgr_to_pil(img_bgr)
                                count_before = read_gem_count(pre_tap_pil)
                                count_after = read_gem_count(img_pil)
                                delta = (count_after - count_before
                                         if count_before is not None and count_after is not None
                                         else None)
                                ok = delta in (1, 2)
                                print(
                                    f"[{'hit' if ok else 'miss'}] gem ADB retry: "
                                    f"count {count_before}→{count_after}",
                                    flush=True,
                                )
                                log_gem_attempt(
                                    pre_tap_pil if not ok else img_pil,
                                    (rx, ry), r_pred, rscore, rr,
                                    count_before, count_after,
                                    time.monotonic() - gem_first_seen, ok,
                                )
                                if ok:
                                    hit = True
                                    break
                        gem_first_seen = None
                        last_gem_tap_time = time.monotonic()
                    else:
                        print(f"[.] gem_click off — would track gem at ({det_x},{det_y})", flush=True)
                        _wakeup.wait(timeout=max(0, POLL_INTERVAL - 1))
                        continue
                else:
                    gem_first_seen = None
            else:
                print("[-] No tower center found", flush=True)

            # "OFFLINE" dialog can appear over any screen (in-game or menu).
            # Checked after the gem path so tesseract doesn't delay taps.
            offline_pos = ocr_find_in_region(img_pil, "offline", y0_frac=0.25, y1_frac=0.5)
            if offline_pos:
                ok_pos = ocr_find_in_region(img_pil, "ok", y0_frac=0.4, y1_frac=0.6)
                if ok_pos:
                    print(f"[+] 'OFFLINE' dialog — tapping OK at {ok_pos}", flush=True)
                    tap(*ok_pos)
                else:
                    print("[-] 'OFFLINE' dialog found but OK button not located", flush=True)
                _wakeup.wait(timeout=POLL_INTERVAL)
                continue

            if tower is None:
                resume_pos = ocr_find_in_region(img_pil, "resume", x0_frac=0.5, y0_frac=0.5) if flag("resume_round") else None
                if resume_pos:
                    print(f"[+] 'Welcome Back' dialog — tapping Resume at {resume_pos}", flush=True)
                    tap(*resume_pos)
                    _wakeup.wait(timeout=POLL_INTERVAL)
                    continue

            # CLAIM shows up both in-game and on menus, so it's checked
            # regardless of tower detection (unlike the gem, which only
            # exists while a tower is on screen).
            claim_pos = ocr_find_in_region(img_pil, "claim", y0_frac=0.5, x1_frac=0.5)
            if claim_pos:
                if flag("claim_click"):
                    count_before = read_gem_count(img_pil)
                    tap(*claim_pos)
                    time.sleep(1)
                    count_after = read_gem_count(bgr_to_pil(gem.screencap_raw()))
                    delta = (f"+{count_after - count_before}" if (count_before is not None and count_after is not None) else "?")
                    print(f"[+] 'claim' at {claim_pos} — tapping ({count_before}→{count_after}, {delta})", flush=True)
                else:
                    print(f"[.] claim_click off — would tap {claim_pos}", flush=True)
                _wakeup.wait(timeout=max(0, POLL_INTERVAL - 1))
                continue

            # Main-menu "BATTLE" button runs regardless of tower detection too —
            # circular main-menu UI elements (logo, icons) can trigger a
            # false-positive tower ring detection, so this can't be gated
            # behind "tower is None".
            battle_pos = ocr_find_in_region(img_pil, "battle", y0_frac=0.6) if flag("resume_round") else None
            if battle_pos:
                now = time.monotonic()
                if battle_time == 0.0:
                    battle_time = now
                    print(f"[+] 'BATTLE' button found at {battle_pos} — waiting {val('retry_wait', RETRY_WAIT):.0f}s before tapping", flush=True)
                elif now - battle_time >= val("retry_wait", RETRY_WAIT):
                    print(f"[+] 'BATTLE' button at {battle_pos} — tapping after {now - battle_time:.0f}s", flush=True)
                    tap(*battle_pos)
                    battle_time = 0.0
                else:
                    print(f"[-] 'BATTLE' button found — waiting ({now - battle_time:.0f}/{val('retry_wait', RETRY_WAIT):.0f}s)", flush=True)
                _wakeup.wait(timeout=POLL_INTERVAL)
                continue
            elif battle_time != 0.0:
                battle_time = 0.0

            # Return/retry stay cropped (center band / lower 40%) instead of a
            # full-frame OCR. A real tower slows the scan down; skipping a scan
            # must not look like "overlay gone". Retry is never dropped entirely
            # while a tower is detected — Hough false-positives on the death dialog.
            scan_overlays = tower is None or (now - last_overlay_scan) >= OVERLAY_SCAN_GAP
            if scan_overlays:
                last_overlay_scan = now

            # Return-to-game check runs regardless of tower detection (overlay
            # can appear even when a false-positive tower is detected).
            # Lab/Cards/etc. put "Tap To Return To Game" on a bottom bar
            # (y≈0.95); the old 0.30–0.70 crop never saw it.
            return_pos = None
            if flag("return_to_game") and scan_overlays:
                return_pos = ocr_find_in_region(
                    img_pil, "return", y0_frac=0.30, y1_frac=1.0,
                )
            if return_pos:
                now = time.monotonic()
                if return_time == 0.0:
                    return_time = now
                    print(f"[+] 'return to game' overlay — waiting {val('return_wait', RETURN_WAIT):.0f}s before tapping", flush=True)
                elif now - return_time >= val("return_wait", RETURN_WAIT):
                    print(f"[+] 'return to game' still present after {now - return_time:.0f}s — tapping", flush=True)
                    tap(*return_pos)
                    return_time = 0.0
                else:
                    print(f"[-] 'return to game' overlay ({now - return_time:.0f}/{val('return_wait', RETURN_WAIT):.0f}s)", flush=True)
                _wakeup.wait(timeout=POLL_INTERVAL)
                continue

            if scan_overlays and return_time != 0.0:
                print("[-] 'return to game' gone — resuming normal play", flush=True)
                return_time = 0.0

            # RETRY runs regardless of tower detection too — Hough circle
            # detection can false-positive a "ring" on the GAME STATS dialog's
            # rounded border (observed: fit a full circle to the box outline,
            # brightness cleared the ring threshold), which would otherwise
            # make the retry screen permanently invisible to this check.
            if not scan_overlays:
                retry_pos = None
            else:
                retry_pos = ocr_find_in_region(img_pil, "retry", y0_frac=0.60, y1_frac=1.0)
            if retry_pos:
                auto_nuke.round_ended()
                live_scans = 0
                if not round_end_clip_saved:
                    round_end_clip_saved = True
                    threading.Thread(target=save_round_end_clip, daemon=True).start()
                auto_retry = flag("resume_round")
                if not RETRY_WEBHOOK:
                    if auto_retry:
                        print(f"[+] 'retry' at {retry_pos} — tapping", flush=True)
                        tap(*retry_pos)
                    else:
                        print(f"[-] 'retry' found — auto-resume off, waiting for manual input", flush=True)
                else:
                    now = time.monotonic()
                    if retry_time == 0.0:
                        if not retry_alerted:
                            send_retry_webhook(img_pil)
                            retry_alerted = True
                        if not auto_retry:
                            print(f"[-] 'retry' found — auto-resume off, waiting for manual input", flush=True)
                        elif val("retry_wait", RETRY_WAIT) == 0:
                            print(f"[+] 'retry' at {retry_pos} — tapping immediately", flush=True)
                            tap(*retry_pos)
                        else:
                            retry_time = now
                            print(
                                f"[+] 'retry' found at {retry_pos} — waiting {val("retry_wait", RETRY_WAIT):.0f}s before clicking",
                                flush=True,
                            )
                    elif auto_retry and now - retry_time >= val("retry_wait", RETRY_WAIT):
                        if now - _last_update_check >= UPDATE_TIMEOUT:
                            days = (now - _last_update_check) / 86400
                            print(f"[*] update timer: {days:.1f}d elapsed — checking Play Store before new round", flush=True)
                            check_and_install_update()
                            kill_tower()
                            start_tower()
                            retry_time = 0.0
                        else:
                            print(f"[+] 'retry' at {retry_pos} — tapping after {now - retry_time:.0f}s", flush=True)
                            tap(*retry_pos)
                            retry_time = 0.0
                    else:
                        print(
                            f"[-] 'retry' found — {'waiting' if auto_retry else 'auto-resume off'} ({now - retry_time:.0f}/{val("retry_wait", RETRY_WAIT):.0f}s)",
                            flush=True,
                        )
            elif scan_overlays:
                round_end_clip_saved = False
                if tower is not None:
                    live_scans += 1
                    if retry_alerted and live_scans >= 2:
                        retry_alerted = False
                        print("[*] live round — retry alert armed for the next run end", flush=True)
                else:
                    live_scans = 0
                if retry_time != 0.0:
                    print("[-] retry screen gone — resetting timer", flush=True)
                    retry_time = 0.0
                elif tower is None:
                    print("[-] No tower — menu mode, no retry found", flush=True)

            # The upgrade panel moves the tower up and can defeat Hough;
            # the distinctive bright Nuke button is the in-round cue here.
            if not retry_pos:
                auto_nuke.poll(img_bgr)

            if BACKUP_DIR and flag("backup"):
                r = subprocess.run(
                    ["adb", "shell", "stat", "-c", "%Y", PLAYERINFO_SRC],
                    capture_output=True, text=True, timeout=5,
                )
                if r.returncode == 0:
                    mtime = int(r.stdout.strip())
                    if mtime > last_dat_mtime:
                        last_dat_mtime = mtime
                        subprocess.run(["python3", "/backup.py"], check=False)

        except Exception as e:
            print(f"[!] {e}", flush=True)

        _wakeup.wait(timeout=POLL_INTERVAL)


if __name__ == "__main__":
    run()
