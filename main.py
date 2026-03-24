import cv2
import csv
import os
from datetime import datetime
from collections import defaultdict
from ultralytics import YOLO

# ─── CONFIG ───────────────────────────────────────────────────────────────────
VIDEO_PATH      = "test.mp4"      # change to 0 for webcam

LOITER_SECONDS  = 2
MOVE_THRESHOLD  = 5

PERSON_CONF_THRESHOLD  = 0.35
MIN_BOX_AREA_RATIO     = 0.0015
MIN_ASPECT_RATIO       = 0.15
MAX_ASPECT_RATIO       = 1.20
MIN_MOVEMENT_FOR_ALERT = 30
STATIC_SUPPRESS_SECONDS = 4

CROWD_THRESHOLD = 7
ZONE_COLS       = 3
ZONE_ROWS       = 3

SPEED_THRESHOLD = 4
SPEED_FRAMES    = 2

DARK_PIXEL_THRESHOLD  = 60
DARK_RATIO_THRESHOLD  = 0.55

DEBUG_MODE      = True
CSV_FILE        = "alerts.csv"
FPS_ASSUMED     = 30
# ──────────────────────────────────────────────────────────────────────────────

model = YOLO("yolov8n.pt")

person_state = defaultdict(lambda: {
    "center":        None,
    "anchor":        None,
    "still_frames":  0,
    "fast_frames":   0,
    "static_frames": 0,
    "speed":         0,
    "moved_enough":  False,
    "alerted":       False,
    "ever_alerted":  False,
    "dark_frames":   0,
})

prev_boxes   = {}
next_id      = 0
frame_num    = 0
total_alerts = 0


def assign_ids(centers, prev, threshold=70):
    global next_id
    new_prev, used_old, result = {}, set(), {}
    for cx, cy in centers:
        best_id, best_dist = None, threshold
        for pid, (px, py) in prev.items():
            if pid in used_old:
                continue
            d = ((cx-px)**2 + (cy-py)**2)**0.5
            if d < best_dist:
                best_dist, best_id = d, pid
        if best_id is None:
            best_id = next_id
            next_id += 1
        used_old.add(best_id)
        new_prev[best_id] = (cx, cy)
        result[(cx, cy)] = best_id
    return result, new_prev


def get_zone(cx, cy, fw, fh):
    col = min(int(cx / fw * ZONE_COLS), ZONE_COLS - 1)
    row = min(int(cy / fh * ZONE_ROWS), ZONE_ROWS - 1)
    return col, row


def is_wearing_dark(frame, x1, y1, x2, y2):
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, frame.shape[1]), min(y2, frame.shape[0])
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    gray        = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    dark_pixels = (gray < DARK_PIXEL_THRESHOLD).sum()
    ratio       = dark_pixels / gray.size
    return ratio > DARK_RATIO_THRESHOLD


def log_alert(alert_type, pid, person_count, zone=None):
    global total_alerts
    total_alerts += 1
    exists = os.path.isfile(CSV_FILE)
    with open(CSV_FILE, "a", newline="") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(["timestamp", "alert_type", "person_id",
                        "person_count", "zone"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    alert_type, pid, person_count,
                    zone if zone else "N/A"])
    print(f"  !! ALERT [{alert_type}] person #{pid}  "
          f"zone={zone}  total_alerts={total_alerts}  "
          f"at {datetime.now().strftime('%H:%M:%S')}")


def draw_label(frame, text, x, y, color):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    y = max(y, th + 8)
    cv2.rectangle(frame, (x, y-th-6), (x+tw+6, y+2), color, -1)
    cv2.putText(frame, text, (x+3, y-2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


def draw_alert_flash(frame, fw, fh, text):
    cv2.rectangle(frame, (0, 0), (fw, fh), (0, 0, 255), 6)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 2)
    cx = (fw - tw) // 2
    cv2.rectangle(frame, (cx-10, fh//2-th-16),
                  (cx+tw+10, fh//2+10), (0, 0, 0), -1)
    cv2.putText(frame, text, (cx, fh//2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 2)


def draw_suspicious_box(frame, x1, y1, x2, y2):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), -1)
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)


# ─── MAIN LOOP ────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"ERROR: Cannot open '{VIDEO_PATH}'")
    exit()

frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps     = cap.get(cv2.CAP_PROP_FPS) or FPS_ASSUMED
loiter_frames = int(fps * LOITER_SECONDS)

print(f"Video       : {frame_w}x{frame_h} @ {fps:.1f}fps")
print(f"Fast move   : speed > {SPEED_THRESHOLD}px for {SPEED_FRAMES} frames")
print(f"Crowd       : {CROWD_THRESHOLD}+ people in same zone")
print(f"Dark cloth  : >{int(DARK_RATIO_THRESHOLD*100)}% dark pixels in box")
print(f"Person conf : >= {PERSON_CONF_THRESHOLD:.2f}")
print(f"Min box area: >= {MIN_BOX_AREA_RATIO:.3%} of frame")
print(f"Aspect ratio: {MIN_ASPECT_RATIO:.2f} to {MAX_ASPECT_RATIO:.2f} (w/h)")
print(f"Static skip : {STATIC_SUPPRESS_SECONDS}s without meaningful movement")
print(f"Debug mode  : {DEBUG_MODE}  (press D to toggle)")
print("Loitering   : DISABLED")
print("Press Q to quit\n")

flash_frames = 0
static_suppress_frames = int(fps * STATIC_SUPPRESS_SECONDS)
min_box_area = frame_w * frame_h * MIN_BOX_AREA_RATIO

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_num += 1

    results = model(frame, classes=[0], verbose=False)[0]
    raw_boxes = results.boxes.xyxy.cpu().numpy()
    raw_confs = results.boxes.conf.cpu().numpy()

    detections = []
    rejected_conf = 0
    rejected_area = 0
    rejected_aspect = 0
    for i, box in enumerate(raw_boxes):
        x1, y1, x2, y2 = map(int, box)
        conf = float(raw_confs[i])
        w = max(x2 - x1, 1)
        h = max(y2 - y1, 1)
        area = w * h
        aspect = w / h

        if conf < PERSON_CONF_THRESHOLD:
            rejected_conf += 1
            continue
        if area < min_box_area:
            rejected_area += 1
            continue
        if aspect < MIN_ASPECT_RATIO or aspect > MAX_ASPECT_RATIO:
            rejected_aspect += 1
            continue

        cx = int((x1 + x2) // 2)
        cy = int((y1 + y2) // 2)
        detections.append((x1, y1, x2, y2, conf, cx, cy))

    centers = [(d[5], d[6]) for d in detections]

    id_map, prev_boxes = assign_ids(centers, prev_boxes)

    zone_count = defaultdict(int)
    for cx, cy in centers:
        zone_count[get_zone(cx, cy, frame_w, frame_h)] += 1

    total_persons    = len(centers)
    alert_this_frame = set()
    alert_labels     = []

    for i, det in enumerate(detections):
        x1, y1, x2, y2, conf, cx, cy = det
        pid     = id_map.get((cx, cy), -1)
        state   = person_state[pid]
        zone    = get_zone(cx, cy, frame_w, frame_h)

        # ── Speed calc ─────────────────────────────────────────────────────
        speed = 0
        if state["center"] is not None:
            px, py = state["center"]
            speed  = ((cx-px)**2 + (cy-py)**2)**0.5

            if speed < MOVE_THRESHOLD:
                state["still_frames"] += 1
                state["fast_frames"]   = 0
                state["static_frames"] += 1
            else:
                state["still_frames"]  = 0
                state["static_frames"] = 0
                if speed >= SPEED_THRESHOLD:
                    state["fast_frames"] += 1
                else:
                    state["fast_frames"] = 0
        else:
            state["static_frames"] = 0

        if state["anchor"] is None:
            state["anchor"] = (cx, cy)

        ax, ay = state["anchor"]
        displacement = ((cx-ax)**2 + (cy-ay)**2)**0.5
        if displacement >= MIN_MOVEMENT_FOR_ALERT:
            state["moved_enough"] = True
            state["anchor"] = (cx, cy)

        state["center"] = (cx, cy)
        state["speed"]  = speed

        # ── Dark clothing check ────────────────────────────────────────────
        dark = is_wearing_dark(frame, x1, y1, x2, y2)
        if dark:
            state["dark_frames"] += 1
        else:
            state["dark_frames"] = max(state["dark_frames"] - 1, 0)

        is_dark_confirmed = state["dark_frames"] >= 5
        is_static_object = (
            state["static_frames"] >= static_suppress_frames
            and not state["moved_enough"]
        )

        # ── Rules ──────────────────────────────────────────────────────────
        alert_type = None

        # Rule 1: Loitering — DISABLED for robbery video
        # if state["still_frames"] >= loiter_frames:
        #     alert_type = "LOITERING"
        #     state["still_frames"] = 0

        # Rule 2: Crowd
        if zone_count[zone] >= CROWD_THRESHOLD:
            alert_type = "CROWD"

        # Rule 3: Fast move
        elif state["fast_frames"] >= SPEED_FRAMES:
            alert_type = "FAST MOVE"
            state["fast_frames"] = 0

        # Rule 4: Dark clothing + moving
        elif is_dark_confirmed and state["moved_enough"]:
            alert_type = "suspicious"

        # Rule 5: Dark clothing + fast move (strongest signal)
        if is_dark_confirmed and state["fast_frames"] >= SPEED_FRAMES:
            alert_type = "DARK + FAST MOVE"
            state["fast_frames"] = 0

        if is_static_object:
            alert_type = None

        # ── Draw ───────────────────────────────────────────────────────────
        if alert_type:
            draw_suspicious_box(frame, x1, y1, x2, y2)
            draw_label(frame, f"!! {alert_type} #{pid}", x1, y1, (0, 0, 255))

            if not state["alerted"]:
                log_alert(alert_type, pid, total_persons, zone)
                state["alerted"]      = True
                state["ever_alerted"] = True
                flash_frames          = 15

            alert_this_frame.add(pid)
            alert_labels.append(alert_type)

        else:
            state["alerted"] = False

            if state["ever_alerted"]:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 140, 255), 2)
                draw_label(frame, f"! WATCH #{pid}", x1, y1, (0, 140, 255))
            elif is_dark_confirmed:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 2)
                draw_label(frame, f"? DARK #{pid}", x1, y1, (0, 180, 220))
            elif is_static_object:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (130, 130, 130), 1)
                draw_label(frame, f"STATIC #{pid}", x1, y1, (80, 80, 80))
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 80), 2)
                draw_label(frame, f"#{pid}", x1, y1, (0, 200, 80))

        # ── Debug text ─────────────────────────────────────────────────────
        if DEBUG_MODE:
            dark_pct = ""
            x1c = max(x1, 0)
            y1c = max(y1, 0)
            x2c = min(x2, frame_w)
            y2c = min(y2, frame_h)
            crop = frame[y1c:y2c, x1c:x2c]
            if crop.size > 0:
                gray     = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                ratio    = (gray < DARK_PIXEL_THRESHOLD).sum() / gray.size
                dark_pct = f" dk:{ratio:.0%}"
            dbg = (f"spd:{speed:.0f} "
                   f"st:{state['still_frames']} "
                   f"ft:{state['fast_frames']}"
                     f" mv:{'Y' if state['moved_enough'] else 'N'}"
                     f" cf:{conf:.2f}"
                   f"{dark_pct}")
            cv2.putText(frame, dbg, (x1, min(y2+14, frame_h-4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1)

    # ── Screen flash ───────────────────────────────────────────────────────
    if flash_frames > 0:
        top_alert = alert_labels[0] if alert_labels else "SUSPICIOUS ACTIVITY"
        draw_alert_flash(frame, frame_w, frame_h,
                         f"ALERT: {top_alert} DETECTED")
        flash_frames -= 1

    # ── HUD ────────────────────────────────────────────────────────────────
    alerts_now = len(alert_this_frame)
    hud_bg     = (0, 0, 140) if alerts_now > 0 else (30, 30, 30)
    cv2.rectangle(frame, (0, 0), (frame_w, 28), hud_bg, -1)
    hud = (f"People:{total_persons}  "
           f"ALERTS NOW:{alerts_now}  "
           f"TOTAL:{total_alerts}  "
           f"Frame:{frame_num}  "
           f"D=debug  Q=quit")
    cv2.putText(frame, hud, (6, 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

    if DEBUG_MODE:
        filt = (f"Raw:{len(raw_boxes)} Keep:{len(detections)} "
                f"rejC:{rejected_conf} rejA:{rejected_area} "
                f"rejR:{rejected_aspect}")
        cv2.putText(frame, filt, (6, min(44, frame_h - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 180), 1)

    cv2.imshow("Smart Surveillance", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("d"):
        DEBUG_MODE = not DEBUG_MODE
        print(f"Debug mode: {DEBUG_MODE}")

cap.release()
cv2.destroyAllWindows()
print(f"\nDone. Total alerts: {total_alerts}")
print(f"Alerts saved to '{CSV_FILE}'")