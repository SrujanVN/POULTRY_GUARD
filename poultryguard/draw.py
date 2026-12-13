"""Frame annotation / overlays."""
from __future__ import annotations
import cv2

GREEN = (0, 200, 0)
AMBER = (0, 165, 255)
RED = (0, 0, 255)
WHITE = (255, 255, 255)
GREY = (120, 120, 120)

STATE_COLOR = {
    "normal": GREEN,
    "abnormal": AMBER,
    "suspected": RED,
    "reported": RED,
}


def draw_zone_grid(frame, zonemap):
    xs, ys = zonemap.grid_lines()
    h, w = frame.shape[:2]
    for x in xs:
        cv2.line(frame, (x, 0), (x, h), GREY, 1)
    for y in ys:
        cv2.line(frame, (0, y), (w, y), GREY, 1)
    return frame


def draw_bird(frame, box, track_id, state, posture=None, score=None, activity=None):
    x1, y1, x2, y2 = [int(v) for v in box]
    color = STATE_COLOR.get(state, GREEN)
    thick = 3 if state in ("suspected", "reported") else 1
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
    if state in ("suspected", "reported", "abnormal"):
        label = f"#{track_id} {state}"
        if posture:
            label += f" {posture}"
        if score is not None:
            label += f" {score:.2f}"
        if activity:
            label += f" [{activity}]"
        cv2.putText(frame, label, (x1, max(12, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
    elif activity:
        cv2.putText(frame, f"#{track_id} {activity}", (x1, max(12, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    return frame


def draw_activity_label(frame, box, text, top_reserved=0, occupied=None,
                        avoid_overlap=False):
    """Draw a compact activity tag outside the summary banner when possible."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    scale = max(0.30, min(0.42, w / 1000.0))
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    label_w, label_h = text_w + 5, text_h + baseline + 3
    occupied = occupied if occupied is not None else []
    x_candidates = [x1, x2 - label_w, x1 - label_w, x2 + 2]
    y_candidates = [y1 - 2, y1 + text_h + 4, y2 - baseline - 2, y2 + text_h + 4]
    placed = None
    for y_base in y_candidates:
        top = y_base - text_h - 2
        bottom = y_base + baseline
        if top < top_reserved or bottom >= h:
            continue
        for candidate_x in x_candidates:
            left = min(max(0, candidate_x), max(0, w - label_w))
            right = left + label_w
            rect = (left, top, right, bottom)
            if not any(not (right <= ox1 or left >= ox2 or bottom <= oy1 or top >= oy2)
                       for ox1, oy1, ox2, oy2 in occupied):
                placed = (left, y_base, rect)
                break
        if placed:
            break
    if placed is None and avoid_overlap:
        # Still-image detections can be tightly packed. Search the visible
        # image area for the nearest unused tag slot instead of drawing over
        # another bird's label.
        max_x = max(0, w - label_w)
        min_base = top_reserved + text_h + 2
        max_base = h - baseline - 1
        xs = list(range(0, max_x + 1, max(4, label_w // 2)))
        ys = list(range(min_base, max_base + 1, max(4, label_h)))
        xs.sort(key=lambda candidate: abs(candidate - x1))
        ys.sort(key=lambda candidate: abs(candidate - (y1 - 2)))
        for y_base in ys:
            top = y_base - text_h - 2
            bottom = y_base + baseline
            for left in xs:
                right = left + label_w
                rect = (left, top, right, bottom)
                if not any(not (right <= ox1 or left >= ox2 or bottom <= oy1 or top >= oy2)
                           for ox1, oy1, ox2, oy2 in occupied):
                    placed = (left, y_base, rect)
                    break
            if placed:
                break
    if placed is None:
        # Last resort: keep the tag visible, even when an unusually dense frame
        # leaves no collision-free placement near the detection box.
        y_base = min(max(top_reserved + text_h + 3, y1 + text_h + 4), h - baseline - 1)
        x = min(max(0, x1), max(0, w - label_w))
        rect = (x, y_base - text_h - 2, x + label_w, y_base + baseline)
        placed = (x, y_base, rect)
    x, text_y, rect = placed
    occupied.append(rect)
    cv2.rectangle(frame, (rect[0], rect[1]), (rect[2], rect[3]), (20, 20, 20), -1)
    cv2.putText(frame, text, (x + 2, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, WHITE, thickness, cv2.LINE_AA)
    return frame


def draw_counter(frame, count, dead=0, extra=""):
    h, w = frame.shape[:2]
    details = []
    if dead:
        details.append(f"SUSPECTED: {dead}")
    if extra:
        details.append(extra)
    bar_h = 58 if details else 38
    cv2.rectangle(frame, (0, 0), (w, bar_h), (20, 20, 20), -1)
    count_scale = max(0.42, min(0.8, w / 850.0))
    cv2.putText(frame, f"CHICKEN COUNT: {count}", (10, min(25, h - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, count_scale, (0, 255, 255), 2, cv2.LINE_AA)
    if details and h > 34:
        detail_scale = max(0.32, min(0.58, w / 1000.0))
        cv2.putText(frame, " | ".join(details), (10, min(50, h - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, detail_scale,
                    RED if dead else WHITE, 1, cv2.LINE_AA)
    return frame


def banner(frame, text, color=RED):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 34), (w, h), color, -1)
    cv2.putText(frame, text, (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2, cv2.LINE_AA)
    return frame
