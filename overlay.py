"""OpenCV drawing helpers - landmarks, skeleton, angle labels, HUD. SRS F-07."""

import cv2
import numpy as np


def _to_pixel(lm, w: int, h: int):
    return int(lm.x * w), int(lm.y * h)


def draw_landmarks(frame, landmarks, connections, cfg, violated_indices=None) -> None:
    """Draw skeleton edges + landmark dots. Violated joints rendered red."""
    if landmarks is None:
        return
    h, w = frame.shape[:2]
    ui = cfg["ui"]
    vis = cfg["pose"]["visibility_threshold"]
    violated_indices = violated_indices or set()

    for a, b in connections:
        la, lb = landmarks[a], landmarks[b]
        if la.visibility < vis or lb.visibility < vis:
            continue
        cv2.line(frame, _to_pixel(la, w, h), _to_pixel(lb, w, h),
                 tuple(ui["color_good"]), 2, cv2.LINE_AA)

    for i, lm in enumerate(landmarks):
        if lm.visibility < vis:
            continue
        color = tuple(ui["color_bad"]) if i in violated_indices else tuple(ui["color_good"])
        cv2.circle(frame, _to_pixel(lm, w, h), ui["landmark_radius"], color, -1, cv2.LINE_AA)


def annotate_angle(frame, landmark, angle, cfg, bad: bool = False) -> None:
    """Place a numeric angle label near a joint."""
    if landmark is None or angle is None or (isinstance(angle, float) and np.isnan(angle)):
        return
    h, w = frame.shape[:2]
    x, y = _to_pixel(landmark, w, h)
    ui = cfg["ui"]
    color = tuple(ui["color_bad"]) if bad else tuple(ui["color_good"])
    cv2.putText(frame, f"{int(round(angle))}", (x + 10, y),
                cv2.FONT_HERSHEY_SIMPLEX, ui["hud_font_scale"], color,
                ui["hud_thickness"], cv2.LINE_AA)


def draw_hud(frame, cfg, exercise: str, reps: int, state: str,
             accuracy: float, feedback_msg: str, feedback_severity: str) -> None:
    """Top-left status panel + bottom feedback banner."""
    h, w = frame.shape[:2]
    ui = cfg["ui"]
    pad = 10
    line_h = 24

    panel_w, panel_h = 280, line_h * 4 + pad
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), tuple(ui["color_hud_bg"]), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    text_color = tuple(ui["color_hud_text"])
    lines = [
        f"Mode:  {exercise.upper()}",
        f"Reps:  {reps}",
        f"State: {state}",
        f"Acc:   {accuracy:.0f}%",
    ]
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (pad, pad + (i + 1) * line_h - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, ui["hud_font_scale"], text_color,
                    ui["hud_thickness"], cv2.LINE_AA)

    if feedback_msg:
        sev_color = {
            "good": ui["color_good"],
            "warn": ui["color_warn"],
            "bad": ui["color_bad"],
        }.get(feedback_severity, ui["color_hud_text"])
        banner_h = 50
        cv2.rectangle(frame, (0, h - banner_h), (w, h), tuple(ui["color_hud_bg"]), -1)
        cv2.putText(frame, feedback_msg, (pad, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, tuple(sev_color), 2, cv2.LINE_AA)


def draw_no_pose(frame) -> None:
    """Shown when MediaPipe returns no pose (Section 4.2 reliability)."""
    h, w = frame.shape[:2]
    cv2.putText(frame, "No pose detected", (int(w * 0.25), int(h * 0.5)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3, cv2.LINE_AA)
