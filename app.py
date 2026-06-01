"""AI Fitness Form Coach - Streamlit dashboard. SRS F-08."""

import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from angle_calculator import AngleSmoother
from feedback_engine import FeedbackEngine
from overlay import annotate_angle, draw_hud, draw_landmarks, draw_no_pose
from pose_detector import PoseDetector
from pushup_analyzer import PushUpAnalyzer
from rep_counter import RepCounter
from session_logger import SessionLogger
from squat_analyzer import SquatAnalyzer

CONFIG_PATH = Path(__file__).parent / "config.yaml"


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
@st.cache_data
def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def build_analyzer(exercise: str, cfg: dict, vis: float):
    if exercise == "squat":
        return SquatAnalyzer(cfg, vis)
    return PushUpAnalyzer(cfg, vis)


def init_session_state():
    defaults = {
        "running": False,
        "exercise": "squat",
        "input_mode": "Webcam",
        "audio_on": False,
        "uploaded_path": None,
        "session_df": pd.DataFrame(),
        "angle_history": [],   # list of (frame_idx, angle)
        "rep_records": [],     # list of dicts logged per rep
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


# ---------------------------------------------------------------------------
# Per-rep accuracy (rolling window of violations during the rep)
# ---------------------------------------------------------------------------
class RepAccuracyTracker:
    """Tracks violation frames during the in-progress rep and emits accuracy
    (% of clean frames) when the rep completes."""

    def __init__(self):
        self.frames_in_rep = 0
        self.frames_with_violation = 0
        self.violations_this_rep = set()

    def observe(self, violations) -> None:
        self.frames_in_rep += 1
        if violations:
            self.frames_with_violation += 1
            for v in violations:
                self.violations_this_rep.add(v.code)

    def finalize(self):
        if self.frames_in_rep == 0:
            return 100.0, []
        clean = self.frames_in_rep - self.frames_with_violation
        accuracy = 100.0 * clean / self.frames_in_rep
        violations = sorted(self.violations_this_rep)
        self.frames_in_rep = 0
        self.frames_with_violation = 0
        self.violations_this_rep.clear()
        return accuracy, violations


# ---------------------------------------------------------------------------
# Main processing loop
# ---------------------------------------------------------------------------
def run_loop(cfg, exercise: str, source, frame_slot, stats_slot, status_slot):
    """source: cv2.VideoCapture object. Loops until stop pressed or video EOF."""
    detector = PoseDetector(
        min_detection_confidence=cfg["pose"]["min_detection_confidence"],
        min_tracking_confidence=cfg["pose"]["min_tracking_confidence"],
        model_complexity=cfg["pose"]["model_complexity"],
        visibility_threshold=cfg["pose"]["visibility_threshold"],
    )
    analyzer = build_analyzer(exercise, cfg, cfg["pose"]["visibility_threshold"])
    counter = RepCounter(exercise, cfg)
    feedback = FeedbackEngine(cfg)
    feedback.set_audio(st.session_state.audio_on)
    smoother = AngleSmoother(cfg["angle"]["smoothing_window"])
    logger = SessionLogger(cfg)
    accuracy_tracker = RepAccuracyTracker()
    primary_key = analyzer.primary_angle_key()

    target_fps = cfg["ui"]["target_fps"]
    frame_interval = 1.0 / target_fps
    frame_idx = 0
    angle_history = []

    try:
        while st.session_state.running:
            t0 = time.monotonic()
            ok, frame = source.read()
            if not ok or frame is None:
                status_slot.info("Video stream ended.")
                break

            frame = cv2.flip(frame, 1) if st.session_state.input_mode == "Webcam" else frame
            landmarks = detector.process(frame)

            if landmarks is None:
                draw_no_pose(frame)
                msg, sev = "No pose detected", "warn"
                state_name = counter.state_name()
                accuracy = 0.0
            else:
                angles, violations = analyzer.analyze(landmarks)
                raw_primary = angles.get(primary_key, float("nan"))
                primary_angle = smoother.update(primary_key, raw_primary)
                completed = counter.update(primary_angle)
                accuracy_tracker.observe(violations)

                msg, sev = feedback.update(violations)
                state_name = counter.state_name()

                if completed:
                    acc, vios = accuracy_tracker.finalize()
                    logger.log_rep(exercise, counter.reps, primary_angle, vios, acc)
                    st.session_state.rep_records.append({
                        "rep_number": counter.reps,
                        "primary_angle": primary_angle,
                        "violations": vios,
                        "accuracy": acc,
                    })

                # Cumulative session accuracy (mean across completed reps).
                if st.session_state.rep_records:
                    accuracy = float(np.mean([r["accuracy"] for r in st.session_state.rep_records]))
                else:
                    accuracy = 100.0

                # Highlight violated joints in red on the skeleton.
                violated_indices = set()
                lm_idx = angles.get("_landmark_indices", {})
                if any(v.code in ("back_round",) for v in violations):
                    violated_indices.update([lm_idx.get("shoulder"), lm_idx.get("hip")])
                if any(v.code in ("knee_cave", "knee_overshoot", "shallow_depth") for v in violations):
                    violated_indices.update([lm_idx.get("knee")])
                if any(v.code in ("hip_sag", "body_pike") for v in violations):
                    violated_indices.update([lm_idx.get("hip"), lm_idx.get("ankle")])
                if any(v.code in ("no_extension",) for v in violations):
                    violated_indices.update([lm_idx.get("elbow")])
                violated_indices.discard(None)

                draw_landmarks(frame, landmarks, detector.connections, cfg, violated_indices)

                # Annotate primary joint angle near its vertex.
                vertex_idx = lm_idx.get("knee") if exercise == "squat" else lm_idx.get("elbow")
                if vertex_idx is not None and not np.isnan(primary_angle):
                    annotate_angle(frame, landmarks[vertex_idx], primary_angle, cfg,
                                   bad=any(v.severity == "bad" for v in violations))

                if not np.isnan(primary_angle):
                    angle_history.append((frame_idx, float(primary_angle)))

            draw_hud(frame, cfg, exercise, counter.reps, state_name, accuracy, msg, sev)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_slot.image(frame_rgb, channels="RGB", use_column_width=True)

            stats_slot.markdown(
                f"**Reps:** {counter.reps}  |  "
                f"**Accuracy:** {accuracy:.0f}%  |  "
                f"**State:** {state_name}  |  "
                f"**Feedback:** {msg}"
            )

            frame_idx += 1
            elapsed = time.monotonic() - t0
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)
    finally:
        detector.close()
        source.release()
        st.session_state.angle_history = angle_history
        st.session_state.session_df = logger.to_dataframe()
        saved = logger.save(exercise)
        if saved is not None:
            status_slot.success(f"Session saved: {saved.name}")


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def render_sidebar(cfg: dict):
    st.sidebar.title("AI Fitness Form Coach")
    st.session_state.exercise = st.sidebar.selectbox(
        "Exercise", ["squat", "pushup"], index=0 if st.session_state.exercise == "squat" else 1,
        format_func=lambda s: "Squats" if s == "squat" else "Push-Ups",
    )
    st.session_state.input_mode = st.sidebar.radio("Input", ["Webcam", "Upload"], horizontal=True)

    if st.session_state.input_mode == "Upload":
        upload = st.sidebar.file_uploader("Video file", type=["mp4", "avi", "mov"])
        if upload is not None:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(upload.name).suffix)
            tmp.write(upload.read())
            tmp.flush()
            st.session_state.uploaded_path = tmp.name
    else:
        st.session_state.uploaded_path = None

    st.session_state.audio_on = st.sidebar.toggle(
        "Audio feedback (TTS)", value=st.session_state.audio_on
    )

    col1, col2 = st.sidebar.columns(2)
    if col1.button("Start", type="primary", use_container_width=True, disabled=st.session_state.running):
        st.session_state.running = True
        st.session_state.rep_records = []
        st.session_state.angle_history = []
        st.session_state.session_df = pd.DataFrame()
    if col2.button("Stop", use_container_width=True, disabled=not st.session_state.running):
        st.session_state.running = False

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "**Setup**: Stand 2-3m from camera, slightly side-on (45 deg) for best joint angles. "
        "Bright front lighting, plain background."
    )


def render_summary():
    """Post-session charts (FR-08.3, FR-08.4)."""
    if not st.session_state.rep_records:
        return
    st.markdown("## Session Summary")
    df = pd.DataFrame(st.session_state.rep_records)

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Reps", len(df))
    c2.metric("Avg Accuracy", f"{df['accuracy'].mean():.0f}%")
    c3.metric("Best Rep", f"{df['accuracy'].max():.0f}%")

    st.markdown("**Accuracy per rep**")
    st.bar_chart(df.set_index("rep_number")["accuracy"])

    if st.session_state.angle_history:
        st.markdown("**Primary joint angle over time**")
        ah = pd.DataFrame(st.session_state.angle_history, columns=["frame", "angle"])
        st.line_chart(ah.set_index("frame")["angle"])

    if not st.session_state.session_df.empty:
        st.download_button(
            "Download session CSV",
            data=st.session_state.session_df.to_csv(index=False).encode("utf-8"),
            file_name=f"session_{st.session_state.exercise}.csv",
            mime="text/csv",
        )


def render_history(cfg: dict):
    """FR-09.3 - all previous sessions table."""
    logger = SessionLogger(cfg)
    hist = logger.load_history()
    if hist.empty:
        return
    with st.expander("Session history", expanded=False):
        st.dataframe(hist, use_container_width=True)  # supported on st.dataframe in 1.36


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="AI Fitness Form Coach", layout="wide")
    cfg = load_config()
    init_session_state()
    render_sidebar(cfg)

    st.title("Live View")
    frame_slot = st.empty()
    stats_slot = st.empty()
    status_slot = st.empty()

    if st.session_state.running:
        if st.session_state.input_mode == "Webcam":
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                status_slot.error("Could not open webcam.")
                st.session_state.running = False
                return
        else:
            if not st.session_state.uploaded_path:
                status_slot.warning("Upload a video file first.")
                st.session_state.running = False
                return
            cap = cv2.VideoCapture(st.session_state.uploaded_path)

        run_loop(cfg, st.session_state.exercise, cap, frame_slot, stats_slot, status_slot)
        st.session_state.running = False
        st.rerun()
    else:
        frame_slot.info("Press **Start** in the sidebar to begin.")

    render_summary()
    render_history(cfg)


if __name__ == "__main__":
    main()
