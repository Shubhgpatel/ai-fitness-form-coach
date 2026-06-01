# AI Fitness Form Coach

Real-time pose-estimation web app that analyzes **squat** and **push-up** form via webcam, counts reps with a state-machine, and delivers prioritized corrective feedback — all running on CPU at 15+ FPS.

**Stack:** Python · MediaPipe BlazePose · OpenCV · NumPy · Streamlit · Pandas

## Setup

```bash
git clone https://github.com/<your-username>/ai-fitness-form-coach.git
cd ai-fitness-form-coach
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints, pick an exercise in the sidebar, and click **Start**.

## Project Structure

```
app.py                 Streamlit UI + frame loop
pose_detector.py       MediaPipe wrapper (33 keypoints)
angle_calculator.py    NumPy joint-angle math + smoothing
squat_analyzer.py      Squat form rules
pushup_analyzer.py     Push-up form rules
rep_counter.py         State-machine rep counting (with hysteresis)
feedback_engine.py     Prioritized corrective feedback
overlay.py             OpenCV drawing (skeleton, HUD)
session_logger.py      CSV session export
config.yaml            All thresholds (no hardcoded values)
tests/                 Unit + functional tests
```

## Camera Setup

Stand 2–3 m from the camera, slightly side-on (45°), with bright front lighting and a plain background for best keypoint accuracy.
