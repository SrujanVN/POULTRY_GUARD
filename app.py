"""PoultryGuard - AI Smart Poultry Health Monitoring, Mortality Detection and
Veterinary Response System (Proof of Concept).

Features: bilingual UI (English / Arabic with RTL), light/dark themes, role-based
login (Admin / Veterinarian / Farm Operator), and a flicker-free live feed built
on Streamlit fragments.

Run:  streamlit run app.py
"""
from __future__ import annotations
import time
import hashlib
import os
import importlib
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from poultryguard import config, vet, reporting, ui, i18n, auth, draw, pipeline as pipeline_module
from poultryguard.database import DB
from poultryguard.pipeline import Pipeline
from poultryguard.detector_onnx import OnnxDetector
from poultryguard.sensors import EnvironmentSensors, target_temp_band
from poultryguard import roboflow

# Streamlit reruns the entry script, but package modules can otherwise keep old
# functions in a long-running session; reload draw before rebuilding Pipeline.
importlib.reload(ui)
importlib.reload(config)
importlib.reload(auth)
importlib.reload(roboflow)
importlib.reload(draw)
importlib.reload(pipeline_module)
Pipeline = pipeline_module.Pipeline

st.set_page_config(page_title="PoultryGuard AI", page_icon="🐔", layout="wide",
                   initial_sidebar_state="expanded")
st.session_state.pop("roboflow_models", None)
st.session_state.pop("roboflow_video_models", None)
DEMO_VIDEO = config.DATA_DIR / "demo_flock.mp4"


def ss(key, default):
    if key not in st.session_state:
        st.session_state[key] = default
    return st.session_state[key]

# --- language + theme (read widget state saved on the previous run) ---
ss("user", None)
lang = "ar" if st.session_state.get("lang_label") == i18n.LANGS["ar"] else "en"
theme = "dark" if st.session_state.get("dark_toggle") else "light"
ui.inject(theme, lang)
t = i18n.translator(lang)


# ============================================================= LOGIN SCREEN
def language_theme_controls(container):
    c1, c2 = container.columns([2, 1])
    c1.radio(t("language"), list(i18n.LANGS.values()), key="lang_label",
             horizontal=True, label_visibility="collapsed")
    c2.toggle("🌙 " + t("dark"), key="dark_toggle")


if st.session_state.user is None:
    st.markdown("<style>[data-testid='stSidebar']{display:none;}</style>", unsafe_allow_html=True)
    st.markdown('<div class="pg-login">', unsafe_allow_html=True)
    box = st.container()
    with box:
        language_theme_controls(st)
        st.markdown(f"""
<div class="pg-card">
  <div class="pg-login-brand"><div class="pg-badge">🐔</div>
    <div><div class="pg-title" style="color:var(--ink)">{t('app_title')}</div>
    <div class="pg-caption">{t('login_sub')}</div></div>
  </div>
""", unsafe_allow_html=True)
        st.markdown(f"#### {t('login_welcome')}")
        u = st.text_input(t("username"), placeholder="admin · vet · operator")
        p = st.text_input(t("password"), type="password", placeholder="admin123 · vet123 · farm123")
        if st.button(t("sign_in"), use_container_width=True, type="primary"):
            user = auth.authenticate(u, p)
            if user:
                st.session_state.user = user
                st.rerun()
            else:
                st.error(t("invalid_login"))
        hints = "<br>".join(f"• <b>{u}</b> / {pw} — {t(auth.ROLE_LABEL_KEY[r])}"
                            for u, pw, r in auth.DEMO_HINTS)
        st.markdown(f'<div class="pg-demo"><b>{t("demo_accounts")}</b><br>{hints}</div>',
                    unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.stop()


# ============================================================= AUTHENTICATED APP
user = st.session_state.user
role = user["role"]

@st.cache_resource(show_spinner="Loading detector + pipeline ...")
def get_pipeline(pipeline_revision="frame-count-v3"):
    chicken_detector = get_onnx_detector(str(config.CHICKEN_ONNX))
    return Pipeline(detector=chicken_detector)


@st.cache_resource(show_spinner=False)
def get_onnx_detector(model_path):
    """Cache an ONNX session per source model; each uses this pipeline's settings."""
    return OnnxDetector(config.DEFAULTS, model_path)

ss("running", False); ss("cap", None); ss("cap_sig", None)
ss("last_result", None); ss("counts_history", []); ss("sensor_hist", [])
db = DB()
PIPELINE_REVISION = "frame-count-v10-visible-activity-labels"
if st.session_state.get("pipeline_revision") != PIPELINE_REVISION:
    # Drop a cached Pipeline / FrameResult from older code so live fragments
    # cannot mix incompatible result fields after a hot reload.
    get_pipeline.clear()
    old_cap = st.session_state.get("cap")
    if old_cap is not None:
        old_cap.release()
    st.session_state.cap = None
    st.session_state.cap_sig = None
    st.session_state.running = False
    st.session_state.last_result = None
    st.session_state.counts_history = []
    st.session_state.pipeline_revision = PIPELINE_REVISION
pipe = get_pipeline(PIPELINE_REVISION)
sensors = ss("sensors", EnvironmentSensors(config.DEFAULTS))


def release_capture():
    cap = st.session_state.get("cap")
    if cap is not None:
        cap.release()
    st.session_state.cap = None
    st.session_state.cap_sig = None


# --------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(f"### 🐔 {t('app_title')}")
    st.caption(f"{t('signed_in_as')}: {user['name']} · {t(auth.ROLE_LABEL_KEY[role])}")
    language_theme_controls(st)
    if st.button("⇦ " + t("logout"), use_container_width=True):
        st.session_state.user = None
        st.session_state.running = False
        release_capture()
        st.rerun()
    st.divider()

    st.caption(t("monitor_controls_hint"))

ui.header("YOLO11s poultry monitoring" if pipe.detector.is_finetuned else "generic fallback",
          pipe.s.farm_id, pipe.s.house_id, None, t)


# --------------------------------------------------------------------- helpers
def _source_sig():
    if up_video is not None:
        return f"{SRC}|{up_video_hash}"
    return f"{SRC}|{rtsp_url}"

def open_capture():
    if SRC == "demo":
        return cv2.VideoCapture(str(DEMO_VIDEO)) if DEMO_VIDEO.exists() else None
    if SRC == "webcam":
        return cv2.VideoCapture(0)
    if SRC == "rtsp" and rtsp_url:
        return cv2.VideoCapture(rtsp_url)
    if SRC in {"demo", "upvid"} and (SRC == "demo" or up_video is not None):
        with st.expander("PoultryGuard Bird Detector", expanded=False):
            st.caption(
                "Optional hosted analysis: up to 8 evenly sampled frames are sent to "
                "an external inference service. The full video is not uploaded. "
                "Counts are per-frame observations; birds may recur across frames, "
                "so do not sum them as a unique flock count."
            )
            roboflow_video_models = list(roboflow.MODELS)
            run_roboflow_video = st.button(
                "Analyze sampled frames with PoultryGuard",
                key="run_roboflow_video",
                disabled=not roboflow_video_models or st.session_state.running,
                use_container_width=True)
            if run_roboflow_video:
                if not os.environ.get("ROBOFLOW_API_KEY", "").strip():
                    st.error("Set ROBOFLOW_API_KEY in the application server environment, then restart the app.")
                elif SRC == "demo" and not DEMO_VIDEO.is_file():
                    st.error("The demo video is not available.")
                else:
                    video_path = None
                    cap = None
                    frame_temp_paths = []
                    try:
                        if SRC == "demo":
                            video_path = DEMO_VIDEO
                        else:
                            suffix = Path(up_video.name).suffix.lower()
                            if suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
                                suffix = ".mp4"
                            with tempfile.NamedTemporaryFile(
                                    prefix="poultryguard_rf_video_", suffix=suffix,
                                    dir=config.DATA_DIR, delete=False) as temp_video:
                                temp_video.write(up_video.getvalue())
                                video_path = Path(temp_video.name)
                        cap = cv2.VideoCapture(str(video_path))
                        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                        if not cap.isOpened() or total_frames <= 0:
                            st.error(t("invalid_video"))
                        else:
                            indices = np.unique(np.linspace(
                                0, total_frames - 1, min(8, total_frames), dtype=int))
                            frames = []
                            for frame_index in indices:
                                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
                                ok, frame = cap.read()
                                if not ok:
                                    continue
                                with tempfile.NamedTemporaryFile(
                                        prefix="poultryguard_rf_frame_", suffix=".jpg",
                                        dir=config.DATA_DIR, delete=False) as temp_frame:
                                    frame_temp_paths.append(Path(temp_frame.name))
                                if not cv2.imwrite(str(frame_temp_paths[-1]), frame):
                                    frame_temp_paths[-1].unlink(missing_ok=True)
                                    frame_temp_paths.pop()
                                    continue
                                frames.append((int(frame_index), frame, frame_temp_paths[-1]))
                            if not frames:
                                st.warning(t("video_sample_no_frames"))
                            else:
                                for model_name in roboflow_video_models:
                                    rows = []
                                    peak = None
                                    peak_count = -1
                                    with st.spinner(f"Running {model_name} on {len(frames)} sampled frames…"):
                                        for frame_index, frame, frame_path in frames:
                                            try:
                                                result = roboflow.infer(
                                                    frame_path, roboflow.MODELS[model_name])
                                                annotated, predictions = roboflow.annotate(frame, result)
                                            except Exception as exc:
                                                st.error(f"{model_name}, frame {frame_index}: {exc}")
                                                continue
                                            count = len(predictions)
                                            rows.append({
                                                "Time (s)": round(frame_index / fps, 2) if fps > 0 else "",
                                                "Detections": count,
                                                "Classes": ", ".join(sorted({p["class"] for p in predictions})) or "None",
                                            })
                                            if count > peak_count:
                                                peak, peak_count = annotated, count
                                    st.markdown(f"#### {model_name}")
                                    if rows:
                                        counts = [row["Detections"] for row in rows]
                                        cols = st.columns(3)
                                        cols[0].metric("Frames evaluated", len(rows))
                                        cols[1].metric("Median detections / frame", f"{np.median(counts):.1f}")
                                        cols[2].metric("Peak detections in one frame", max(counts))
                                        st.dataframe(pd.DataFrame(rows), use_container_width=True,
                                                     hide_index=True)
                                        if peak is not None:
                                            st.image(cv2.cvtColor(peak, cv2.COLOR_BGR2RGB),
                                                     caption=f"{model_name} · highest-count sampled frame",
                                                     use_container_width=True)
                                    else:
                                        st.warning("No successful frame inferences were returned.")
                    finally:
                        if cap is not None:
                            cap.release()
                        for frame_path in frame_temp_paths:
                            frame_path.unlink(missing_ok=True)
                        if SRC == "upvid" and video_path is not None:
                            video_path.unlink(missing_ok=True)

    if SRC == "upvid" and up_video is not None:
        content = up_video.getvalue()
        if not content:
            return None
        suffix = Path(up_video.name).suffix.lower()
        if suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
            suffix = ".mp4"
        tmp = config.DATA_DIR / f"uploaded_{up_video_hash[:20]}{suffix}"
        if not tmp.exists():
            tmp.write_bytes(content)
        return cv2.VideoCapture(str(tmp))
    return None

def get_frame():
    sig = _source_sig()
    cap = st.session_state.cap
    if cap is None or not cap.isOpened() or st.session_state.cap_sig != sig:
        if cap is not None:
            cap.release()
        cap = open_capture()
        st.session_state.cap = cap; st.session_state.cap_sig = sig
    if cap is None:
        return None
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0); ok, frame = cap.read()
    return frame if ok else None


# --------------------------------------------------------------------- tab renderers
def render_live():
    global SRC, rtsp_url, up_video, up_images, up_video_hash
    st.subheader(t("live_title"))
    st.markdown(f'<p class="pg-caption">{t("live_caption")}</p>', unsafe_allow_html=True)
    st.caption(t("heuristic_note"))
    st.info(
        "The demo video keeps the chicken-count model. Uploaded images, uploaded videos, "
        "webcam, and IP camera use your YOLO activity model."
    )

    st.markdown(f"### {t('monitor_setup')}")
    settings_left, settings_right = st.columns([1, 1], gap="large")
    with settings_left:
        pipe.s.farm_id = st.text_input(t("farm_id"), value=pipe.s.farm_id, key="live_farm_id")
        pipe.s.house_id = st.text_input(t("house_id"), value=pipe.s.house_id, key="live_house_id")
        pipe.s.flock_age_days = st.slider(
            t("flock_age"), 0, 45, value=pipe.s.flock_age_days,
            key="live_flock_age")
        sensors.s = pipe.s
        source = st.radio(t("camera_source"), [
            t("demo_video"), t("upload_video"), t("upload_images"), t("webcam"), t("ip_camera")],
            key="live_camera_source", horizontal=True)
    source_map = {t("demo_video"): "demo", t("upload_video"): "upvid",
                  t("upload_images"): "upimg", t("webcam"): "webcam", t("ip_camera"): "rtsp"}
    SRC = source_map[source]
    selected_model_path = config.CHICKEN_ONNX if SRC == "demo" else config.ACTIVITY_ONNX
    if not selected_model_path.is_file():
        st.error(f"Model file is missing: {selected_model_path.name}")
        selected_model_path = config.CHICKEN_ONNX
    selected_detector = get_onnx_detector(str(selected_model_path))
    selected_detector.s = pipe.s
    if pipe.detector is not selected_detector:
        pipe.detector = selected_detector
        pipe.reset_tracks()
        st.session_state.last_result = None
        st.session_state.counts_history = []
    st.caption(f"Detector for this source: `{selected_model_path.name}`")
    rtsp_url = ""; up_video = up_images = None
    with settings_right:
        if SRC == "rtsp":
            rtsp_url = st.text_input(t("stream_url"), key="live_rtsp_url",
                                     placeholder="rtsp://camera-address/stream")
        elif SRC == "upvid":
            up_video = st.file_uploader(t("upload_video"), ["mp4", "avi", "mov", "mkv"], key="live_video")
            st.caption(t("video_quality_hint"))
        elif SRC == "upimg":
            up_images = st.file_uploader(t("upload_images"), ["jpg", "jpeg", "png"],
                                         accept_multiple_files=True, key="live_images")
            with st.expander("PoultryGuard Bird Detector", expanded=False):
                st.caption("Optional hosted analysis sends selected images to an external inference service. Results are object detections only; they do not indicate health or mortality.")
                roboflow_models = list(roboflow.MODELS)
                run_roboflow = st.button(
                    "Analyze with PoultryGuard", key="run_roboflow_inference",
                    disabled=not up_images or not roboflow_models,
                    use_container_width=True)
                if run_roboflow:
                    if not os.environ.get("ROBOFLOW_API_KEY", "").strip():
                        st.error("Set ROBOFLOW_API_KEY in the environment where Streamlit is running, then restart the app.")
                    else:
                        for uploaded in up_images:
                            raw = uploaded.getvalue()
                            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                            if image is None:
                                st.warning(f"{uploaded.name}: {t('invalid_image')}")
                                continue
                            st.markdown(f"#### {uploaded.name}")
                            model_cols = st.columns(len(roboflow_models))
                            for model_col, model_name in zip(model_cols, roboflow_models):
                                with model_col:
                                    try:
                                        with tempfile.NamedTemporaryFile(
                                                prefix="poultryguard_roboflow_",
                                                suffix=Path(uploaded.name).suffix or ".jpg",
                                                delete=False) as temp_image:
                                            temp_image.write(raw)
                                            image_path = Path(temp_image.name)
                                        try:
                                            result = roboflow.infer(
                                                image_path, roboflow.MODELS[model_name])
                                        finally:
                                            image_path.unlink(missing_ok=True)
                                        annotated, predictions = roboflow.annotate(image, result)
                                        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                                                 caption=model_name,
                                                 use_container_width=True)
                                        st.metric("Objects detected", len(predictions))
                                        if predictions:
                                            st.dataframe(pd.DataFrame(predictions),
                                                         use_container_width=True,
                                                         hide_index=True)
                                        else:
                                            st.info("No object predictions returned.")
                                    except Exception as exc:
                                        st.error(f"{model_name}: {exc}")
        if isinstance(pipe.detector, OnnxDetector):
            pipe.s.imgsz = pipe.detector.imgsz
            pipe.s.use_slicing = False
            st.caption(t("onnx_fixed_input").format(size=pipe.detector.imgsz))
        else:
            pipe.s.imgsz = st.select_slider(t("inf_size"), [416, 512, 640, 800, 960, 1280],
                                            value=pipe.s.imgsz, key="live_imgsz")
            pipe.s.use_slicing = st.checkbox(t("tiled"), value=pipe.s.use_slicing,
                                             key="live_tiled")
    up_video_hash = hashlib.sha256(up_video.getvalue()).hexdigest() if up_video is not None else ""
    sensors.s = pipe.s
    with st.expander(t("mortality_thresholds"), expanded=False):
        old_grid = (pipe.s.zone_rows, pipe.s.zone_cols)
        pipe.s.immobility_seconds = st.slider(t("immobile_abnormal"), 2.0, 30.0,
                                              value=pipe.s.immobility_seconds, key="live_immobile_abnormal")
        pipe.s.suspected_seconds = st.slider(t("immobile_suspected"), 5.0, 120.0,
                                             value=pipe.s.suspected_seconds, key="live_immobile_suspected")
        pipe.s.zone_rows = st.number_input(t("zone_rows"), 1, 6, value=pipe.s.zone_rows, key="live_zone_rows")
        pipe.s.zone_cols = st.number_input(t("zone_cols"), 1, 8, value=pipe.s.zone_cols, key="live_zone_cols")
        if old_grid != (pipe.s.zone_rows, pipe.s.zone_cols):
            pipe._zone = None

    source_sig = _source_sig()
    prior_source_sig = st.session_state.get("live_source_sig")
    if prior_source_sig is None:
        # Do not present a result from a previous app session as if it were a
        # current live count.
        st.session_state.last_result = None
        st.session_state.live_source_sig = source_sig
    elif prior_source_sig != source_sig:
        release_capture()
        st.session_state.running = False
        st.session_state.last_result = None
        st.session_state.counts_history = []
        st.session_state.live_source_sig = source_sig

    feed_ready = st.session_state.running
    source_ready = (SRC in {"demo", "webcam"} or
                    (SRC == "rtsp" and bool(rtsp_url.strip())) or
                    (SRC == "upvid" and up_video is not None) or
                    (SRC == "upimg" and bool(up_images)))
    start_label = t("analyze_images") if SRC == "upimg" else t("start")
    start_col, stop_col, demo_col = st.columns([1.2, 0.9, 1.8], gap="small")
    if start_col.button("▶ " + start_label, key="live_start_main",
                         type="primary", disabled=feed_ready or not source_ready,
                         use_container_width=True):
        if SRC == "upimg":
            st.session_state.analyze_images = True
        else:
            st.session_state.running = True
            pipe.reset_tracks()
            st.session_state.last_result = None
        st.rerun()
    if stop_col.button("■ " + t("stop"), key="live_stop_main",
                        disabled=not feed_ready, use_container_width=True):
        st.session_state.running = False
        st.session_state.last_result = None
        release_capture()
        pipe.reset_tracks()
        st.rerun()
    if demo_col.button("🧪 " + t("inject_demo"), key="live_demo_event",
                       disabled=SRC not in {"demo", "upvid", "webcam", "rtsp"},
                       use_container_width=True, help=t("inject_help")):
        pipe.request_demo_event()
        st.session_state.running = True
        st.rerun()
    st.caption(t("cam_note"))

    if SRC == "upvid" and up_video is not None:
        if st.button("📊 " + t("analyze_video_samples"), key="analyze_video_samples",
                     disabled=st.session_state.running):
            video_path = None
            cap = None
            sample_rows = []
            best_frame = None
            best_detections = []
            best_index = -1
            fps = 0.0
            try:
                suffix = Path(up_video.name).suffix.lower()
                if suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
                    suffix = ".mp4"
                with tempfile.NamedTemporaryFile(
                        prefix="poultryguard_video_analysis_", suffix=suffix,
                        dir=config.DATA_DIR, delete=False) as temp_file:
                    temp_file.write(up_video.getvalue())
                    video_path = Path(temp_file.name)
                cap = cv2.VideoCapture(str(video_path))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                sample_indices = np.unique(np.linspace(
                    0, max(0, total_frames - 1), min(12, max(1, total_frames)),
                    dtype=int))
                for frame_index in sample_indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
                    ok, frame = cap.read()
                    if not ok:
                        continue
                    detections = pipe.detector.detect(frame)
                    sample_rows.append({
                        t("video_time_seconds"): round(frame_index / fps, 2) if fps > 0 else "",
                        t("frame_detections"): len(detections),
                        t("activity_predictions"): ", ".join(
                            f"{name}: {sum(d.cls_name == name for d in detections)}"
                            for name in config.ACTIVITY_CLASSES
                            if any(d.cls_name == name for d in detections)) or "—",
                    })
                    if best_frame is None or len(detections) > len(best_detections):
                        best_frame = frame.copy()
                        best_detections = detections
                        best_index = int(frame_index)
                if sample_rows and best_frame is not None:
                    for det in best_detections:
                        x1, y1, x2, y2 = map(int, det.xyxy)
                        cv2.rectangle(best_frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
                        if det.cls_name in config.ACTIVITY_CLASSES:
                            cv2.putText(best_frame, det.cls_name, (x1, max(12, y1 - 5)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 0), 1,
                                        cv2.LINE_AA)
                    draw.draw_counter(
                        best_frame, len(best_detections),
                        extra=(f"sample {best_index / fps:.1f}s" if fps > 0 else "sampled frame"))
                    counts = [row[t("frame_detections")] for row in sample_rows]
                    st.markdown(f"### {t('video_sample_summary')}")
                    summary_cols = st.columns(4)
                    summary_cols[0].metric(t("frames_sampled"), len(counts))
                    summary_cols[1].metric(t("median_frame_detections"), f"{np.median(counts):.1f}")
                    summary_cols[2].metric(t("peak_frame_detections"), max(counts))
                    summary_cols[3].metric(t("lowest_frame_detections"), min(counts))
                    st.dataframe(pd.DataFrame(sample_rows), use_container_width=True,
                                 hide_index=True)
                    st.image(cv2.cvtColor(best_frame, cv2.COLOR_BGR2RGB),
                             caption=t("peak_frame_preview"), use_container_width=True)
                    st.info(t("video_sample_limit"))
                elif total_frames <= 0:
                    st.error(t("invalid_video"))
                else:
                    st.warning(t("video_sample_no_frames"))
            finally:
                if cap is not None:
                    cap.release()
                if video_path is not None:
                    video_path.unlink(missing_ok=True)

    # Clear a previous frame on stop/source change; otherwise show only live output.
    if SRC == "upimg":
        if st.session_state.pop("analyze_images", False) and up_images:
            image_rows = []
            total_detections = 0
            total_activity = {name: 0 for name in config.ACTIVITY_CLASSES}
            processed_images = 0
            for f in up_images:
                arr = cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR)
                if arr is None:
                    st.warning(f"{f.name}: {t('invalid_image')}")
                    continue
                pipe.reset_tracks()
                # The page draws labels after its own summary band so the band
                # cannot cover labels near the top of the source image.
                res = pipe.process_frame(arr, now=time.time(), show_activity_labels=False)
                processed_images += 1
                total_detections += res.count
                for name in config.ACTIVITY_CLASSES:
                    total_activity[name] += res.activity_counts.get(name, 0)
                image_rows.append({
                    t("image"): f.name,
                    t("chickens_detected"): res.count,
                    t("tracked_count"): res.tracked_count,
                    t("resting_count"): res.activity_counts.get("rest", 0),
                    t("moving_count"): res.activity_counts.get("moving", 0),
                    t("eating_drinking_count"): res.activity_counts.get("eat-drink", 0),
                })
                # Put the same per-image numbers shown in the table directly on
                # the annotated image so the result remains clear when saved or
                # viewed without the surrounding page.
                image_result = res.annotated.copy()
                h, w = image_result.shape[:2]
                band_h = min(h, 76)
                cv2.rectangle(image_result, (0, 0), (w, band_h), (20, 20, 20), -1)
                scale = max(0.28, min(0.68, w / 1000.0))
                cv2.putText(image_result,
                            f"CHICKENS: {res.count}  |  TRACKED: {res.tracked_count}",
                            (10, min(29, h - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255), 2, cv2.LINE_AA)
                if h > 38:
                    cv2.putText(image_result,
                                f"RESTING: {res.activity_counts.get('rest', 0)}  |  "
                                f"MOVING: {res.activity_counts.get('moving', 0)}  |  "
                                f"EATING/DRINKING: {res.activity_counts.get('eat-drink', 0)}",
                                (10, min(61, h - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                                max(0.30, min(scale, 0.48)), (255, 255, 255), 2, cv2.LINE_AA)
                occupied_labels = []
                for box, label in res.activity_annotations:
                    draw.draw_activity_label(image_result, box, label, top_reserved=band_h,
                                             occupied=occupied_labels, avoid_overlap=True)
                st.image(cv2.cvtColor(image_result, cv2.COLOR_BGR2RGB), use_container_width=True)
                st.caption(
                    f"{f.name}: {t('counted')} **{res.count}** {t('chickens')} · "
                    f"{t('resting_count')}: **{res.activity_counts.get('rest', 0)}** · "
                    f"{t('moving_count')}: **{res.activity_counts.get('moving', 0)}** · "
                    f"{t('eating_drinking_count')}: **{res.activity_counts.get('eat-drink', 0)}** · "
                    f"{t('tracked_count')}: **{res.tracked_count}**")
            if processed_images:
                st.markdown(f"### {t('image_analysis_summary')}")
                st.info(t("activity_still_image_note"))
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric(t("images_processed"), processed_images)
                m2.metric(t("total_detections"), total_detections)
                m3.metric(t("resting_count"), total_activity["rest"])
                m4.metric(t("moving_count"), total_activity["moving"])
                m5.metric(t("eating_drinking_count"), total_activity["eat-drink"])
                st.dataframe(pd.DataFrame(image_rows), use_container_width=True, hide_index=True)
                st.caption(t("image_analysis_note"))
        else:
            st.info(t("choose_images_to_analyze"))
        return

    @st.fragment(run_every=0.08 if st.session_state.running else None)
    def live_view():
        if st.session_state.running:
            frame = get_frame()
            if frame is None:
                st.session_state.running = False
                release_capture()
                st.warning(t("no_frame")); st.rerun(); return
            res = pipe.process_frame(frame, now=time.time())
            st.session_state.last_result = res
            st.session_state.counts_history.append(
                {"t": datetime.now().strftime("%H:%M:%S"), "count": res.count, "suspected": res.suspected})
            st.session_state.counts_history = st.session_state.counts_history[-240:]
            if res.new_case_ids:
                st.toast(f"🚨 {t('case_opened')}: #{res.new_case_ids[0]}", icon="🚨")
        res = st.session_state.last_result
        vcol, kcol = st.columns([3.5, 1], gap="large")
        with vcol:
            if res is not None:
                st.image(cv2.cvtColor(res.annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
            else:
                st.info(t("press_start"))
        with kcol:
            if res is not None:
                detector_classes = {str(name).lower() for name in pipe.detector.names.values()}
                has_activity_classes = bool(detector_classes.intersection(config.ACTIVITY_CLASSES))
                st.metric(t("live_count"), res.count,
                          None if has_activity_classes else
                          (f"{res.suspected} {t('suspected')}" if res.suspected else t("flock_stable")),
                          delta_color="off" if has_activity_classes or not res.suspected else "inverse")
                st.metric(t("tracked_count"), res.tracked_count)
                if has_activity_classes:
                    st.metric(t("resting_count"), res.activity_counts.get("rest", 0))
                    st.metric(t("moving_count"), res.activity_counts.get("moving", 0))
                    st.metric(t("eating_drinking_count"), res.activity_counts.get("eat-drink", 0))
                else:
                    st.metric(t("abnormal_resting"), res.abnormal)
                st.metric(t("pipeline_fps"), f"{res.fps:.1f}")
                if not has_activity_classes:
                    st.caption(t("activity_unavailable_model"))
                rows = [{t("bird"): a.track_id, t("status"): a.state.value, "posture": a.posture,
                         t("zone"): a.zone, "s": round(a.immobile_s, 1), "score": a.score}
                        for a in res.assessments if a.state.value != "normal"]
                st.dataframe(pd.DataFrame(rows), height=220, use_container_width=True, hide_index=True)
    live_view()


def _case_time(value):
    try:
        return datetime.fromtimestamp(float(value)).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError, OSError):
        return "—"


def _case_table(cases):
    rows = []
    for case in cases:
        close_action = next(
            (action for action in reversed(db.actions_for(case["id"]))
             if action.get("action") == "closed"), None)
        rows.append({
            t("case_id"): case["id"],
            t("created_at"): _case_time(case.get("created_at")),
            t("bird"): case.get("chick_ref") or "—",
            t("farm_house"): f"{case.get('farm_id') or '—'} / {case.get('house_id') or '—'}",
            t("zone"): case.get("zone") or "—",
            t("age_days"): case.get("age_days") if case.get("age_days") is not None else "—",
            t("status"): case.get("status") or "—",
            t("ai_score"): round(float(case["score"]), 3) if case.get("score") is not None else "—",
            t("closed_at"): _case_time(close_action.get("created_at")) if close_action else "—",
            t("closed_by"): close_action.get("vet_name") or "—" if close_action else "—",
        })
    return pd.DataFrame(rows)


def _render_case_evidence(case):
    evidence_cols = st.columns(2)
    has_evidence = False
    if case.get("snapshot_path") and Path(case["snapshot_path"]).exists():
        evidence_cols[0].image(case["snapshot_path"], caption=t("evidence"), use_container_width=True)
        has_evidence = True
    if case.get("clip_path") and Path(case["clip_path"]).exists():
        evidence_cols[1].video(case["clip_path"])
        evidence_cols[1].caption(t("evidence_clip"))
        has_evidence = True
    if not has_evidence:
        st.caption(t("no_case_evidence"))


def _render_case_actions(case_id):
    actions = db.actions_for(case_id)
    if actions:
        st.markdown(f"**{t('action_history')}**")
        dfa = pd.DataFrame(actions)[["created_at", "action", "detail", "vet_name"]]
        dfa["created_at"] = dfa["created_at"].map(_case_time)
        st.dataframe(dfa, use_container_width=True, hide_index=True)


def _render_case_history(closed_cases, key_prefix):
    if not closed_cases:
        return
    st.markdown(f"### {t('case_history')}")
    st.dataframe(_case_table(closed_cases), use_container_width=True, hide_index=True)
    cid = st.selectbox(
        t("history_case"), [case["id"] for case in closed_cases],
        format_func=lambda case_id: f"#{case_id}", key=f"{key_prefix}_history_case")
    with st.expander(t("case_details"), expanded=False):
        case = db.get_case(cid)
        st.markdown(f"**{t('case')} #{cid}** · {case.get('farm_id') or '—'} / "
                    f"{case.get('house_id') or '—'} · {t('zone')} {case.get('zone') or '—'} · "
                    f"{t('status')} **{case.get('status')}**")
        _render_case_evidence(case)
        with st.container(border=True):
            st.markdown(reporting.build_case_report(case, db.actions_for(cid)))
        _render_case_actions(cid)


def render_cases():
    st.subheader(t("cases_title"))
    all_cases = db.list_cases()
    active_cases = [case for case in all_cases if case.get("status") != "closed"]
    closed_cases = [case for case in all_cases if case.get("status") == "closed"]
    if active_cases:
        st.markdown(f"### {t('active_mortality_cases')}")
        st.caption(t("heuristic_note"))
        st.dataframe(_case_table(active_cases), use_container_width=True, hide_index=True)
        cid = st.selectbox(t("open_case"), [case["id"] for case in active_cases], key="mortality_active_case")
        case = db.get_case(cid)
        st.markdown(f"**{t('case')} #{cid}** · {case.get('farm_id') or '—'} / "
                    f"{case.get('house_id') or '—'} · {t('zone')} {case.get('zone') or '—'} · "
                    f"{t('age')} {case.get('age_days') or '—'} · {t('status')} **{case.get('status')}**")
        _render_case_evidence(case)
        with st.container(border=True):
            st.markdown(reporting.build_case_report(case, db.actions_for(cid)))
        _render_case_actions(cid)
        if st.button("📧 " + t("notify_vet"), use_container_width=True, key="mortality_notify_vet"):
            st.success(vet.notify_vet(db, cid)); st.rerun()
    else:
        st.info(t("no_active_cases"))
    if closed_cases:
        _render_case_history(closed_cases, "mortality")
    elif not active_cases:
        st.info(t("no_case_history"))


def _close_mortality_case(case_id: int, vet_name: str) -> bool:
    """Close and log atomically, including when Streamlit holds an old DB object."""
    close_method = getattr(db, "close_case", None)
    if callable(close_method):
        return close_method(case_id, vet_name)

    # A live Streamlit session can retain a DB instance created before the new
    # close_case method was added. Use its existing SQLite connection safely.
    with db.conn:
        cur = db.conn.execute(
            "UPDATE cases SET status='closed' WHERE id=? AND status!='closed'",
            (case_id,))
        if cur.rowcount == 0:
            exists = db.conn.execute(
                "SELECT 1 FROM cases WHERE id=?", (case_id,)).fetchone()
            if not exists:
                raise KeyError(f"Case {case_id} not found")
            return False
        db.conn.execute(
            "INSERT INTO vet_actions (case_id, created_at, action, detail, vet_name) "
            "VALUES (?,?,?,?,?)",
            (case_id, time.time(), "closed", "Mortality case closed by veterinarian", vet_name))
    refresh_report = getattr(db, "_refresh_report", None)
    if callable(refresh_report):
        refresh_report(case_id)
    return True


def render_vet():
    st.subheader(t("vet_title"))
    closed_notice = st.session_state.pop("vet_case_closed_notice", None)
    if closed_notice:
        st.success(closed_notice)
    all_cases = db.list_cases()
    active_cases = [case for case in all_cases if case.get("status") != "closed"]
    closed_cases = [case for case in all_cases if case.get("status") == "closed"]
    if active_cases:
        st.markdown(f"### {t('active_mortality_cases')}")
        st.dataframe(_case_table(active_cases), use_container_width=True, hide_index=True)
        cid = st.selectbox(t("case"), [case["id"] for case in active_cases], key="vet_case")
        case = db.get_case(cid)
        st.markdown(f"**{t('case')} #{cid}** · {case.get('farm_id') or '—'} / "
                    f"{case.get('house_id') or '—'} · {t('zone')} {case.get('zone') or '—'} · "
                    f"{t('age')} {case.get('age_days') or '—'} · {t('status')} **{case.get('status')}**")
        _render_case_evidence(case)
        vet_name = st.text_input(t("veterinarian"), user["name"] if role == "vet" else "Dr. Vet")

        r1, r2 = st.columns([1, 2])
        if r1.button("🔍 " + t("review_case"), use_container_width=True):
            st.success(vet.review_case(db, cid, vet_name)); st.rerun()
        exam = r2.text_input(t("exam_findings"), label_visibility="collapsed", placeholder=t("exam_findings"))
        if r1.button("🩺 " + t("record_examination"), use_container_width=True) and exam:
            st.success(vet.record_examination(db, cid, exam, vet_name)); st.rerun()

        d1, d2, d3 = st.columns(3)
        diagnosis = d1.text_input(t("diagnosis"))
        treatment = d2.text_input(t("treatment"))
        vaccination = d3.text_input(t("vaccination"))
        b1, b2, b3 = st.columns(3)
        if b1.button(t("log_diagnosis"), use_container_width=True) and diagnosis:
            db.add_action(cid, "diagnosis", diagnosis, vet_name); db.update_case(cid, status="examined"); st.rerun()
        if b2.button(t("log_treatment"), use_container_width=True) and treatment:
            db.add_action(cid, "treatment", treatment, vet_name); st.rerun()
        if b3.button(t("log_vaccination"), use_container_width=True) and vaccination:
            db.add_action(cid, "vaccination", vaccination, vet_name); st.rerun()

        f1, f2, f3 = st.columns([1.2, 1.2, 1])
        fu_when = f1.text_input(t("follow_up_when"),
                                (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d %H:%M"))
        fu_note = f2.text_input(t("follow_up_notes"))
        if f3.button("🔁 " + t("schedule_follow_up"), use_container_width=True):
            st.success(vet.schedule_follow_up(db, cid, fu_when, fu_note, vet_name)); st.rerun()
        if st.button("✅ " + t("close_case"), use_container_width=True):
            if _close_mortality_case(cid, vet_name):
                st.session_state["vet_case_closed_notice"] = t("mortality_case_closed").format(case_id=cid)
            else:
                st.session_state["vet_case_closed_notice"] = t("mortality_case_already_closed")
            st.rerun()
        _render_case_actions(cid)
    else:
        st.info(t("no_active_cases"))
    if closed_cases:
        _render_case_history(closed_cases, "vet")
    elif not active_cases:
        st.info(t("no_case_history"))


def render_env():
    st.subheader(t("env_title"))
    st.markdown(f'<p class="pg-caption">{t("env_caption")}</p>', unsafe_allow_html=True)
    st.markdown(ui.chip(t("sensor_simulated"), "warn"), unsafe_allow_html=True)
    ec = st.columns(5)
    if ec[0].button(t("spike_nh3"), use_container_width=True): sensors.trigger_anomaly("nh3", 20)
    if ec[1].button(t("spike_co2"), use_container_width=True): sensors.trigger_anomaly("co2", 3500)
    if ec[2].button(t("heat"), use_container_width=True): sensors.trigger_anomaly("temp", 6)
    if ec[3].button(t("cold"), use_container_width=True): sensors.trigger_anomaly("temp", -6)
    if ec[4].button(t("clear"), use_container_width=True): sensors.clear_anomalies()

    @st.fragment(run_every=1.5)
    def env_view():
        r = sensors.read(); alerts = sensors.evaluate(r); db.log_sensor(r, alerts)
        st.session_state.sensor_hist.append(
            {"t": datetime.now().strftime("%H:%M:%S"), "temp_c": r.temp_c,
             "humidity": r.humidity, "co2_ppm": r.co2_ppm, "nh3_ppm": r.nh3_ppm})
        st.session_state.sensor_hist = st.session_state.sensor_hist[-120:]
        tband = target_temp_band(pipe.s.flock_age_days)
        m = st.columns(4)
        m[0].metric(t("temp"), r.temp_c, f"{t('target')} {tband[0]}–{tband[1]}", delta_color="off")
        m[1].metric(t("humidity"), r.humidity, f"{t('target')} 50–70", delta_color="off")
        m[2].metric(t("co2"), int(r.co2_ppm), f"{t('limit')} 3000", delta_color="off")
        m[3].metric(t("nh3"), r.nh3_ppm, f"{t('limit')} 20", delta_color="off")
        if alerts:
            for a in alerts:
                (st.error if a.severity == "alarm" else st.warning)(f"{a.severity.upper()}: {a.message}")
        else:
            st.success(t("env_ok"))
        if st.session_state.sensor_hist:
            dh = pd.DataFrame(st.session_state.sensor_hist).set_index("t")
            g1, g2 = st.columns(2)
            g1.line_chart(dh[["temp_c", "humidity"]], height=220)
            g2.line_chart(dh[["co2_ppm", "nh3_ppm"]], height=220)
    env_view()


def render_dash():
    st.subheader(t("dash_title"))
    last = st.session_state.last_result
    k = st.columns(4)
    k[0].metric(t("current_count"), last.count if last else "—")
    k[1].metric(t("open_cases"), sum(1 for case in db.list_cases() if case.get("status") != "closed"))
    k[2].metric(t("total_cases"), db.count_cases())
    k[3].metric(t("flock_age_short"), f"{pipe.s.flock_age_days} d")
    if st.session_state.counts_history:
        st.markdown(f"**{t('count_suspected')}**")
        st.line_chart(pd.DataFrame(st.session_state.counts_history).set_index("t")[["count", "suspected"]], height=240)
    allc = db.list_cases()
    if allc:
        st.markdown(f"**{t('by_zone')}**")
        st.bar_chart(pd.DataFrame(allc).groupby("zone").size().rename("cases"), height=220)


# --------------------------------------------------------------------- role-based tabs
RENDER = {"live": render_live, "cases": render_cases, "vet": render_vet, "env": render_env,
          "dash": render_dash}
NAV = {"live": "nav_live", "cases": "nav_cases", "vet": "nav_vet", "env": "nav_env",
       "dash": "nav_dash"}

allowed = [page for page in auth.allowed_tabs(role) if page in RENDER and page in NAV]
if not allowed:
    allowed = ["live"]
nav_key = f"workspace_nav_{role}"
if st.session_state.get(nav_key) not in allowed:
    st.session_state[nav_key] = allowed[0]
selected_page = st.radio(
    t("workspace_navigation"), allowed, format_func=lambda key: t(NAV[key]),
    horizontal=True, label_visibility="collapsed", key=nav_key,
)
RENDER[selected_page]()
