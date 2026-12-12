from __future__ import annotations

from datetime import datetime
from pathlib import Path
from io import BytesIO
import os
import smtplib
import tempfile
import time
import zipfile
from email.message import EmailMessage

try:
    import winsound
except ImportError:
    winsound = None
from typing import Optional

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO


APP_DIR = Path(__file__).resolve().parent
EVIDENCE_DIR = APP_DIR / "evidence"
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_OPTIONS = {
    "YOLO11 Nano": "yolo11n.pt",
    "YOLO26 Nano": "yolo26n.pt",
}

DANGEROUS_OBJECTS = {"scissors"}
ANIMALS = {
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe",
}

st.set_page_config(
    page_title="AI Home CCTV Safety Monitor",
    page_icon="📹",
    layout="wide",
)

@st.cache_resource(show_spinner="Loading YOLO model (first download may take time)...")
def load_model(model_name: str) -> YOLO:
    """Load and cache a pretrained or local Ultralytics YOLO checkpoint."""
    model_path = Path(model_name).expanduser()
    if not model_path.is_absolute() and (APP_DIR / model_path).exists():
        model_name = str(APP_DIR / model_path)
    return YOLO(model_name)

def get_secret(name: str, default: str = "") -> str:
    """Read Streamlit secrets first, then environment variables."""
    try:
        value = st.secrets.get(name, default)
    except Exception:
        value = default
    return str(value or os.getenv(name, default) or "")

def send_email_alert(alerts: list[str]) -> tuple[bool, str]:
    sender = get_secret("ALERT_EMAIL")
    password = get_secret("ALERT_PASSWORD")
    receiver = get_secret("ALERT_TO")
    if not sender or not password or not receiver:
        return False, "Email secrets are not configured. Add ALERT_EMAIL, ALERT_PASSWORD and ALERT_TO."

    message = EmailMessage()
    message["Subject"] = "AI Home CCTV Security Alert"
    message["From"] = sender
    message["To"] = receiver
    message.set_content(
        "An alert was detected by AI Home CCTV Safety Monitor.\n\n"
        + "\n".join(alerts)
        + f"\n\nTime: {datetime.now().isoformat(timespec='seconds')}"
    )
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=15) as server:
            server.login(sender, password)
            server.send_message(message)
        return True, "Email alert sent."
    except Exception as exc:
        return False, f"Email sending failed: {exc}"

def classify_label(label: str) -> Optional[str]:
    if label in DANGEROUS_OBJECTS:
        return "DANGEROUS OBJECT"
    if label in ANIMALS:
        return "ANIMAL"
    return None

def get_alerts(result, confidence_threshold: float) -> list[str]:
    alerts: set[str] = set()
    if result.boxes is None:
        return []
    names = result.names
    for box in result.boxes:
        score = float(box.conf[0].item())
        if score < confidence_threshold:
            continue
        class_id = int(box.cls[0].item())
        label = str(names[class_id]).lower()
        category = classify_label(label)
        if category:
            alerts.add(f"{category}: {label}")
    return sorted(alerts)

def draw_filtered_detections(frame, result, confidence_threshold):
    annotated = frame.copy()

    if result.boxes is None:
        return annotated

    for box in result.boxes:
        score = float(box.conf[0].item())

        if score < confidence_threshold:
            continue

        class_id = int(box.cls[0].item())
        label = str(result.names[class_id]).lower()

        category = classify_label(label)

        if category is None:
            continue

        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        color = (
            (0, 0, 255)
            if category == "DANGEROUS OBJECT"
            else (0, 255, 0)
        )

        text = f"{category}: {label} {score:.2f}"

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            annotated,
            text,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    return annotated

def predict_one(model: YOLO, frame: np.ndarray, confidence: float):
    started = time.perf_counter()
    result = model.predict(frame, conf=confidence, verbose=False)[0]
    elapsed = max(time.perf_counter() - started, 1e-6)
    return result, elapsed

def save_evidence(frame: np.ndarray, alerts: list[str]) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    image_path = EVIDENCE_DIR / f"alert_{stamp}.jpg"
    if not cv2.imwrite(str(image_path), frame):
        raise OSError(f"Could not save evidence image: {image_path}")
    with (EVIDENCE_DIR / "alerts.log").open("a", encoding="utf-8") as log:
        log.write(
            f"{datetime.now().isoformat(timespec='seconds')} | "
            f"{', '.join(alerts)} | {image_path.name}\n"
        )
    return image_path

def make_evidence_zip() -> bytes:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in EVIDENCE_DIR.iterdir():
            if path.is_file():
                archive.write(path, arcname=path.name)
    buffer.seek(0)
    return buffer.getvalue()

def play_alert_sound() -> None:
    """Play a short Windows alert sound when winsound is available."""
    if winsound is not None:
        try:
            winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
        except RuntimeError:
            pass

def display_alerts(alerts: list[str]) -> None:
    if alerts:
        st.error("🚨 Alert: " + " | ".join(alerts))
    else:
        st.success("No configured animal/danger alert detected in this frame.")

def process_capture(
    capture: cv2.VideoCapture,
    model: YOLO,
    confidence: float,
    max_seconds: Optional[int],
    email_enabled: bool,
    email_cooldown: int,
    evidence_cooldown: int,
) -> tuple[int, int]:

    frame_slot = st.empty()
    alert_slot = st.empty()
    status_slot = st.empty()
    progress_slot = st.empty()

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    started = time.monotonic()
    last_email = 0.0
    last_evidence = 0.0
    last_alarm = 0.0

    frames_processed = 0
    alert_frames = 0

    try:
        while capture.isOpened():

            # Optional time limit (None = unlimited)
            if (
                max_seconds is not None
                and time.monotonic() - started >= max_seconds
            ):
                status_slot.info("Monitoring time limit reached.")
                break

            ok, frame = capture.read()

            if not ok:
                break

            frames_processed += 1

            result, inference_seconds = predict_one(
                model, frame, confidence
            )

            alerts = get_alerts(result, confidence)

            # Only dangerous objects and animals get bounding boxes
            annotated = draw_filtered_detections(
                frame, result, confidence
            )

            now = time.monotonic()

            if alerts:
                alert_frames += 1
                alert_slot.error("🚨 " + " | ".join(alerts))

                if now - last_alarm >= 3:
                    play_alert_sound()
                    last_alarm = now

                if now - last_evidence >= evidence_cooldown:
                    try:
                        saved = save_evidence(annotated, alerts)
                        last_evidence = now
                        status_slot.warning(
                            f"Evidence saved: {saved.name}"
                        )
                    except OSError as exc:
                        status_slot.error(str(exc))

                if email_enabled and now - last_email >= email_cooldown:
                    sent, message = send_email_alert(alerts)
                    last_email = now

                    if sent:
                        status_slot.success(message)
                    else:
                        status_slot.warning(message)

            else:
                alert_slot.success(
                    "No dangerous objects or animals detected."
                )

            frame_slot.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                channels="RGB",
                use_container_width=True,
            )

            elapsed = max(time.monotonic() - started, 1e-6)
            fps = frames_processed / elapsed

            if total_frames > 0:
                progress_slot.progress(
                    min(frames_processed / total_frames, 1.0),
                    text=f"Processed {frames_processed}/{total_frames} frames"
                )
            else:
                status_slot.info(
                    f"Live monitoring | Frames: {frames_processed} | FPS: {fps:.1f}"
                )

        if total_frames > 0 and frames_processed >= total_frames:
            status_slot.success("Complete video processed successfully.")

        elif frames_processed == 0:
            status_slot.error(
                "No frames received. Check camera or video source."
            )

        else:
            status_slot.info(
                "Monitoring stopped or video source disconnected."
            )

    finally:
        capture.release()

    return frames_processed, alert_frames


def image_to_bgr(uploaded_image) -> np.ndarray:
    data = np.frombuffer(uploaded_image.getvalue(), dtype=np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not read this image. Try JPG or PNG.")
    return frame


def render_evidence() -> None:
    st.divider()
    st.subheader("📁 Saved Evidence")
    evidence_files = sorted(
        EVIDENCE_DIR.glob("alert_*.jpg"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not evidence_files:
        st.caption("No evidence images saved yet.")
        return
    st.write(f"Saved evidence images: {len(evidence_files)}")
    with st.expander("Show latest evidence images"):
        for path in evidence_files[:10]:
            st.image(str(path), caption=path.name, use_container_width=True)
    st.download_button(
        "⬇ Download evidence ZIP",
        data=make_evidence_zip(),
        file_name="cctv_evidence.zip",
        mime="application/zip",
    )

def main() -> None:

    st.title("📹 AI-Based Home CCTV Detection System")
    st.caption(
        "AI-powered Image, Video and Live CCTV Detection "
        "using YOLO11n and YOLO26n."
    )

    with st.sidebar:

        st.header("⚙️ Detection Settings")

        selected_label = st.selectbox(
            "Select YOLO Model",
            list(MODEL_OPTIONS.keys())
        )

        selected_model_name = MODEL_OPTIONS[selected_label]

        confidence = st.slider(
            "Minimum Confidence",
            min_value=0.10,
            max_value=0.95,
            value=0.35,
            step=0.05
        )

        st.caption(
            f"Selected Model: `{selected_model_name}`"
        )

        st.divider()

        email_enabled = st.toggle(
            "Enable Email Alerts",
            value=False
        )

        email_cooldown = st.number_input(
            "Email Cooldown (seconds)",
            min_value=30,
            max_value=3600,
            value=60,
            step=30,
            disabled=not email_enabled
        )

        evidence_cooldown = st.number_input(
            "Evidence Capture Cooldown (seconds)",
            min_value=3,
            max_value=300,
            value=10,
            step=1
        )

    try:

        model = load_model(selected_model_name)

    except Exception as exc:

        st.error(
            f"Could not load YOLO model: {exc}"
        )

        st.info(
            "Run: python -m pip install -U ultralytics"
        )

        return

    tab_image, tab_video, tab_live, tab_compare = st.tabs(
        [
            "🖼️ Image Detection",
            "🎬 Video Detection",
            "📹 Live CCTV",
            "⚖️ Model Comparison"
        ]
    )

    with tab_image:

        st.subheader("🖼️ Image Detection")

        image_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png"],
            key="image_upload"
        )

        if image_file is not None:

            if st.button(
                "🔍 Detect Objects",
                type="primary",
                key="image_detect"
            ):

                try:

                    frame = image_to_bgr(image_file)

                    result, elapsed = predict_one(
                        model,
                        frame,
                        confidence
                    )

                    annotated = result.plot()

                    left, right = st.columns(2)

                    with left:

                        st.image(
                            cv2.cvtColor(
                                frame,
                                cv2.COLOR_BGR2RGB
                            ),
                            caption="Original Image",
                            use_container_width=True
                        )

                    with right:

                        st.image(
                            cv2.cvtColor(
                                annotated,
                                cv2.COLOR_BGR2RGB
                            ),
                            caption=f"{selected_label} Detection",
                            use_container_width=True
                        )

                    st.metric(
                        "Inference Time",
                        f"{elapsed:.3f} seconds"
                    )

                    alerts = get_alerts(
                        result,
                        confidence
                    )

                    display_alerts(alerts)

                    if alerts:

                        saved = save_evidence(
                            annotated,
                            alerts
                        )

                        st.success(
                            f"Evidence Saved: {saved.name}"
                        )

                    else:

                        st.info(
                            "No security alert detected."
                        )

                except Exception as exc:

                    st.exception(exc)

    with tab_video:

        st.subheader("🎬 CCTV Video Detection")

        video_file = st.file_uploader(
            "Upload CCTV Video",
            type=["mp4", "avi", "mov", "mkv"],
            key="video_upload"
        )

        if video_file is not None:

            st.video(video_file)

        if st.button(
            "▶ Start Video Detection",
            type="primary",
            key="video_start"
        ):

            if video_file is None:

                st.warning(
                    "Please upload a video first."
                )

            else:

                capture = None
                temp_path = None

                try:

                    suffix = (
                        Path(video_file.name).suffix
                        or ".mp4"
                    )

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=suffix
                    ) as temp_file:

                        temp_file.write(
                            video_file.getbuffer()
                        )

                        temp_path = Path(
                            temp_file.name
                        )

                    capture = cv2.VideoCapture(
                        str(temp_path)
                    )

                    if not capture.isOpened():

                        st.error(
                            "Could not open video file."
                        )

                    else:

                        st.success(
                            f"Detection Started: {selected_label}"
                        )

                        frames, alert_frames = process_capture(
                            capture,
                            model,
                            confidence,
                            None,
                            email_enabled,
                            int(email_cooldown),
                            int(evidence_cooldown)
                        )

                        col1, col2 = st.columns(2)

                        col1.metric(
                            "Frames Processed",
                            frames
                        )

                        col2.metric(
                            "Frames With Alerts",
                            alert_frames
                        )

                        st.success(
                            "Video Detection Completed."
                        )

                except Exception as exc:

                    st.error(
                        f"Video Detection Error: {exc}"
                    )

                finally:

                    if capture is not None:

                        capture.release()

                    if temp_path is not None:

                        temp_path.unlink(
                            missing_ok=True
                        )

    with tab_live:

        st.subheader("📹 Live CCTV Monitoring")

        st.info(
            "Live CCTV monitoring continues until "
            "the detection process is stopped."
        )

        source_type = st.radio(
            "Select Camera Source",
            [
                "Local webcam",
                "IP camera / RTSP URL"
            ],
            horizontal=True,
            key="live_source_type"
        )

        camera_url = ""

        if source_type == "IP camera / RTSP URL":

            camera_url = st.text_input(
                "IP Camera RTSP URL",
                type="password",
                placeholder=(
                    "rtsp://username:password@camera-ip:554/stream"
                ),
                key="live_camera_url"
            )

        st.caption(
            f"Model: {selected_model_name} | "
            f"Confidence: {confidence:.2f}"
        )

        st.warning(
            "Ensure your camera is connected before starting."
        )

        if st.button(
            "▶ Start Live Monitoring",
            type="primary",
            key="live_start"
        ):

            if (
                source_type == "IP camera / RTSP URL"
                and not camera_url.strip()
            ):

                st.warning(
                    "Please enter IP camera RTSP URL."
                )

            else:

                capture = None

                try:

                    camera_source = (
                        0
                        if source_type == "Local webcam"
                        else camera_url.strip()
                    )

                    capture = cv2.VideoCapture(
                        camera_source
                    )

                    if not capture.isOpened():

                        st.error(
                            "Camera connection failed. "
                            "Check camera permissions, "
                            "RTSP URL and network."
                        )

                    else:

                        st.success(
                            f"Live Monitoring Started: {selected_label}"
                        )

                        frames, alert_frames = process_capture(
                            capture=capture,
                            model=model,
                            confidence=confidence,
                            max_seconds=None,
                            email_enabled=email_enabled,
                            email_cooldown=int(email_cooldown),
                            evidence_cooldown=int(evidence_cooldown)
                        )

                        col1, col2 = st.columns(2)

                        col1.metric(
                            "Frames Processed",
                            frames
                        )

                        col2.metric(
                            "Frames With Alerts",
                            alert_frames
                        )

                        st.success(
                            "Live CCTV Monitoring Stopped."
                        )

                except Exception as exc:

                    st.error(
                        f"Live CCTV Error: {exc}"
                    )

                finally:

                    if capture is not None:

                        capture.release()

    with tab_compare:

        st.subheader(
            "⚖️ YOLO11n vs YOLO26n Comparison"
        )

        st.write(
            "Compare both YOLO models on the same image "
            "using the same confidence threshold."
        )

        compare_file = st.file_uploader(
            "Upload Image for Model Comparison",
            type=["jpg", "jpeg", "png"],
            key="compare_upload"
        )

        if compare_file is not None:

            if st.button(
                "⚖️ Compare Both Models",
                type="primary",
                key="compare_run"
            ):

                try:

                    frame = image_to_bgr(
                        compare_file
                    )

                    comparison_results = {}

                    total_models = len(
                        MODEL_OPTIONS
                    )

                    progress = st.progress(
                        0,
                        text="Loading YOLO models..."
                    )

                    for index, (
                        label,
                        checkpoint
                    ) in enumerate(
                        MODEL_OPTIONS.items(),
                        start=1
                    ):

                        compare_model = load_model(
                            checkpoint
                        )

                        result, elapsed = predict_one(
                            compare_model,
                            frame,
                            confidence
                        )

                        comparison_results[label] = {

                            "result": result,

                            "elapsed": elapsed,

                            "alerts": get_alerts(
                                result,
                                confidence
                            ),

                            "count": (
                                len(result.boxes)
                                if result.boxes is not None
                                else 0
                            )
                        }

                        progress.progress(
                            index / total_models,
                            text=f"Finished {label}"
                        )

                    progress.empty()

                    cols = st.columns(
                        total_models
                    )

                    for col, label in zip(
                        cols,
                        MODEL_OPTIONS.keys()
                    ):

                        data = comparison_results[
                            label
                        ]

                        with col:

                            st.markdown(
                                f"### {label}"
                            )

                            st.caption(
                                MODEL_OPTIONS[label]
                            )

                            plotted = data["result"].plot()

                            st.image(
                                cv2.cvtColor(
                                    plotted,
                                    cv2.COLOR_BGR2RGB
                                ),
                                use_container_width=True
                            )

                            st.metric(
                                "Inference Time",
                                f"{data['elapsed']:.3f} sec"
                            )

                            st.metric(
                                "Detected Objects",
                                data["count"]
                            )

                            st.caption(
                                "Alerts: "
                                + (
                                    ", ".join(data["alerts"])
                                    if data["alerts"]
                                    else "None"
                                )
                            )

                    faster = min(
                        comparison_results,
                        key=lambda name: comparison_results[
                            name
                        ]["elapsed"]
                    )

                    st.info(
                        f"Faster Model on this image: {faster}"
                    )

                    st.caption(
                        "Speed can vary depending on hardware, "
                        "model warm-up and image size."
                    )

                except Exception as exc:

                    st.exception(exc)

    render_evidence()

    st.divider()

    st.caption(
        "AI-Based Home CCTV Image Detection System | "
        "Powered by Ultralytics YOLO"
    )

    st.warning(
        "Security Note: Pretrained COCO models do not "
        "recognize every dangerous object. Knife and gun "
        "detection require suitable custom-trained weights. "
        "AI predictions can produce false positives and "
        "false negatives. Do not use this demo as the sole "
        "security system."
    )

if __name__ == "__main__":

    main()
