import os
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import av
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

# Optional HEIC/HEIF support. Install pillow-heif to enable it.
try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF_SUPPORT = True
except ImportError:
    HEIF_SUPPORT = False


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env", override=False)

YOLOV5_DIR = Path(
    os.getenv("YOLOV5_DIR", r"C:\Users\DEll\yolov5")
).expanduser()

MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        str(APP_DIR / "artifacts" / "yolov5s.pt"),
    )
).expanduser()

MONGODB_URI = os.getenv("MONGODB_URI", "").strip()
DB_NAME = os.getenv("MONGODB_DATABASE", "drone_surveillance").strip()
COLLECTION_NAME = os.getenv("MONGODB_COLLECTION", "detection_logs").strip()

MAX_UPLOAD_MB = 30

st.set_page_config(
    page_title="Drone Surveillance AI",
    page_icon="🚁",
    layout="wide",
)


# --------------------------------------------------
# 2. Load YOLOv5 model once
# --------------------------------------------------
@st.cache_resource(show_spinner="Loading YOLOv5 model...")
def load_model():
    if not YOLOV5_DIR.exists():
        raise FileNotFoundError(f"YOLOv5 repository not found: {YOLOV5_DIR}")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model weights not found: {MODEL_PATH}")

    model = torch.hub.load(
        repo_or_dir=str(YOLOV5_DIR),
        model="custom",
        path=str(MODEL_PATH),
        source="local",
    )
    model.to("cpu")
    model.eval()
    model.conf = 0.25
    return model


# --------------------------------------------------
# 3. MongoDB connection
# --------------------------------------------------
@st.cache_resource
def get_mongo_client():
    if not MONGODB_URI:
        return None, "MongoDB URI is not configured in the .env file."

    try:
        client = MongoClient(
            MONGODB_URI,
            serverSelectionTimeoutMS=7000,
            connectTimeoutMS=7000,
        )
        client.admin.command("ping")
        return client, "MongoDB Atlas connected successfully."
    except PyMongoError as exc:
        return None, f"MongoDB connection failed: {exc}"


def get_collection():
    client, message = get_mongo_client()
    if client is None:
        return None, message
    return client[DB_NAME][COLLECTION_NAME], message


def save_detection_record(record):
    """Save a detection record, returning (success, message)."""
    collection, message = get_collection()
    if collection is None:
        return False, message

    try:
        collection.insert_one(record)
        return True, "Detection history saved to MongoDB Atlas."
    except PyMongoError as exc:
        return False, f"Could not save detection history: {exc}"


# --------------------------------------------------
# 4. Live webcam processor
# --------------------------------------------------
class YOLOVideoProcessor(VideoProcessorBase):
    def __init__(self, model, confidence=0.25):
        self.model = model
        self.confidence = float(confidence)
        self.lock = threading.Lock()

        self.total_detections = 0
        self.class_counts = Counter()
        self.last_detections = []
        self.inference_ms = 0.0
        self.fps = 0.0
        self.last_frame_time = time.perf_counter()

    def recv(self, frame):
        image_bgr = frame.to_ndarray(format="bgr24")
        start_time = time.perf_counter()

        try:
            with self.lock:
                self.model.conf = self.confidence
                results = self.model(image_bgr, size=640)

            self.inference_ms = (time.perf_counter() - start_time) * 1000.0

            now = time.perf_counter()
            elapsed = now - self.last_frame_time
            self.last_frame_time = now
            self.fps = 1.0 / elapsed if elapsed > 0 else 0.0

            detections_df = results.pandas().xyxy[0]
            counts = Counter()
            latest = []

            for _, row in detections_df.iterrows():
                label = str(row["name"])
                score = float(row["confidence"])
                counts[label] += 1
                latest.append(
                    {
                        "Object": label,
                        "Confidence": round(score, 3),
                    }
                )

            self.class_counts = counts
            self.last_detections = latest
            self.total_detections = len(latest)

            annotated_bgr = results.render()[0]
            return av.VideoFrame.from_ndarray(annotated_bgr, format="bgr24")

        except Exception:
            # Keep the WebRTC track alive if a single frame fails.
            return av.VideoFrame.from_ndarray(image_bgr, format="bgr24")


# --------------------------------------------------
# 5. Image loading helpers
# --------------------------------------------------
def open_uploaded_image(uploaded_file):
    """
    Decode an uploaded image, apply EXIF orientation, and return RGB PIL Image.
    The uploader intentionally allows any extension so that uncommon image
    extensions are selectable; actual content is validated here.
    """
    uploaded_file.seek(0)
    image = Image.open(uploaded_file)
    image.load()
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


# --------------------------------------------------
# 6. Dashboard header and settings
# --------------------------------------------------
st.title("🚁 Real-Time Drone Surveillance")
st.caption("AI-powered object detection using YOLOv5, Streamlit, and MongoDB Atlas.")

with st.sidebar:
    st.header("Settings")
    confidence = st.slider(
        "Detection confidence",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
        help="Higher values reduce low-confidence detections.",
    )
    st.info("Inference runs on the CPU.")
    st.caption("Model: YOLOv5s pretrained weights")

# --------------------------------------------------
# 7. Load model
# --------------------------------------------------
try:
    with st.spinner("Loading YOLOv5 model..."):
        model = load_model()
    model.conf = confidence
    st.success("Detection model loaded.")
except Exception as exc:
    st.error(f"Could not load the YOLOv5 model: {exc}")
    st.stop()


# --------------------------------------------------
# 8. Live webcam detection
# --------------------------------------------------
st.divider()
st.header("📹 Live Webcam Surveillance")
st.write("Click **START** to begin live detection. Allow browser camera permission if prompted.")

left, center, right = st.columns([1, 2, 1])
with center:
    ctx = webrtc_streamer(
        key="drone-live-webcam",
        video_processor_factory=lambda: YOLOVideoProcessor(model, confidence),
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
        video_html_attrs={
            "style": {
                "width": "480px",
                "max-width": "100%",
                "height": "auto",
                "margin": "0 auto",
                "border-radius": "10px",
            },
            "controls": True,
            "autoPlay": True,
            "playsInline": True,
        },
    )

st.caption("Click START to begin and STOP to end live detection.")


@st.fragment(run_every="1s")
def show_live_statistics():
    processor = ctx.video_processor

    if processor is None:
        st.info("Start the webcam to display live statistics.")
        return

    st.subheader("📊 Live Detection Statistics")
    col1, col2, col3 = st.columns(3)
    col1.metric("Objects in Latest Frame", processor.total_detections)
    col2.metric("Inference Time", f"{processor.inference_ms:.1f} ms")
    col3.metric("Estimated FPS", f"{processor.fps:.1f}")

    counts = dict(processor.class_counts)
    detections = list(processor.last_detections)

    if counts:
        st.write("**Detected object counts**")
        st.bar_chart(
            pd.DataFrame(list(counts.items()), columns=["Object", "Count"]).set_index("Object")
        )
    else:
        st.info("No objects detected in the latest frame.")

    if detections:
        st.write("**Latest detection details**")
        st.dataframe(pd.DataFrame(detections), use_container_width=True)

    # Save a summary at most once every 5 seconds while detections are present.
    if detections:
        now = time.monotonic()
        last_saved = st.session_state.get("last_live_save_time", 0.0)

        if now - last_saved >= 5:
            record = {
                "timestamp": datetime.now(timezone.utc),
                "source_type": "live_webcam",
                "model": "YOLOv5s pretrained",
                "confidence_threshold": float(confidence),
                "total_objects": len(detections),
                "class_counts": counts,
                "detections": [
                    {
                        "class": item["Object"],
                        "confidence": float(item["Confidence"]),
                    }
                    for item in detections
                ],
            }
            success, message = save_detection_record(record)
            if success:
                st.session_state["last_live_save_time"] = now
                st.caption(message)
            else:
                st.warning(f"Live history is not being saved: {message}")


show_live_statistics()


# --------------------------------------------------
# 9. Image upload detection
# --------------------------------------------------
st.divider()
st.header("🖼️ Image Upload Detection")
st.write(
    "Choose an image file. The file picker allows any extension so uncommon "
    "extensions can be selected; the app then checks whether the file is a readable image."
)
st.caption(
    "Supported by default: JPG, JPEG, PNG, WEBP, BMP, TIFF, GIF (first frame), "
    "and other formats supported by Pillow. HEIC/HEIF requires pillow-heif."
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=None,  # Do not filter file extensions in the browser's file picker.
    key="image_uploader",
    max_upload_size=MAX_UPLOAD_MB,
    help=f"Maximum upload size: {MAX_UPLOAD_MB} MB. Non-image files will be rejected after selection.",
)

if uploaded_file is not None:
    if uploaded_file.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"File is too large. Please upload an image smaller than {MAX_UPLOAD_MB} MB.")
    else:
        try:
            image = open_uploaded_image(uploaded_file)
            st.success(
                f"Image loaded: {uploaded_file.name} — "
                f"{image.width} × {image.height} pixels"
            )

            original_col, result_col = st.columns(2)
            with original_col:
                st.subheader("Original image")
                st.image(image, use_container_width=True)

            if st.button("Run Object Detection", type="primary", key="run_image_detection"):
                try:
                    with st.spinner("Detecting objects..."):
                        model.conf = float(confidence)
                        results = model(image)
                        detections = results.pandas().xyxy[0].copy()
                        rendered_bgr = results.render()[0]
                        rendered_rgb = rendered_bgr[:, :, ::-1].copy()

                    with result_col:
                        st.subheader("Detection result")
                        st.image(
                            rendered_rgb,
                            channels="RGB",
                            use_container_width=True,
                        )

                    total = len(detections)
                    counts = Counter(detections["name"].astype(str).tolist())

                    metric1, metric2 = st.columns(2)
                    metric1.metric("Objects detected", total)
                    metric2.metric("Unique classes", len(counts))

                    st.subheader("Detection details")
                    if total:
                        display_df = detections[
                            ["name", "confidence", "xmin", "ymin", "xmax", "ymax"]
                        ].copy()
                        display_df["confidence"] = (display_df["confidence"] * 100).round(2)
                        display_df = display_df.rename(
                            columns={
                                "name": "Class",
                                "confidence": "Confidence (%)",
                                "xmin": "Left",
                                "ymin": "Top",
                                "xmax": "Right",
                                "ymax": "Bottom",
                            }
                        )
                        st.dataframe(display_df, use_container_width=True)
                        st.subheader("Object counts")
                        st.bar_chart(
                            pd.DataFrame(list(counts.items()), columns=["Object", "Count"]).set_index("Object")
                        )
                    else:
                        st.warning(
                            "No objects detected above the selected confidence threshold. "
                            "Try lowering the threshold or using a clearer image."
                        )

                    record = {
                        "timestamp": datetime.now(timezone.utc),
                        "source_type": "image_upload",
                        "filename": uploaded_file.name,
                        "model": "YOLOv5s pretrained",
                        "confidence_threshold": float(confidence),
                        "total_objects": int(total),
                        "class_counts": dict(counts),
                        "detections": [
                            {
                                "class": str(row["name"]),
                                "confidence": float(row["confidence"]),
                                "xmin": float(row["xmin"]),
                                "ymin": float(row["ymin"]),
                                "xmax": float(row["xmax"]),
                                "ymax": float(row["ymax"]),
                            }
                            for _, row in detections.iterrows()
                        ],
                    }
                    success, message = save_detection_record(record)
                    if success:
                        st.success(message)
                    else:
                        st.warning(f"Detection completed, but history was not saved: {message}")

                except Exception as exc:
                    st.error(f"Object detection failed: {exc}")

        except (UnidentifiedImageError, OSError, ValueError) as exc:
            st.error(
                "The selected file could not be decoded as an image. "
                "If it is an HEIC/HEIF photo, install pillow-heif as shown below; "
                "otherwise try opening it and exporting it as JPG or PNG."
            )
            st.caption(f"Details: {exc}")
            if Path(uploaded_file.name).suffix.lower() in {".heic", ".heif"} and not HEIF_SUPPORT:
                st.code("python -m pip install pillow-heif")
        except Exception as exc:
            st.error(f"Could not load this file: {exc}")


# --------------------------------------------------
# 10. Footer
# --------------------------------------------------
st.divider()
st.caption(
    "Prototype uses pretrained YOLOv5s general-purpose weights. "
    "Custom VisDrone training is not included. Detection is limited to classes "
    "recognized by the pretrained model."
)
