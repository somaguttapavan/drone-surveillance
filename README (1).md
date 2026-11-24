# Real-Time Drone Surveillance System

A Streamlit-based prototype for detecting objects in images and a live webcam feed using YOLOv5. Detection summaries can be stored in MongoDB Atlas.

## 1. Project overview

This project combines:

- **YOLOv5s** for object detection.
- **Streamlit** for the web dashboard.
- **streamlit-webrtc** for webcam streaming in the browser.
- **OpenCV / PyAV** for video-frame handling.
- **Pillow** for loading and converting images.
- **Pandas** for displaying detection results and charts.
- **MongoDB Atlas** for storing image and live-webcam detection history.
- **python-dotenv** for reading configuration from a `.env` file.

### What the app can do

1. Load the YOLOv5s model from a local YOLOv5 repository and local weights file.
2. Run object detection on a webcam stream.
3. Display live object counts, inference time, and estimated FPS.
4. Accept uploaded files without filtering by file extension, then attempt to decode them as images.
5. Display an annotated image, detected classes, confidence values, bounding boxes, and object-count chart.
6. Save image-detection records to MongoDB Atlas.
7. Save a live-webcam summary approximately every five seconds when detections are present and MongoDB is connected.

> **Important limitation:** The current `artifacts/yolov5s.pt` file is described by the app as pretrained YOLOv5s general-purpose weights. It is not a custom-trained VisDrone model. Detection is limited to classes supported by the weights.

---

## 2. Project structure

The expected layout is:

```text
DroneSurveillanceProject/
├── app.py
├── .env
├── .venv/
└── artifacts/
    └── yolov5s.pt

C:/Users/DEll/yolov5/
└── YOLOv5 repository files
```

- `app.py`: Streamlit dashboard, webcam processor, image detection, and MongoDB logging.
- `.env`: Local configuration values. Do not commit or share this file.
- `.venv/`: Python virtual environment.
- `artifacts/yolov5s.pt`: Model weights used by the app.
- `C:\Users\DEll\yolov5`: Local YOLOv5 repository loaded by `torch.hub`.

---

## 3. Requirements

The app is intended to run on Windows with Python and a working webcam.

Python packages used by the application:

- `streamlit`
- `streamlit-webrtc`
- `torch`
- `pandas`
- `Pillow`
- `av`
- `python-dotenv`
- `pymongo`

The environment previously used for this project was CPU-only. CUDA/GPU is not required, but inference may be slower on a CPU.

### Activate the existing environment

Open PowerShell:

```powershell
cd C:\Users\DEll\DroneSurveillanceProject
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can run the app using the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Install packages if needed

Run this after activating `.venv`:

```powershell
python -m pip install streamlit streamlit-webrtc torch pandas Pillow av python-dotenv pymongo
```

Do not reinstall PyTorch unnecessarily if the existing environment is working.

### Optional HEIC/HEIF support

Pillow does not necessarily decode iPhone HEIC/HEIF photos by default. To enable the optional decoder:

```powershell
python -m pip install pillow-heif
```

Restart Streamlit after installing it.

---

## 4. Configure the `.env` file

Create or edit:

`C:\Users\DEll\DroneSurveillanceProject\.env`

Use this structure, updating paths if your project is located elsewhere:

```dotenv
YOLOV5_DIR=C:\Users\DEll\yolov5
MODEL_PATH=C:\Users\DEll\DroneSurveillanceProject\artifacts\yolov5s.pt

MONGODB_URI=mongodb+srv://<database_user>:<URL_ENCODED_PASSWORD>@<your_cluster_host>/?retryWrites=true&w=majority
MONGODB_DATABASE=drone_surveillance
MONGODB_COLLECTION=detection_logs
```

Replace the placeholders with your own real MongoDB Atlas values. Do not paste the real URI or password into public code, GitHub, screenshots, or reports.

### MongoDB setup checklist

1. In MongoDB Atlas, create or identify a **Database User**.
2. Ensure its database permissions allow inserting and reading records in the target database/collection.
3. Add your current public IP to **Security / Network Access** in Atlas.
4. Use the cluster's correct connection hostname.
5. URL-encode special characters in the password, especially characters such as `@`, `#`, `/`, `:`, and `%`.
6. Confirm that the URI in `.env` is not still using a placeholder.
7. If authentication fails, reset the database user's password in Atlas and update `.env`.

Never share your password or full connection URI in chat.

### Test MongoDB independently

With `.venv` activated, run:

```powershell
python -c "from dotenv import load_dotenv; import os; from pymongo import MongoClient; load_dotenv('.env', override=True); uri=os.getenv('MONGODB_URI','').strip(); client=MongoClient(uri, serverSelectionTimeoutMS=10000); print(client.admin.command('ping')); client.close()"
```

A successful test should return a result similar to:

```text
{'ok': 1.0}
```

If this fails, diagnose the MongoDB connection before debugging app logging. Restart Streamlit after changing `.env`, because the app caches its MongoDB client.

---

## 5. Run the application

From PowerShell:

```powershell
cd C:\Users\DEll\DroneSurveillanceProject
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Streamlit normally prints a local URL such as `http://localhost:8501`. Open that address in your browser.

To stop the app, return to PowerShell and press `Ctrl+C`.

---

## 6. Using the dashboard

### A. Model loading

When the app starts, it checks that:

- The YOLOv5 repository folder exists.
- The weights file exists.
- The model can be loaded.

If model loading fails, check `YOLOV5_DIR`, `MODEL_PATH`, and the presence of the weights file.

### B. Confidence threshold

Use the sidebar slider to choose the detection confidence threshold.

- A lower threshold may show more detections, including false positives.
- A higher threshold may reduce false positives but miss objects.
- The slider does not retrain the model.

### C. Live webcam detection

1. Open the dashboard in your browser.
2. Click **START** in the webcam section.
3. Allow camera access when the browser asks.
4. Keep the webcam section open while testing.
5. Watch the annotated frames and live statistics.
6. Click **STOP** when finished.

The dashboard reports object counts for the latest processed frame, inference time, estimated FPS, and the latest detections.

Webcam access may be blocked by browser permissions or by using a non-secure remote URL. Localhost is generally suitable for local testing.

### D. Image upload and detection

1. Go to **Image Upload Detection**.
2. Select a file.
3. The app attempts to decode it as an image.
4. If it loads, check the preview and image dimensions.
5. Click **Run Object Detection**.
6. Review the annotated image, detection details, and object-count chart.

The uploader does not filter by file extension. This allows a file to be selected, but it does **not** make every file format readable. A PDF, video, arbitrary file, corrupt image, or unsupported codec will still fail image decoding.

Common formats supported by Pillow include JPG/JPEG, PNG, WEBP, BMP, and TIFF. GIF is generally loaded as a single frame by this app. HEIC/HEIF requires the optional `pillow-heif` package.

If a file is rejected:
- Check its actual file format, not only its filename extension.
- Try exporting it as JPG or PNG.
- For HEIC/HEIF, install `pillow-heif`.
- Keep uploads within the app's configured 30 MB limit.

### E. MongoDB detection history

The app attempts to save records in:

- Database: `drone_surveillance`
- Collection: `detection_logs`

Image-upload records use `source_type: "image_upload"`. Webcam summaries use `source_type: "live_webcam"`.

Records can include the timestamp, model label, confidence threshold, object count, per-class counts, and detection details. Webcam records contain the class and confidence for each current detection; image records also include bounding-box coordinates.

To verify records in Atlas, open **Browse Collections**, then select `drone_surveillance` → `detection_logs`.

If detection works but saving fails, read the MongoDB message shown in the app and test the connection independently using the command above.

---

## 7. Common problems

| Problem | Checks / next action |
|---|---|
| Model file not found | Confirm `artifacts/yolov5s.pt` exists and `MODEL_PATH` is correct. |
| YOLOv5 repository not found | Confirm `YOLOV5_DIR` points to the actual YOLOv5 folder. |
| Upload selects a file but cannot decode it | Convert to JPG/PNG; install `pillow-heif` for HEIC/HEIF. |
| No objects detected | Try a clearer image, check the confidence threshold, and remember the model's supported classes are limited. |
| Webcam does not start | Allow browser camera permission, close other apps using the camera, and test locally. |
| MongoDB URI not configured | Check that `.env` is in the project root and contains `MONGODB_URI`. |
| MongoDB authentication failed | Verify the database username/password, encode special characters, and confirm the cluster host. |
| MongoDB server selection / timeout | Check Atlas Network Access, public IP allow-list, DNS, internet access, and cluster status. |
| Streamlit changes do not appear | Save `app.py`, stop with `Ctrl+C`, and restart `streamlit run app.py`. |

---

## 8. Privacy and security

- Keep `.env` private.
- Do not commit database credentials or API keys to source control.
- If a database password has been exposed, rotate it in MongoDB Atlas.
- Restrict Atlas Network Access to the necessary IP addresses where practical.
- The app sends detection metadata to the configured MongoDB cluster. Uploaded image pixels are processed locally by the model in this app; the current logging code stores detection metadata rather than the original image file.

---

## 9. Current scope and future improvements

### Included in this prototype

- Streamlit dashboard
- YOLOv5s inference on CPU
- Webcam object detection
- Image-upload object detection
- Detection summaries and charts
- MongoDB Atlas history logging

### Not yet included or not guaranteed

- Custom-trained VisDrone weights
- Guaranteed recognition of all object types
- GPU acceleration
- Persistent storage of original uploaded images
- Production-grade authentication, access control, or deployment hardening

### Suggested next steps

1. Confirm that image uploads and MongoDB writes both work.
2. Test the app with representative drone and street images.
3. Train and evaluate a custom VisDrone model if drone-specific classes are needed.
4. Add a history page to query and filter MongoDB detection records.
5. Add export/download options and stronger application security before deployment.

---

## 10. Project summary

This project demonstrates a local real-time object-detection workflow using YOLOv5 and Streamlit, with webcam support and MongoDB Atlas metadata logging. Its accuracy depends on the selected weights, image quality, confidence threshold, and the classes the model has learned.
