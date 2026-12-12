# 📹 AI-Based Home CCTV Image Detection System

An AI-powered Home CCTV Monitoring System built using Python, Streamlit, OpenCV and Ultralytics YOLO11n / YOLO26n.

The system detects configured dangerous objects and animals from images, videos and live CCTV camera streams.

## 🚀 Features

- Image Object Detection
- CCTV Video Detection
- Live Webcam Monitoring
- IP Camera / RTSP Support
- YOLO11n and YOLO26n Model Selection
- YOLO Model Comparison
- Adjustable Confidence Threshold
- Automatic Evidence Image Saving
- Email Security Alerts
- Audio Alert (Windows)
- Evidence ZIP Download
- Real-Time Detection Statistics

## 🛠️ Technologies Used

- Python
- Streamlit
- OpenCV
- NumPy
- Ultralytics YOLO11
- Ultralytics YOLO26
- PyTorch

## 📁 Project Structure

```text
AI-Based-Home-CCTV-Image-Detection-System/
│
├── .streamlit/
│   ├── secrets.toml.example
│
├── evidence/
│
├── app.py
│
├── requirements.txt
│
├── README.md
│
├── .gitignore
│
├── yolo11n.pt
│
└── yolo26n.pt
```

YOLO model weights can also be downloaded automatically on first use.

## ⚙️ Installation

### Step 1: Clone Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open Project Folder

```bash
cd AI-Based-Home-CCTV-Image-Detection-System
```

### Step 3: Create Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate Virtual Environment

Windows:

```powershell
venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 6: Run Application

```bash
python -m streamlit run app.py
```

Application URL:

```text
http://localhost:8501
```

## 🤖 YOLO Models

The application supports:

| Model | Checkpoint |
|---|---|
| YOLO11 Nano | yolo11n.pt |
| YOLO26 Nano | yolo26n.pt |

Both models can be selected from the application sidebar.

## 📷 Detection Modes

### 1. Image Detection
Upload an image and detect supported objects.

### 2. Video Detection
Upload CCTV videos in MP4, AVI, MOV or MKV format.

### 3. Live CCTV Monitoring
Monitor a local webcam or connect an IP camera using an RTSP URL.

### 4. Model Comparison
Compare YOLO11n and YOLO26n on the same image.

## 🚨 Security Alerts

The application supports:

- Dangerous object alerts
- Animal detection alerts
- Audio notifications on Windows
- Email notifications
- Automatic evidence image capture

The current configuration flags scissors as a dangerous object and supports the configured animal classes.

Additional dangerous-object classes, such as knives and guns, require suitable custom-trained model weights and corresponding class configuration.

## 📧 Email Alert Configuration

Create:

```text
.streamlit/secrets.toml
```

Add:

```toml
ALERT_EMAIL = "your_email@gmail.com"
ALERT_PASSWORD = "your_app_password"
ALERT_TO = "receiver@gmail.com"
```

Use a Gmail App Password rather than your normal Gmail password.

Never upload `secrets.toml` or email credentials to GitHub.

## 📂 Evidence Management

Detected security events can generate evidence images.

Evidence is stored in:

```text
evidence/
```

The application also supports downloading saved evidence as a ZIP archive.

## 🌐 Deployment

The application can be deployed using a Streamlit-compatible hosting platform.

For deployment:

1. Upload the project to GitHub.
2. Install dependencies using requirements.txt.
3. Configure email credentials using hosting-platform secrets.
4. Deploy app.py.

Note: Local webcam access generally requires running the application on the computer connected to the camera. Remote deployment requires a reachable IP camera stream or another supported video source.

## ⚠️ Disclaimer

This project is developed for educational and demonstration purposes.

Pretrained models may produce false-positive and false-negative detections. The system should not be used as the sole security solution.

## 👨‍💻 Project

**Project Title:** AI-Based Home CCTV Image Detection System for Dangerous Objects & Animals

**Framework:** Streamlit

**Language:** Python

**AI Model:** Ultralytics YOLO11n and YOLO26n
