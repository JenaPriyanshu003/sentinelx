<div align="center">

# 🛡️ SentinelX: Biometric Deepfake Detection Suite

**Real-Time Facial Manipulation Detection & Forensic Verification Engine**

[![Python 3.12](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Xception-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![React 19](https://img.shields.io/badge/React-19.0-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Vite](https://img.shields.io/badge/Vite-7.3-646CFF?logo=vite&logoColor=white)](https://vitejs.dev/)
[![Manifest V3](https://img.shields.io/badge/Chrome_Extension-Manifest_V3-4285F4?logo=googlechrome&logoColor=white)](https://developer.chrome.com/docs/extensions/mv3/)

</div>

---

## 📌 Overview

**SentinelX** is an AI-powered security platform designed to detect deepfakes, face swaps, GAN-generated artifacts, and synthetic facial reenactments in real time.

Built on an optimized **fine-tuned Xception neural network**, SentinelX delivers sub-second inference across images, videos, and live WebRTC/browser streams with transparent forensic rationale, continuous attention heatmaps, and biometric consistency checks.

---

## ✨ Key Capabilities

### 1. ⚡ High-Throughput Neural Inference
- **Fine-Tuned Xception Model**: Evaluates high-frequency facial manipulation artifacts, frequency noise, and boundary warping.
- **Native C++ Tensor Normalization**: Replaced PIL pipelines with native OpenCV C++ resizing and vectorized NumPy normalization (`tensor.div_(127.5).sub_(1.0)`) for a **3x–4x speedup**.
- **Batched Video Matrix**: Processes extracted keyframes in a single forward pass (`infer_batch_crops()`) under `torch.inference_mode()`, completing full video analysis in **~1.0 second**.
- **Fast Face Extraction**: Downscaled detection pyramids with upright 0° fast-path reduce per-frame face cropping from **~400ms to 4.0ms (100x speedup)**.

### 2. 🔬 Interactive Forensic Dossiers
- **Continuous Gradient Heatmaps**: Authentic Gaussian activation heatmaps rendered via OpenCV `COLORMAP_TURBO` / `COLORMAP_SUMMER`.
- **Ocular Biometrics**: Inspects corneal specular reflections, pupillary geometry, and blink dynamics.
- **Edge Blending Analysis**: Spectral examination of seam discontinuities along facial boundaries, jawline, and neck transitions.
- **Dossier Case Search**: Every scan generates a unique cryptographic Case ID (e.g., `SX-20260912-XXXXXX`) that can be searched, verified, and exported.

### 3. 🧩 Chrome Extension (Manifest V3)
- **Embedded Dashboard**: Fully bundled React interface served directly inside the browser via `chrome-extension://.../dashboard/index.html` with zero localhost dev server required.
- **Live Shield**: Automatically hooks into playing `<video>` elements on any webpage (YouTube, Google Meet, Zoom Web).
- **Full Screen / Window Mode**: Uses `getDisplayMedia` to scan any desktop window or conferencing application.

### 4. 🎨 Minimalist Security Workspace
- Professional slate/dark UI inspired by Linear and Vercel design systems.
- Immediate workspace-first layout (dropzone on the left, live classification verdict on the right).
- Full JWT authentication with persistent user scan history.

---

## 🏗️ Architecture & Project Structure

```
SentinelX/
├── backend/                          # High-Performance FastAPI Service
│   ├── core/
│   │   ├── config.py                 # Configuration & environment paths
│   │   └── security.py               # Bcrypt password hashing & JWT encoding
│   ├── db/
│   │   └── mongodb.py                # Resilient Motor async client & serializer
│   ├── ml/
│   │   ├── detector.py               # Fast face extraction & Xception inference
│   │   └── evidence.py               # Heatmaps, ocular scans & forensic reasoning
│   ├── routes/
│   │   ├── auth.py                   # /auth/register, /auth/login, /auth/me
│   │   ├── predict.py                # /predict/image, /predict/video, /predict/frame
│   │   └── forensics.py              # /history, /forensics/{case_id}
│   └── main.py                       # Application factory & CORS configuration
│
├── frontend/                         # React 19 + Vite Web Application
│   ├── src/
│   │   ├── api/client.js             # Centralized API client with timeout protection
│   │   ├── components/
│   │   │   ├── activity/             # Scan history drawer
│   │   │   ├── auth/                 # Sign in / Register modal
│   │   │   ├── common/               # Vector icons & UI components
│   │   │   ├── forensics/            # Case search hub & dossier inspection modal
│   │   │   ├── layout/               # Navbar & Footer
│   │   │   └── scanner/              # Media dropzone & verdict result cards
│   │   ├── context/AuthContext.jsx   # Global user state
│   │   └── App.jsx                   # Main workspace layout
│   └── vite.config.js                # Builds directly to extension/dashboard/
│
├── extension/                        # Chrome Extension (Manifest V3)
│   ├── dashboard/                    # Pre-compiled standalone React dashboard
│   ├── background.js                 # Service worker with dynamic API resolution
│   ├── content.js                    # Live DOM video hook & screen capture lens
│   ├── popup.html / popup.js         # Extension toolbar popup interface
│   └── manifest.json                 # Manifest V3 extension configuration
│
├── models/                           # Neural Model Weights
│   ├── xception_finetuned.pth        # Primary fine-tuned weights
│   └── xception_finetuned_backup.pth # Safety model backup
│
├── start_engine.bat                  # 1-Click Neural Engine background runner
├── start_servers.bat                 # 1-Click Full-Stack launcher (Backend + Web UI)
└── requirements.txt                  # Python dependencies
```

---

## 🚀 Getting Started

### Prerequisites
- **Python 3.12+**
- **Node.js 18+** & `npm`
- **Google Chrome** (or Chromium-based browser)

---

### Quick Launch Options

#### Option 1: Chrome Extension Mode (Recommended)
If you only want to use SentinelX through the Chrome Extension:

1. **Start the Neural Engine**:
   ```powershell
   .\start_engine.bat
   ```
2. **Load Extension in Chrome**:
   - Open `chrome://extensions/`
   - Enable **Developer mode** (top right).
   - Click **Load unpacked** and select the `extension/` folder.
   - Click **"📊 Open Dashboard"** from the extension popup to scan media.

---

#### Option 2: Full-Stack Web App
To run the full development environment with both the API and the React web server:

```powershell
.\start_servers.bat
```

- **Frontend Dashboard**: [http://127.0.0.1:5173](http://127.0.0.1:5173)
- **Backend API Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 📡 API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/predict/image` | Analyzes uploaded image file for deepfake manipulation |
| `POST` | `/predict/video` | Batched multi-frame analysis of uploaded MP4/WebM video |
| `POST` | `/predict/frame` | Sub-50ms base64 frame inference for extension lens & streams |
| `GET` | `/forensics/{case_id}` | Retrieves complete forensic report and evidence slides |
| `GET` | `/history` | Fetches historical scans for the authenticated user |
| `POST` | `/auth/register` | Registers a new account and returns JWT token |
| `POST` | `/auth/login` | Authenticates user and returns JWT token |
| `GET` | `/` | Health check and active model status |

---

## 🔒 Privacy & Security

- **Zero Video Retention**: Videos and image frames are decoded in memory, processed through vectorized tensors, and immediately released.
- **Encrypted Authentication**: Passwords hashed with `bcrypt` (12 rounds) and protected with HS256 JWT tokens.
- **Resilient Fallback**: Gracefully operates in offline/stateless mode if external databases are unreachable.

---

## 📄 License

Distributed under the **MIT License**. See `LICENSE` for details.
