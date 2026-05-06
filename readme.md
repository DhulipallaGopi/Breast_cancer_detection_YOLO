# MammoAI — Breast Cancer Detection Using YOLOv5s

> An open-source replication of Prinzi et al. (2024) with Eigen-CAM explainability, trained on CBIS-DDSM and INbreast datasets, deployed as a full-stack web application.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange) ![YOLOv5s](https://img.shields.io/badge/YOLOv5s-ultralytics-green) ![React](https://img.shields.io/badge/React-18-61DAFB) ![Node.js](https://img.shields.io/badge/Node.js-18-green) ![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📋 Table of Contents
- [Overview](#overview)
- [Results](#results)
- [Architecture](#architecture)
- [Datasets](#datasets)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Eigen-CAM](#eigen-cam)
- [Web Application](#web-application)
- [References](#references)

---

## 🔬 Overview

MammoAI is a deep learning-based mammogram analysis system that detects and localizes breast cancer lesions using **YOLOv5s**, enhanced with **Eigen-CAM** explainability for clinical interpretability.

This project replicates and extends the framework proposed in:
> Prinzi, F., Currieri, M., Gaglio, S., & Vitabile, S. (2024). *A Yolo-Based Model for Breast Cancer Detection in Mammograms.* Cognitive Computation. https://doi.org/10.1007/s12559-024-10246-0

### Key Features
- ✅ YOLOv5s object detection — simultaneous localization + classification
- ✅ Two-stage transfer learning — CBIS-DDSM → INbreast
- ✅ 5-fold stratified cross-validation on INbreast
- ✅ Eigen-CAM (gradient-free SVD explainability) — 73% FN reduction
- ✅ Recall = 1.000 across all 5 folds — zero missed malignancies
- ✅ Full-stack web app — React + Node.js + Python

---

## 📊 Results

### CBIS-DDSM (100 Epochs, T4 GPU)

| Metric | Our Result | Reference (Prinzi 2024) |
|---|---|---|
| mAP@0.5 | **0.545** | 0.498 |
| Benign AP | 0.615 | 0.361 |
| Malignant AP | 0.478 | 0.634 |
| Recall | **1.000** | 0.482 |

### INbreast 5-Fold Cross-Validation (100 Epochs, T4 GPU)

| Fold | mAP@0.5 | Benign AP | Malignant AP | Precision | Recall | ES Epoch |
|---|---|---|---|---|---|---|
| 0 | 0.625 | 0.865 | 0.373 | 0.439 | **1.000** | 68 |
| 1 | 0.627 | 0.801 | 0.447 | 0.495 | **1.000** | 55 |
| 2 | 0.611 | 0.955 | 0.268 | 0.489 | **1.000** | 27 |
| 3 | 0.605 | 0.856 | 0.335 | 0.495 | **1.000** | 42 |
| **4 ★** | **0.693** | **0.935** | **0.451** | 0.491 | **1.000** | 38 |
| **Mean** | **0.632 ± 0.032** | 0.882 | 0.375 | 0.482 | **1.000** | — |

★ Best fold — used as `BEST_MODEL_FOR_WEBSITE.pt`

### Eigen-CAM XAI Comparison (56 Lesions, 50 Images)

| Method | TP | FP | FN | FN Reduction |
|---|---|---|---|---|
| YOLO Baseline | 41 | 19 | 15 | — |
| **Eigen-CAM (Ours)** | **52** | 34 | **4** | **73% ✅** |
| Occlusion Sensitivity | 36 | 55 | 20 | — |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     WEB APPLICATION                         │
│                                                             │
│   React Frontend        Node.js Backend     Python ML       │
│   (localhost:3000)  ←→  (localhost:5000)  ←→  predict.py   │
│                                                             │
│   • Upload mammogram    • Express REST API  • YOLOv5s YOLO  │
│   • Model selector      • Multer upload     • Eigen-CAM SVD │
│   • 3-panel display     • Spawn Python      • JSON output   │
│   • Confidence %        • Serve results     • Box drawing   │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                      ML PIPELINE                            │
│                                                             │
│  CBIS-DDSM        YOLOv5s           INbreast                │
│  3,568 images →  Stage-1 Train  →  367 DICOMs               │
│  CLAHE+resize     100 epochs        5-fold CV               │
│  70/15/15 split   mAP=0.545         100 epochs each         │
│                       ↓             mAP=0.632±0.032         │
│                  Transfer           Recall=1.000            │
│                  Learning      →    Best: Fold4 mAP=0.693   │
│                       ↓                                     │
│                  Eigen-CAM                                  │
│                  SVD heatmap   →    73% FN reduction        │
└─────────────────────────────────────────────────────────────┘
```

---

## 📁 Datasets

### CBIS-DDSM
- **Source:** The Cancer Imaging Archive (TCIA) — https://www.cancerimagingarchive.net
- **Images:** 3,568 mammograms (digitized film)
- **Classes:** 2,111 benign (59.2%), 1,457 malignant (40.8%)
- **Split:** 70% train / 15% val / 15% test

### INbreast
- **Source:** Hospital de São João, Porto, Portugal
- **Images:** 367 DICOM mammograms (FFDM)
- **Classes:** ~333 benign (90.7%), ~34 malignant (9.3%)
- **Split:** Stratified 5-fold cross-validation

---

## ⚙️ Installation

### Prerequisites
- Python 3.11+
- Node.js 18+
- Git

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/mammoai.git
cd mammoai
```

### 2. Backend setup
```bash
cd backend
npm install
pip install -r requirements.txt
```

### 3. Frontend setup
```bash
cd ../frontend
npm install
```

### 4. Add model weights

Place your trained `.pt` files inside `backend/models/`:

```
backend/models/
├── BEST_MODEL_FOR_WEBSITE.pt           ← Fold 4, mAP=0.693 (primary)
└── 2_inbreast_fold1_best_100ep.pt      ← Fold 1, best malignant AP
```

> **Note:** Model weights are not included due to file size.
> Download from Google Drive or train using the steps below.

---

## 🚀 Usage

### Run locally

**Terminal 1 — Start Backend:**
```bash
cd backend
node server.js
# ✅ MammoAI Backend → http://localhost:5000
```

**Terminal 2 — Start Frontend:**
```bash
cd frontend
npm start
# ✅ React app → http://localhost:3000
```

Open **http://localhost:3000**, upload a mammogram JPG/PNG, select model, click **Run Detection**.

### API Endpoint

```
POST http://localhost:5000/api/predict
Content-Type: multipart/form-data

Fields:
  image  → mammogram file (JPG/PNG, max 20MB)
  model  → "best" or "fold1"

Response:
{
  "prediction":    "benign" | "malignant" | "no_detection",
  "confidence":    0.847,
  "detections":    1,
  "boxes":         [{ x1, y1, x2, y2, class, confidence }],
  "message":       "...",
  "original_url":  "http://localhost:5000/uploads/xxx.jpg",
  "yolo_url":      "http://localhost:5000/results/xxx_yolo.jpg",
  "heatmap_url":   "http://localhost:5000/results/xxx_heatmap.jpg"
}
```

---

## 📂 Project Structure

```
mammoai/
├── backend/
│   ├── server.js                  # Express REST API
│   ├── scripts/
│   │   └── predict.py             # YOLOv5s inference + Eigen-CAM
│   ├── models/                    # Place .pt model files here
│   ├── uploads/                   # Temporary uploaded images
│   ├── results/                   # Generated YOLO + heatmap outputs
│   ├── .env                       # Environment config
│   ├── package.json
│   └── requirements.txt
├── frontend/
│   ├── public/
│   │   └── index.html
│   ├── src/
│   │   ├── App.jsx
│   │   ├── index.js
│   │   ├── index.css
│   │   ├── components/
│   │   │   └── Navbar.jsx
│   │   └── pages/
│   │       ├── Home.jsx
│   │       ├── Detect.jsx
│   │       └── About.jsx
│   ├── .env
│   └── package.json
└── README.md
```

---

## 🧠 Methodology

### Why YOLOv5s?

| Model | Reason Rejected |
|---|---|
| Faster R-CNN | Two-stage, slow, heavy — not suitable for web deployment |
| YOLOv8 | Not used in reference paper — no direct comparison |
| SSD | Lower accuracy on small lesions |
| ResNet/VGG | Classifier only — cannot localize lesions |
| **YOLOv5s** | ✅ Single-stage, 9.1M params, fast, matches reference paper |

### Two-Stage Transfer Learning

**Stage 1 — CBIS-DDSM Pretraining:**
```
MS-COCO pretrained weights
        ↓
Train on CBIS-DDSM (100 epochs, T4 GPU)
• Adam optimizer: lr=0.001, weight_decay=0.0005
• Batch size: 16, Input: 640×640
• Early stopping: patience=20
• Augmentation: flip, rotate±20°, scale±30°, Mosaic
        ↓
Result: mAP@0.5 = 0.545  (beats reference 0.498)
```

**Stage 2 — INbreast Transfer Learning:**
```
Load CBIS-DDSM weights
        ↓
Fine-tune on each of 5 INbreast folds (100 epochs each)
• Same hyperparameters as Stage 1
• Early stopping triggered at epochs 27–68
        ↓
Mean mAP = 0.632 ± 0.032
Recall   = 1.000 on ALL 5 folds
Best     = Fold 4, mAP = 0.693
```

### Preprocessing

| Step | CBIS-DDSM | INbreast |
|---|---|---|
| Input format | JPEG / PNG | DICOM → PNG |
| Contrast enhancement | CLAHE applied | Not applied (FFDM) |
| Noise reduction | Gaussian 3×3 | Not applied |
| Resize | 640×640 Lanczos | 640×640 Lanczos |
| Label source | ROI mask files | BI-RADS scores (1–3=benign, 4–6=malignant) |
| Split strategy | 70 / 15 / 15 | 5-fold stratified CV |

---

## 🔥 Eigen-CAM

Eigen-CAM is applied after YOLO inference using a forward hook on the last Conv2d layer:

```python
# 1. Capture feature maps F — shape (C × H × W)
# 2. Reshape to matrix M — shape (C × H*W)
# 3. Apply SVD:  M = U Σ Vᵀ
# 4. Project onto first right singular vector V₁
saliency = M · V₁  →  reshape to (H × W)
# 5. Normalize to [0, 1]
# 6. Upsample to 640×640
# 7. Apply JET colormap — Red = high attention, Blue = low
# 8. Blend with original image (alpha = 0.55)
```

**Why Eigen-CAM over Grad-CAM?**

| | Grad-CAM | Eigen-CAM |
|---|---|---|
| Needs gradients | ✅ Yes | ❌ No |
| Works with YOLO NMS | ❌ Breaks | ✅ Works |
| Speed | Slow (backprop) | Fast (forward only) |
| FN reduction | Not tested | **73%** |

---

## 🌐 Web Application

### Stack
- **Frontend:** React 18, React Router v6, Axios, React-Dropzone
- **Backend:** Node.js, Express 4, Multer, UUID
- **ML Engine:** Python 3.11, ultralytics 8.4.24, PyTorch 2.0, OpenCV

### Flow
```
User uploads mammogram (JPG/PNG)
        ↓
React → POST /api/predict → Node.js
        ↓
Node.js spawns: python predict.py --image --origname --model --output
        ↓
predict.py runs YOLOv5s inference + Eigen-CAM SVD
        ↓
Saves: xxx_yolo.jpg + xxx_heatmap.jpg
Prints: JSON result to stdout
        ↓
Node.js reads JSON → sends to React
        ↓
React displays:
  📷 Original | 🎯 YOLO Detection | 🔥 Eigen-CAM
  + Prediction banner (Benign ✅ / Malignant ⚠️)
  + Confidence % + Detected regions list
```

### Environment Variables

**backend/.env**
```
PORT=5000
FRONTEND_URL=http://localhost:3000
BACKEND_URL=http://localhost:5000
```

**frontend/.env**
```
REACT_APP_API_URL=http://localhost:5000
```

---

## 🚀 Deployment

### Backend → Render.com
- Build command: `npm install && pip install -r requirements.txt`
- Start command: `node server.js`
- Set env var: `FRONTEND_URL=https://your-vercel-app.vercel.app`

### Frontend → Vercel
- Build command: `npm run build`
- Set env var: `REACT_APP_API_URL=https://your-render-app.onrender.com`

---

## 📦 Dependencies

### Python (requirements.txt)
```
ultralytics==8.4.24
torch>=2.0.0
torchvision>=0.15.0
opencv-python-headless>=4.8.0
numpy>=1.24.0
Pillow>=10.0.0
```

### Node.js (package.json)
```
express, cors, multer, uuid, dotenv
```

---

## ⚠️ Disclaimer

This project is for **research and educational purposes only**.
It is **NOT** a clinical diagnostic tool and must **NOT** be used for medical decision-making.
Always consult a qualified radiologist or oncologist for any medical decisions.

---

## 📚 References

1. Prinzi et al. (2024). A Yolo-Based Model for Breast Cancer Detection in Mammograms. *Cognitive Computation.* https://doi.org/10.1007/s12559-024-10246-0
2. Al-Antari et al. (2020). YOLO-Based Deep Learning for Breast Mass Detection. *IEEE Access*, 8, 37458–37471.
3. Muhammad et al. (2020). Eigen-CAM: Visual Explanations for Deep CNNs. *IJCNN 2020.*
4. Lee et al. (2017). Curated Breast Imaging Subset of DDSM. *Scientific Data*, 4, 170177.
5. Moreira et al. (2012). INbreast: Toward a Full-field Digital Mammographic Database. *Academic Radiology*, 19(2).
6. Tajbakhsh et al. (2016). CNNs for Medical Image Analysis. *IEEE TMI*, 35(5), 1299–1312.
7. Jocher et al. (2022). ultralytics/yolov5: v7.0. Zenodo. https://doi.org/10.5281/zenodo.7347926
8. WHO (2024). Breast Cancer Fact Sheet. https://www.who.int

---

## 📄 License

This project is licensed under the MIT License.

---

<p align="center">
  Made for B.Tech Final Year Project 2025 — Dept. of CSE (AI & ML)
  <br/>
  ⚠️ For research and educational purposes only
</p>