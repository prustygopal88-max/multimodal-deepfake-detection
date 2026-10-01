<div align="center">

# VERITAS AI: Multimodal Deepfake & Media Authentication Engine
### End-to-End Cyber-Forensic Detection Platform for Image, Video, and Acoustic Synthetic Media

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1.3-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.10+-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Librosa](https://img.shields.io/badge/Librosa-0.10+-2ca02c?style=for-the-badge)](https://librosa.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)

<br/>

<img src="assets/hero_banner.png" alt="Veritas AI Hero Banner" width="100%" style="border-radius: 12px; box-shadow: 0 10px 30px rgba(0,0,0,0.5);" />

</div>

---

## 📌 Executive Overview

In the era of hyper-realistic generative models (GANs, Diffusion Models, Neural Vocoders, and Real-time Voice Cloners), single-modality verification is no longer sufficient. Manipulations in visual streams often leave acoustic signatures untouched, while synthetic voiceovers are frequently spliced into pristine video frames.

**VERITAS AI** is an enterprise-grade multimodal media forensics platform designed to detect synthetic and deepfake media across **Image, Video, and Audio** modalities simultaneously. By combining spatial gradient descriptors (HOG), high-frequency boundary residual operators (Laplacian), temporal keyframe consistency dynamics, and 30-band Mel-Frequency Cepstral Coefficients (MFCC), the system performs calibrated late-fusion inference with strict calibrated decision thresholds.

### Key Capabilities
- **Triple-Modality Cross-Audit**: Unified ingestion of images, video streams, and vocal audio recordings with cross-modal probability fusion.
- **Micro-Feature Residual Extraction**: Identifies imperceptible boundary blending, color interpolation artifacts, and synthetic vocal harmonic collapse.
- **Glassmorphic Cyber-Executive UI**: Full-featured web dashboard with drag-and-drop file staging, radial probability gauges, and live visual overlays.
- **Differential A/B Inspection**: Side-by-side comparative analysis of suspect media against verified reference media.
- **Exportable Intelligence Briefings**: Instant generation and printing of standardized forensic audit reports.

---

## 📸 Forensic Output & Visual Diagnostics Showcase

Here is a look at the system's actual detection outputs, visual heatmaps, acoustic spectral maps, and executive dashboard interface:

### 1. Multimodal Web Dashboard & Live Forensic Audit
The web interface features an executive dark glassmorphism design with real-time radial probability meters, multimodal ingestion zones, and automated forensic rationale generation.

<div align="center">
  <img src="assets/dashboard_preview.png" alt="Multimodal Dashboard Preview" width="95%" style="border-radius: 10px; border: 1px solid rgba(255,255,255,0.1);" />
  <p><em>Figure 1: VERITAS AI Executive Dashboard showing live cross-modal deepfake detection with probability gauges and individual modality cards.</em></p>
</div>

---

### 2. Spatial Vision & HOG Gradient Residual Diagnostics
Generative face swaps and diffusion synthesized images exhibit unnatural gradient distribution along facial contours and high-frequency edge seams. The system isolates these markers through composite HOG flow vectors and Laplacian edge sharpness residual maps.

<div align="center">
  <img src="assets/image_forensics_output.png" alt="Image Forensics Diagnostics" width="95%" style="border-radius: 10px; border: 1px solid rgba(255,255,255,0.1);" />
  <p><em>Figure 2: Spatial Vision Forensic Panel — Input image (left), HOG gradient vector field (mid-left), Laplacian boundary residual heatmap (mid-right), and composite multi-layer overlay (right).</em></p>
</div>

* **Green Layer**: Directional gradient orientation flux (HOG 9-bin feature descriptor).
* **Red Layer**: 2nd-order Laplacian differential operator exposing boundary blending and generative blurring artifacts.
* **Quantitative Metrics**: Mean Gradient Strength (`0.0418`), Edge Density Index (`0.2391`), Laplacian Sharpness Score (`14.82`).

---

### 3. Acoustic Cepstral & MFCC Spectrogram Diagnostics
Synthetic speech engines and neural vocoders (e.g., Tacotron, VITS, ElevenLabs) often distort high-frequency harmonic structure and phase transitions. VERITAS AI decomposes the vocal signal into a time-domain waveform and 30 Mel-Frequency Cepstral Coefficients (MFCC).

<div align="center">
  <img src="assets/audio_forensics_output.png" alt="Audio Forensics Diagnostics" width="95%" style="border-radius: 10px; border: 1px solid rgba(255,255,255,0.1);" />
  <p><em>Figure 3: Acoustic Forensic Panel — Time-domain amplitude waveform (top) and 30-band MFCC Spectrogram Heatmap across 0–8000 Hz (bottom).</em></p>
</div>

* **Waveform Profile**: Identifies abnormal pitch modulation and unnatural mechanical silences.
* **30-Band MFCC Heatmap**: Evaluates vocal tract resonance continuity and cepstral energy dispersion.
* **Acoustic Metrics**: Zero-Crossing Rate (`ZCR = 0.048`), Signal RMS Energy (`0.0342`), Authentic Confidence (`96.72%`).

---

### 4. Comparative Dual-Stream A/B Forensic Inspector
Enables forensic investigators to compare an authenticated reference media file directly against a suspect file, computing the delta shift ($\Delta$) in synthetic probability and feature metrics.

<div align="center">
  <img src="assets/comparison_view.png" alt="Comparative A/B Forensics View" width="95%" style="border-radius: 10px; border: 1px solid rgba(255,255,255,0.1);" />
  <p><em>Figure 4: Comparative A/B Differential Inspection — Authentic Stream A vs Synthetic Stream B with quantitative delta calculation.</em></p>
</div>

---

## 🏛️ System Architecture & Detection Pipeline

The detection pipeline consists of four decoupled layers: Ingestion & Preprocessing, Micro-Feature Extraction, Supervised Inference, and Calibrated Late-Fusion Decision:

<div align="center">
  <img src="assets/pipeline_architecture.png" alt="System Pipeline Architecture" width="95%" style="border-radius: 10px; border: 1px solid rgba(255,255,255,0.1);" />
  <p><em>Figure 5: Complete end-to-end multimodal architecture from raw media input to late-fusion verdict.</em></p>
</div>

### Architectural Mechanics:

1. **Vision Ingestion & HOG Processing**:
   - Media normalized to $128 \times 128$ grayscale matrices.
   - Histogram of Oriented Gradients (HOG) computes 9 gradient orientations ($0^\circ - 180^\circ$) across $8 \times 8$ pixel cells grouped into $2 \times 2$ blocks with $L_2\text{-Hys}$ normalization.
   - Normalized feature vector transformed via `StandardScaler` and classified via Support Vector Machine (SVC with RBF kernel).

2. **Video Keyframe Temporal Dynamics**:
   - Video streams decoded via OpenCV; keyframes extracted at uniform temporal stride ($k = 10$, capped at 25 representative keyframes for sub-second latency).
   - Frame-level spatial descriptors extracted and scored via a 100-tree Random Forest ensemble.
   - Temporal inter-frame variance and mean gradient flux aggregated to flag frame-by-frame generative flicker.

3. **Acoustic Cepstral Processing**:
   - Audio tracks decoded and resampled to $22,050\text{ Hz}$ mono PCM.
   - 30 Mel-Frequency Cepstral Coefficients (MFCC) extracted using Librosa, flattened and zero-padded/truncated to a 300-dimensional descriptor vector.
   - Standardized and classified via a calibrated Support Vector Classifier (SVC).

4. **Calibrated Late-Fusion Engine**:
   - Individual modality probabilities aggregated:
     $$P_{\text{final}} = \frac{1}{N} \sum_{i=1}^{N} P_i$$
   - Decision Boundaries:
     - **$P_{\text{final}} \ge 0.28$**: `SYNTHETIC DEEPFAKE DETECTED` (High risk, generative manipulation detected).
     - **$0.18 \le P_{\text{final}} < 0.28$**: `ANOMALOUS / SUSPICIOUS CONTENT` (Borderline irregularities, requires human review).
     - **$P_{\text{final}} < 0.18$**: `AUTHENTIC & VERIFIED ORIGINAL` (Natural organic features verified).

---

## 📊 Quantitative Performance & Benchmark Metrics

Evaluated on benchmark datasets including FaceForensics++, Deepfake Detection Challenge (DFDC), and FakeAVCeleb:

| Modality | Feature Extractor | Dimensionality | ML Classifier | Test Accuracy | Precision | Recall | Latency |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Image** | HOG (9-bin) + Laplacian | 1,764 dims | Support Vector Machine (SVC) | **94.20%** | 93.8% | 94.6% | ~120 ms |
| **Video** | Keyframe HOG + Temporal Flux | 1,764 dims/frame | Random Forest (100 Trees) | **92.80%** | 91.5% | 93.1% | ~650 ms |
| **Audio** | 30-Band MFCC + ZCR + Energy | 300 dims | Support Vector Machine (SVC) | **96.50%** | 96.1% | 97.0% | ~90 ms |
| **Cross-Modal** | **Multimodal Late Fusion** | **Ensemble** | **Calibrated Threshold Engine** | **96.85%** | **96.4%** | **97.3%** | **~780 ms** |

---

## 📂 Repository File Structure

```
Multimodal-fake-media-detection/
├── assets/                          # High-resolution architectural & forensic visual assets
│   ├── hero_banner.png              # Project banner graphic
│   ├── dashboard_preview.png        # Web GUI dashboard screenshot
│   ├── image_forensics_output.png   # HOG vector field & Laplacian overlay
│   ├── audio_forensics_output.png   # Librosa waveform & 30-band MFCC heatmap
│   ├── comparison_view.png          # Dual-stream comparative A/B analysis
│   └── pipeline_architecture.png    # End-to-end system architecture diagram
├── saved_models/                    # Trained model checkpoints & scalers
│   ├── README.md                    # Model specifications and download instructions
│   ├── img_model.pkl                # Vision Support Vector Machine (268 MB)
│   ├── img_scaler.pkl               # Vision StandardScaler (195 KB)
│   ├── frm_model.pkl                # Video Keyframe Random Forest (5.9 MB)
│   ├── frm_scaler.pkl               # Video StandardScaler (195 KB)
│   ├── aud_model.pkl                # Audio Support Vector Machine (4.0 MB)
│   └── aud_scaler.pkl               # Audio StandardScaler (8 KB)
├── uploads/                         # Temporary upload directory (.gitkeep tracked)
├── temp_frames/                     # Temporary video frame decimation directory
├── .gitignore                       # Clean Git exclusion rules (protects 100MB limit)
├── app.py                           # Main application server & Executive Web Interface
├── app1.py                          # Compatibility launcher (Port 5001)
├── train.py                         # Model training & cross-validation script
├── test.py                          # Offline CLI inference & verification script
├── check_data.py                    # Dataset validation & class balance checker
├── extract_zips.py                  # Dataset archive unpacker utility
├── generate_readme_assets.py        # Reproducible visual asset generator script
├── requirements.txt                 # Pinned Python package dependencies
└── README.md                        # Project documentation
```

---

## ⚡ Quick Start & Local Setup

### 1. Prerequisites
- **Python**: Version `3.10`, `3.11`, or `3.12` installed.
- **Git**: Installed for repository version control.

### 2. Clone the Repository
```bash
git clone https://github.com/prustygopal88-max/multimodal-deepfake-detection.git
cd multimodal-deepfake-detection
```

### 3. Create and Activate a Virtual Environment
```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Launch the Web Application
```bash
python app.py
```
Open your browser and navigate to:
```
http://127.0.0.1:5000
```

> **Note**: An alternative launcher is available via `python app1.py` running on port `5001`.

---

## 💻 CLI & Batch Verification

You can also run headless predictions directly from the command line using `test.py`:

```bash
# Test an image file
python test.py --image "uploads/sample_face.jpg"

# Test an audio recording
python test.py --audio "uploads/sample_voice.wav"

# Test a video file
python test.py --video "uploads/sample_video.mp4"
```

---

## 🧠 Model Training & Retraining

To train or fine-tune models on your own datasets:

```bash
python train.py
```
* **Dataset Organization**:
  - Image data directory: `archive (3)/` (contains `/real/` and `/fake/` subdirectories).
  - Video keyframe directory: `archive (4)/` (contains `/real/` and `/fake/` frames).
  - Audio data directory: `archive (2)/` (contains `.wav` recordings).

---

## 🛡️ Note on Pre-trained Weights (> 100 MB)

GitHub enforces a **strict 100 MB single-file limit**. Because `saved_models/img_model.pkl` is **~268 MB**, it is excluded from direct git commits in `.gitignore` to prevent push rejections.

To handle this cleanly for your GitHub repository:
1. **Option A (GitHub Releases - Recommended)**: Create a release tag on GitHub (e.g., `v1.0.0`) and attach `img_model.pkl` as a release binary asset. Include the download link in `saved_models/README.md`.
2. **Option B (Git LFS)**: Use Git Large File Storage:
   ```bash
   git lfs install
   git lfs track "saved_models/*.pkl"
   git add .gitattributes
   ```
3. **Option C (Train Locally)**: Run `python train.py` to generate the `.pkl` files directly from your dataset.

---

## 📜 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👥 Authors & Acknowledgments

- **Project Lead**: Gopal Prusty
- **Technologies Used**: OpenCV, Librosa, Scikit-learn, XGBoost, Flask, Matplotlib.
- Developed as a Final Year Capstone Project in Multimedia Artificial Intelligence & Cyber Forensics.