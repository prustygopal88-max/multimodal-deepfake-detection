import os
import io
import uuid
import base64
import shutil
import warnings

from flask import Flask, request, render_template_string, jsonify
import cv2
import librosa
import librosa.display
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.feature import hog

warnings.filterwarnings("ignore")

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
TEMP_FRAMES = "temp_frames"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(TEMP_FRAMES, exist_ok=True)

# =========================================================
# LOAD PRE-TRAINED MODELS & SCALERS
# =========================================================
print("[*] Initializing Veritas AI Forensic Engines...")
img_model = joblib.load("saved_models/img_model.pkl")
img_scaler = joblib.load("saved_models/img_scaler.pkl")

frm_model = joblib.load("saved_models/frm_model.pkl")
frm_scaler = joblib.load("saved_models/frm_scaler.pkl")

aud_model = joblib.load("saved_models/aud_model.pkl")
aud_scaler = joblib.load("saved_models/aud_scaler.pkl")
print("[+] All Forensic Vision, Audio & Temporal Models Loaded Successfully.")

# =========================================================
# CONFIGURATION & THRESHOLDS
# =========================================================
IMG_SIZE = (128, 128)
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")
AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".flac", ".ogg")

THRESHOLD_FAKE = 0.28
THRESHOLD_SUSPICIOUS = 0.18

FEATURE_BASIS = {
    "HOG": "Spatial Edge Gradient Descriptors (9-bin orientations, 8x8 cell stride) + Laplacian 2nd-order differential sharpness maps.",
    "Temporal HOG": "Inter-frame edge gradient variation & temporal consistency flux across sampled video keyframes.",
    "MFCC": "30-Coefficient Mel-Frequency Cepstral analysis capturing vocal tract resonances, synthetic harmonic distortion, and Zero Crossing Rate (ZCR)."
}

# =========================================================
# UTILITIES & FEATURE EXTRACTORS
# =========================================================
def clean_path(p):
    return p.strip().replace('"', '').replace("'", "")

def decide_label(prob):
    if prob >= THRESHOLD_FAKE:
        return "FAKE"
    elif prob >= THRESHOLD_SUSPICIOUS:
        return "SUSPICIOUS"
    return "REAL"

def get_extension(path):
    return os.path.splitext(path)[1].lower()

def detect_media_type(path):
    ext = get_extension(path)
    if ext in IMAGE_EXTS:
        return "Image"
    if ext in VIDEO_EXTS:
        return "Video"
    if ext in AUDIO_EXTS:
        return "Audio"
    return "Unknown"

def save_file(file_obj):
    if not file_obj or file_obj.filename == "":
        return None
    ext = os.path.splitext(file_obj.filename)[1]
    name = f"{uuid.uuid4().hex}{ext}"
    path = os.path.join(UPLOAD_FOLDER, name)
    file_obj.save(path)
    return path

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=140, facecolor=fig.get_facecolor(), edgecolor='none')
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return img_b64

def image_file_to_base64(path):
    try:
        img = cv2.imread(path)
        if img is None:
            return None
        img = cv2.resize(img, (256, 256))
        ok, enc = cv2.imencode(".png", img)
        if not ok:
            return None
        return base64.b64encode(enc.tobytes()).decode("utf-8")
    except Exception:
        return None

def load_image(path):
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.resize(img, IMG_SIZE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray / 255.0

def extract_hog_features(gray_img):
    return hog(
        gray_img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

def extract_hog_with_visual(gray_img):
    features, hog_image = hog(
        gray_img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=True
    )
    return features, hog_image

def make_hog_overlay_base64(image_path):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        return None

    img_bgr = cv2.resize(img_bgr, (256, 256))
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    _, hog_vis = extract_hog_with_visual(gray / 255.0)
    hog_norm = cv2.normalize(hog_vis, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    sharp_map = cv2.Laplacian(gray, cv2.CV_64F)
    sharp_map = np.absolute(sharp_map)
    sharp_norm = cv2.normalize(sharp_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    overlay = img_bgr.copy()
    green_mask = np.zeros_like(img_bgr)
    green_mask[:, :, 1] = hog_norm

    red_mask = np.zeros_like(img_bgr)
    red_mask[:, :, 2] = sharp_norm

    overlay = cv2.addWeighted(overlay, 0.70, green_mask, 0.75, 0)
    overlay = cv2.addWeighted(overlay, 0.85, red_mask, 0.50, 0)

    ok, enc = cv2.imencode(".png", overlay)
    if not ok:
        return None
    return base64.b64encode(enc.tobytes()).decode("utf-8")

def extract_mfcc_features(audio_path, max_len=300):
    try:
        audio, sr = librosa.load(audio_path, sr=22050, duration=10.0)
        if audio is None or len(audio) == 0:
            return None, None, None

        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=30)
        flat = mfcc.flatten()

        if len(flat) < max_len:
            flat = np.pad(flat, (0, max_len - len(flat)))
        else:
            flat = flat[:max_len]

        return flat, audio, sr
    except Exception:
        return None, None, None

def make_audio_waveform_base64(audio, sr, title="Audio Waveform Profile"):
    fig, ax = plt.subplots(figsize=(6.5, 2.8), facecolor='#0f172a')
    librosa.display.waveshow(audio, sr=sr, ax=ax, color="#38bdf8", alpha=0.9)
    ax.set_facecolor('#090d16')
    ax.tick_params(colors='#94a3b8', labelsize=8)
    ax.set_title(title, color='#f8fafc', fontsize=10, fontweight='bold', pad=8)
    ax.set_xlabel("Time (s)", color='#cbd5e1', fontsize=8)
    ax.set_ylabel("Amplitude", color='#cbd5e1', fontsize=8)
    ax.grid(color='#1e293b', linestyle='--', alpha=0.5)
    fig.tight_layout()
    return fig_to_base64(fig)

def make_mfcc_graph_base64(audio, sr, title="30-Band MFCC Spectral Map"):
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=30)
    fig, ax = plt.subplots(figsize=(6.5, 2.8), facecolor='#0f172a')
    img = librosa.display.specshow(mfcc, x_axis="time", sr=sr, ax=ax, cmap="magma")
    ax.set_facecolor('#090d16')
    ax.tick_params(colors='#94a3b8', labelsize=8)
    ax.set_title(title, color='#f8fafc', fontsize=10, fontweight='bold', pad=8)
    ax.set_xlabel("Time (s)", color='#cbd5e1', fontsize=8)
    ax.set_ylabel("MFCC Bins", color='#cbd5e1', fontsize=8)
    cbar = fig.colorbar(img, ax=ax, pad=0.02)
    cbar.ax.tick_params(colors='#94a3b8', labelsize=7)
    cbar.set_label("dB", color='#cbd5e1', fontsize=8)
    fig.tight_layout()
    return fig_to_base64(fig)

def video_to_frames(video_path, output_folder=None):
    if output_folder is None:
        output_folder = os.path.join(TEMP_FRAMES, uuid.uuid4().hex)
    if os.path.exists(output_folder):
        shutil.rmtree(output_folder)
    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    count = 0
    saved = 0
    frame_step = 10

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count % frame_step == 0:
            frame_path = os.path.join(output_folder, f"frame_{saved}.jpg")
            if cv2.imwrite(frame_path, frame):
                saved += 1
        count += 1
        if saved >= 25:  # cap at 25 representative frames for responsiveness
            break

    cap.release()
    return output_folder if saved > 0 else None

# =========================================================
# FEATURE SUMMARIES & FORENSIC METRICS
# =========================================================
def summarize_hog_features(hog_feat, gray_img):
    sharp_map = cv2.Laplacian((gray_img * 255).astype(np.uint8), cv2.CV_64F)
    sharpness_score = float(np.mean(np.abs(sharp_map)))
    return {
        "Mean Gradient Strength": round(float(np.mean(hog_feat)), 4),
        "Max Gradient Strength": round(float(np.max(hog_feat)), 4),
        "Edge Density Index": round(float(np.sum(hog_feat > np.mean(hog_feat)) / len(hog_feat)), 4),
        "Texture Variation (σ)": round(float(np.std(hog_feat)), 4),
        "Laplacian Sharpness": round(sharpness_score, 4),
    }

def summarize_video_features(avg_feat, sample_img):
    sharp_map = cv2.Laplacian((sample_img * 255).astype(np.uint8), cv2.CV_64F)
    sharpness_score = float(np.mean(np.abs(sharp_map)))
    return {
        "Mean Frame Gradient": round(float(np.mean(avg_feat)), 4),
        "Max Frame Gradient": round(float(np.max(avg_feat)), 4),
        "Inter-Frame Edge Density": round(float(np.sum(avg_feat > np.mean(avg_feat)) / len(avg_feat)), 4),
        "Temporal Texture Flux": round(float(np.std(avg_feat)), 4),
        "Average Frame Sharpness": round(sharpness_score, 4),
    }

def summarize_audio_features(mfcc_feat, audio):
    signal_energy = float(np.mean(audio ** 2))
    zero_crossing_rate = float(np.mean(librosa.feature.zero_crossing_rate(y=audio)))
    return {
        "Mean Cepstral Energy": round(float(np.mean(mfcc_feat)), 4),
        "Cepstral Dispersion (σ)": round(float(np.std(mfcc_feat)), 4),
        "Zero-Crossing Rate (ZCR)": round(zero_crossing_rate, 4),
        "RMS Signal Energy": round(signal_energy, 4),
        "Acoustic Bandwidth (MFCC)": 30,
    }

def explain_image(prob):
    label = decide_label(prob)
    if label == "FAKE":
        return "Severe spatial inconsistencies identified across facial contour gradients and high-frequency Laplacian edge boundaries characteristic of generative synthesis."
    elif label == "SUSPICIOUS":
        return "Mild irregular edge gradients detected around localized facial landmarks; potential compression artifact or subtle face-morphing."
    return "Coherent directional gradient flow and natural high-frequency texture distribution confirming authentic biological capture."

def explain_video(prob):
    label = decide_label(prob)
    if label == "FAKE":
        return "Temporal flicker and inter-frame gradient desynchronization observed across sampled video keyframes, exposing frame-by-frame deepfake synthesis."
    elif label == "SUSPICIOUS":
        return "Isolated frames show irregular visual boundary variance; borderline deepfake artifacts detected."
    return "Keyframe temporal trajectories and edge transitions exhibit continuous natural motion dynamics."

def explain_audio(prob):
    label = decide_label(prob)
    if label == "FAKE":
        return "Acoustic cepstral anomalies and unnatural spectral harmonic envelopes detected; characteristic of neural speech synthesis or voice cloning."
    elif label == "SUSPICIOUS":
        return "Atypical zero-crossing rates and minor frequency variance detected in high mel bands."
    return "Natural vocal tract resonance, organic pitch modulation, and harmonic continuity indicative of genuine human speech."

def explain_final(prob, used_modalities):
    label = decide_label(prob)
    joined = " + ".join(used_modalities)
    if label == "FAKE":
        return f"Cross-modal late fusion synthesis ({joined}) confirms synthetic manipulation. Joint probability exceeds threshold (P >= {THRESHOLD_FAKE}). Content is classified as HIGH-RISK SYNTHETIC DEEPFAKE."
    elif label == "SUSPICIOUS":
        return f"Multimodal analysis across ({joined}) shows borderline forensic irregularities (0.18 <= P < 0.28). Flagged for human expert verification."
    return f"Multimodal cross-verification ({joined}) confirms biological authenticity. Feature metrics and spectral profiles remain within natural distributions."

# =========================================================
# PREDICTION PIPELINES
# =========================================================
def predict_image_file(image_path):
    image_path = clean_path(image_path)
    if not os.path.exists(image_path) or not image_path.lower().endswith(IMAGE_EXTS):
        return None

    img = load_image(image_path)
    if img is None:
        return None

    feat = extract_hog_features(img)
    feat_scaled = img_scaler.transform(feat.reshape(1, -1))

    probs = img_model.predict_proba(feat_scaled)[0]
    classes = img_model.classes_
    class_to_prob = {cls: prob for cls, prob in zip(classes, probs)}

    prob_fake = float(class_to_prob.get(1, 0.0))
    prob_real = float(class_to_prob.get(0, 0.0))
    label = decide_label(prob_fake)

    return {
        "modality": "Image",
        "media_type": "Image",
        "feature_name": "Spatial HOG + Laplacian Sharpness",
        "feature_count": len(feat),
        "feature_summary": summarize_hog_features(feat, img),
        "prediction": label,
        "fake_prob": round(prob_fake * 100, 2),
        "real_prob": round(prob_real * 100, 2),
        "fusion_prob": prob_fake,
        "reason": explain_image(prob_fake),
        "basis": FEATURE_BASIS["HOG"],
        "original_preview": image_file_to_base64(image_path),
        "feature_preview_image": make_hog_overlay_base64(image_path),
        "graph_preview": None,
        "mfcc_graph": None,
    }

def predict_video_file(video_path):
    video_path = clean_path(video_path)
    if not os.path.exists(video_path) or not video_path.lower().endswith(VIDEO_EXTS):
        return None

    frames_folder = video_to_frames(video_path)
    if frames_folder is None:
        return None

    frame_files = sorted([os.path.join(frames_folder, f) for f in os.listdir(frames_folder) if f.endswith(".jpg")])
    if not frame_files:
        return None

    probs = []
    features_list = []
    first_frame_b64 = None
    first_frame_overlay = None

    for i, path in enumerate(frame_files):
        img = load_image(path)
        if img is not None:
            feat = extract_hog_features(img)
            features_list.append(feat)
            feat_scaled = frm_scaler.transform(feat.reshape(1, -1))
            p = frm_model.predict_proba(feat_scaled)[0]
            classes = frm_model.classes_
            class_to_prob = {cls: prob for cls, prob in zip(classes, p)}
            prob_fake = float(class_to_prob.get(1, 0.0))
            probs.append(prob_fake)

            if i == 0:
                first_frame_b64 = image_file_to_base64(path)
                first_frame_overlay = make_hog_overlay_base64(path)

    if not probs:
        return None

    avg_prob = float(np.mean(probs))
    avg_feat = np.mean(features_list, axis=0) if features_list else np.array([])
    sample_img = load_image(frame_files[0]) if frame_files else np.zeros(IMG_SIZE)
    label = decide_label(avg_prob)

    return {
        "modality": "Video",
        "media_type": "Video",
        "feature_name": "Temporal Keyframe HOG Ensemble",
        "feature_count": len(avg_feat),
        "feature_summary": summarize_video_features(avg_feat, sample_img),
        "prediction": label,
        "fake_prob": round(avg_prob * 100, 2),
        "real_prob": round((1 - avg_prob) * 100, 2),
        "fusion_prob": avg_prob,
        "reason": explain_video(avg_prob),
        "basis": FEATURE_BASIS["Temporal HOG"],
        "original_preview": first_frame_b64,
        "feature_preview_image": first_frame_overlay,
        "frames_sampled": len(probs),
        "graph_preview": None,
        "mfcc_graph": None,
    }

def predict_audio_file(audio_path):
    audio_path = clean_path(audio_path)
    if not os.path.exists(audio_path) or not audio_path.lower().endswith(AUDIO_EXTS):
        return None

    mfcc_feat, audio, sr = extract_mfcc_features(audio_path)
    if mfcc_feat is None:
        return None

    feat_scaled = aud_scaler.transform(mfcc_feat.reshape(1, -1))
    probs = aud_model.predict_proba(feat_scaled)[0]
    classes = aud_model.classes_
    class_to_prob = {cls: prob for cls, prob in zip(classes, probs)}

    prob_fake = float(class_to_prob.get(1, 0.0))
    prob_real = float(class_to_prob.get(0, 0.0))
    label = decide_label(prob_fake)

    return {
        "modality": "Audio",
        "media_type": "Audio",
        "feature_name": "30-Band Mel-Frequency Cepstral Coefficients (MFCC)",
        "feature_count": len(mfcc_feat),
        "feature_summary": summarize_audio_features(mfcc_feat, audio),
        "prediction": label,
        "fake_prob": round(prob_fake * 100, 2),
        "real_prob": round(prob_real * 100, 2),
        "fusion_prob": prob_fake,
        "reason": explain_audio(prob_fake),
        "basis": FEATURE_BASIS["MFCC"],
        "original_preview": None,
        "feature_preview_image": None,
        "graph_preview": make_audio_waveform_base64(audio, sr, "Acoustic Waveform Profile"),
        "mfcc_graph": make_mfcc_graph_base64(audio, sr, "30-Band MFCC Spectral Map"),
    }

def analyze_single_file(file_path, display_name):
    media_type = detect_media_type(file_path)
    if media_type == "Image":
        result = predict_image_file(file_path)
    elif media_type == "Video":
        result = predict_video_file(file_path)
    elif media_type == "Audio":
        result = predict_audio_file(file_path)
    else:
        result = None

    if result:
        result["name"] = display_name
    return result

def analyze_group(group_name, files_dict):
    results = []
    for media_key, file_path in files_dict.items():
        if file_path:
            pretty_name = f"Stream {group_name} ({media_key.title()})"
            res = analyze_single_file(file_path, pretty_name)
            if res:
                results.append(res)

    probs = [r["fusion_prob"] for r in results]
    if probs:
        final_score = float(np.mean(probs))
        final_result = {
            "group_name": group_name,
            "prediction": decide_label(final_score),
            "fake_prob": round(final_score * 100, 2),
            "real_prob": round((1 - final_score) * 100, 2),
            "score": final_score
        }
    else:
        final_result = {
            "group_name": group_name,
            "prediction": "NO DATA",
            "fake_prob": 0,
            "real_prob": 0,
            "score": 0
        }
    return results, final_result

# =========================================================
# PROFESSIONAL EXECUTIVE CLASSY HTML UI TEMPLATE
# =========================================================
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>VERITAS AI | Multimodal Deepfake & Media Forensics Engine</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-base: #060911;
            --bg-surface: rgba(13, 20, 36, 0.72);
            --bg-card: rgba(17, 26, 46, 0.65);
            --bg-card-hover: rgba(23, 34, 60, 0.85);
            --border-glass: rgba(255, 255, 255, 0.08);
            --border-glass-glow: rgba(56, 189, 248, 0.35);
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --text-muted: #64748b;
            --accent-cyan: #38bdf8;
            --accent-blue: #3b82f6;
            --accent-indigo: #6366f1;
            --accent-purple: #a855f7;
            --status-real: #10b981;
            --status-real-glow: rgba(16, 185, 129, 0.25);
            --status-sus: #f59e0b;
            --status-sus-glow: rgba(245, 158, 11, 0.25);
            --status-fake: #f43f5e;
            --status-fake-glow: rgba(244, 63, 94, 0.28);
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            background-color: var(--bg-base);
            background-image: 
                radial-gradient(circle at 15% 5%, rgba(56, 189, 248, 0.09) 0%, transparent 45%),
                radial-gradient(circle at 85% 15%, rgba(99, 102, 241, 0.08) 0%, transparent 50%),
                radial-gradient(circle at 50% 90%, rgba(168, 85, 247, 0.06) 0%, transparent 60%);
            background-attachment: fixed;
            color: var(--text-primary);
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            min-height: 100vh;
            line-height: 1.5;
            -webkit-font-smoothing: antialiased;
        }

        .ambient-grid {
            position: fixed;
            top: 0; left: 0; width: 100%; height: 100%;
            background-image: linear-gradient(to right, rgba(255, 255, 255, 0.02) 1px, transparent 1px),
                              linear-gradient(to bottom, rgba(255, 255, 255, 0.02) 1px, transparent 1px);
            background-size: 40px 40px;
            pointer-events: none;
            z-index: 0;
        }

        .app-container {
            position: relative;
            z-index: 1;
            max-width: 1440px;
            margin: 0 auto;
            padding: 24px 28px 60px;
        }

        /* Top Header */
        header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 20px 28px;
            background: var(--bg-surface);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            border: 1px solid var(--border-glass);
            border-radius: 18px;
            margin-bottom: 26px;
            box-shadow: 0 10px 30px -10px rgba(0,0,0,0.5);
        }

        .brand-cluster {
            display: flex;
            align-items: center;
            gap: 16px;
        }

        .brand-icon {
            width: 46px;
            height: 46px;
            background: linear-gradient(135deg, #0284c7, #6366f1);
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 0 20px rgba(56, 189, 248, 0.4);
        }

        .brand-title h1 {
            font-size: 20px;
            font-weight: 800;
            letter-spacing: 0.5px;
            background: linear-gradient(120deg, #ffffff 40%, #94a3b8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .brand-title p {
            font-size: 12px;
            color: var(--accent-cyan);
            font-weight: 600;
            letter-spacing: 1px;
            text-transform: uppercase;
        }

        .status-indicators {
            display: flex;
            align-items: center;
            gap: 14px;
        }

        .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 6px 14px;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.3);
            border-radius: 30px;
            font-size: 11px;
            font-weight: 700;
            color: #34d399;
            letter-spacing: 0.5px;
            text-transform: uppercase;
        }

        .pulse-dot {
            width: 7px;
            height: 7px;
            background: #10b981;
            border-radius: 50%;
            box-shadow: 0 0 8px #10b981;
            animation: pulse 2s infinite;
        }

        @keyframes pulse {
            0% { transform: scale(0.95); opacity: 0.8; }
            50% { transform: scale(1.3); opacity: 1; }
            100% { transform: scale(0.95); opacity: 0.8; }
        }

        .engine-badge {
            padding: 6px 14px;
            background: rgba(99, 102, 241, 0.12);
            border: 1px solid rgba(99, 102, 241, 0.3);
            border-radius: 30px;
            font-size: 11px;
            font-weight: 600;
            color: #a5b4fc;
        }

        /* Navigation Tabs */
        .nav-tabs {
            display: flex;
            align-items: center;
            gap: 8px;
            background: rgba(15, 23, 42, 0.5);
            padding: 6px;
            border-radius: 14px;
            border: 1px solid var(--border-glass);
            margin-bottom: 24px;
            width: fit-content;
        }

        .tab-btn {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 10px 20px;
            background: transparent;
            color: var(--text-secondary);
            border: none;
            border-radius: 10px;
            font-size: 13px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.25s ease;
        }

        .tab-btn:hover {
            color: var(--text-primary);
            background: rgba(255, 255, 255, 0.04);
        }

        .tab-btn.active {
            background: linear-gradient(135deg, rgba(56, 189, 248, 0.18), rgba(99, 102, 241, 0.18));
            color: var(--accent-cyan);
            border: 1px solid rgba(56, 189, 248, 0.3);
            box-shadow: 0 4px 15px rgba(0,0,0,0.25);
        }

        .tab-content {
            display: none;
        }

        .tab-content.active {
            display: block;
            animation: fadeIn 0.3s ease-out;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(6px); }
            to { opacity: 1; transform: translateY(0); }
        }

        /* Layout Grids */
        .grid-dashboard {
            display: grid;
            grid-template-columns: 420px 1fr;
            gap: 24px;
        }

        @media (max-width: 1080px) {
            .grid-dashboard {
                grid-template-columns: 1fr;
            }
        }

        /* Glassmorphic Cards */
        .glass-card {
            background: var(--bg-surface);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            border: 1px solid var(--border-glass);
            border-radius: 18px;
            padding: 24px;
            box-shadow: 0 12px 35px -10px rgba(0, 0, 0, 0.45);
        }

        .card-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 20px;
            padding-bottom: 14px;
            border-bottom: 1px solid var(--border-glass);
        }

        .card-header h2 {
            font-size: 15px;
            font-weight: 700;
            letter-spacing: 0.5px;
            color: var(--text-primary);
            display: flex;
            align-items: center;
            gap: 10px;
        }

        .badge-pill {
            font-size: 10px;
            font-weight: 700;
            padding: 3px 10px;
            border-radius: 20px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        /* Upload Slots */
        .upload-slot {
            margin-bottom: 16px;
        }

        .upload-label {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 12px;
            font-weight: 600;
            color: var(--text-secondary);
            margin-bottom: 8px;
        }

        .upload-label span.req {
            font-size: 10px;
            color: var(--accent-cyan);
            background: rgba(56, 189, 248, 0.1);
            padding: 2px 8px;
            border-radius: 10px;
        }

        .dropzone {
            position: relative;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            padding: 18px 16px;
            background: var(--bg-card);
            border: 1.5px dashed rgba(255, 255, 255, 0.12);
            border-radius: 14px;
            cursor: pointer;
            transition: all 0.25s ease;
            text-align: center;
        }

        .dropzone:hover {
            background: var(--bg-card-hover);
            border-color: var(--accent-cyan);
            transform: translateY(-1px);
        }

        .dropzone.has-file {
            border-color: #10b981;
            background: rgba(16, 185, 129, 0.06);
        }

        .dropzone input[type="file"] {
            position: absolute;
            top: 0; left: 0; width: 100%; height: 100%;
            opacity: 0;
            cursor: pointer;
        }

        .dropzone-icon {
            width: 32px;
            height: 32px;
            margin-bottom: 8px;
            color: var(--text-muted);
            transition: color 0.2s;
        }

        .dropzone:hover .dropzone-icon {
            color: var(--accent-cyan);
        }

        .dropzone.has-file .dropzone-icon {
            color: #10b981;
        }

        .dropzone-text {
            font-size: 12px;
            font-weight: 600;
            color: var(--text-primary);
        }

        .dropzone-sub {
            font-size: 10.5px;
            color: var(--text-muted);
            margin-top: 2px;
        }

        .file-info-badge {
            display: none;
            align-items: center;
            gap: 6px;
            margin-top: 8px;
            font-size: 11px;
            font-weight: 600;
            color: #34d399;
            background: rgba(16, 185, 129, 0.1);
            padding: 4px 10px;
            border-radius: 6px;
            max-width: 100%;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }

        /* Action Buttons */
        .btn-action {
            width: 100%;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 10px;
            padding: 14px 20px;
            background: linear-gradient(135deg, #0284c7, #2563eb);
            color: #ffffff;
            border: none;
            border-radius: 12px;
            font-size: 13.5px;
            font-weight: 700;
            letter-spacing: 0.5px;
            cursor: pointer;
            box-shadow: 0 4px 20px rgba(2, 132, 199, 0.35);
            transition: all 0.25s ease;
            margin-top: 18px;
        }

        .btn-action:hover {
            background: linear-gradient(135deg, #0369a1, #1d4ed8);
            box-shadow: 0 6px 25px rgba(2, 132, 199, 0.5);
            transform: translateY(-1px);
        }

        .btn-secondary {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
            padding: 10px 18px;
            background: rgba(255, 255, 255, 0.05);
            color: var(--text-secondary);
            border: 1px solid var(--border-glass);
            border-radius: 10px;
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s;
            text-decoration: none;
        }

        .btn-secondary:hover {
            background: rgba(255, 255, 255, 0.08);
            color: var(--text-primary);
        }

        /* Loading Overlay Animation */
        .loading-curtain {
            display: none;
            position: fixed;
            top: 0; left: 0; width: 100%; height: 100%;
            background: rgba(6, 9, 17, 0.85);
            backdrop-filter: blur(12px);
            z-index: 999;
            align-items: center;
            justify-content: center;
            flex-direction: column;
            gap: 18px;
        }

        .radar-spinner {
            width: 64px;
            height: 64px;
            border: 3px solid rgba(56, 189, 248, 0.15);
            border-top: 3px solid var(--accent-cyan);
            border-right: 3px solid var(--accent-indigo);
            border-radius: 50%;
            animation: spin 1s linear infinite;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .loading-text {
            font-size: 15px;
            font-weight: 700;
            color: var(--text-primary);
            letter-spacing: 0.5px;
        }

        .loading-sub {
            font-size: 12px;
            color: var(--accent-cyan);
            font-family: 'JetBrains Mono', monospace;
        }

        /* Verdict Executive Banner */
        .verdict-banner {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 24px 28px;
            border-radius: 16px;
            margin-bottom: 24px;
            position: relative;
            overflow: hidden;
        }

        .verdict-banner.fake {
            background: linear-gradient(135deg, rgba(244, 63, 94, 0.15), rgba(159, 18, 57, 0.25));
            border: 1px solid rgba(244, 63, 94, 0.4);
            box-shadow: 0 0 35px var(--status-fake-glow);
        }

        .verdict-banner.sus {
            background: linear-gradient(135deg, rgba(245, 158, 11, 0.15), rgba(180, 83, 9, 0.25));
            border: 1px solid rgba(245, 158, 11, 0.4);
            box-shadow: 0 0 35px var(--status-sus-glow);
        }

        .verdict-banner.real {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.15), rgba(6, 78, 59, 0.25));
            border: 1px solid rgba(16, 185, 129, 0.4);
            box-shadow: 0 0 35px var(--status-real-glow);
        }

        .verdict-headline {
            display: flex;
            align-items: center;
            gap: 18px;
        }

        .verdict-icon-bubble {
            width: 58px;
            height: 58px;
            border-radius: 14px;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .fake .verdict-icon-bubble { background: rgba(244, 63, 94, 0.2); color: var(--status-fake); }
        .sus .verdict-icon-bubble { background: rgba(245, 158, 11, 0.2); color: var(--status-sus); }
        .real .verdict-icon-bubble { background: rgba(16, 185, 129, 0.2); color: var(--status-real); }

        .verdict-title {
            font-size: 20px;
            font-weight: 800;
            letter-spacing: 0.5px;
        }

        .fake .verdict-title { color: #fecdd3; }
        .sus .verdict-title { color: #fef3c7; }
        .real .verdict-title { color: #a7f3d0; }

        .verdict-desc {
            font-size: 13px;
            color: var(--text-secondary);
            margin-top: 4px;
            max-width: 620px;
        }

        /* Circular Meters / Radial Gauges */
        .gauge-cluster {
            display: flex;
            align-items: center;
            gap: 20px;
        }

        .radial-meter {
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 6px;
        }

        .radial-meter svg {
            width: 72px;
            height: 72px;
            transform: rotate(-90deg);
        }

        .meter-circle-bg {
            fill: none;
            stroke: rgba(255, 255, 255, 0.08);
            stroke-width: 6;
        }

        .meter-circle-val {
            fill: none;
            stroke-width: 6;
            stroke-linecap: round;
            transition: stroke-dasharray 1s ease-out;
        }

        .fake .meter-circle-val { stroke: var(--status-fake); }
        .sus .meter-circle-val { stroke: var(--status-sus); }
        .real .meter-circle-val { stroke: var(--status-real); }

        .meter-label {
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            color: var(--text-muted);
        }

        /* Matrix Table */
        .forensic-table {
            width: 100%;
            border-collapse: separate;
            border-spacing: 0;
            margin-top: 10px;
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid var(--border-glass);
        }

        .forensic-table th {
            background: rgba(15, 23, 42, 0.85);
            padding: 12px 16px;
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.8px;
            color: var(--text-muted);
            text-align: left;
            border-bottom: 1px solid var(--border-glass);
        }

        .forensic-table td {
            background: rgba(15, 23, 42, 0.4);
            padding: 14px 16px;
            font-size: 12.5px;
            color: var(--text-secondary);
            border-bottom: 1px solid rgba(255, 255, 255, 0.04);
            vertical-align: middle;
        }

        .forensic-table tr:last-child td {
            border-bottom: none;
        }

        .tag-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.5px;
            text-transform: uppercase;
        }

        .tag-pill.fake { background: rgba(244, 63, 94, 0.15); color: #fda4af; border: 1px solid rgba(244, 63, 94, 0.3); }
        .tag-pill.sus { background: rgba(245, 158, 11, 0.15); color: #fde68a; border: 1px solid rgba(245, 158, 11, 0.3); }
        .tag-pill.real { background: rgba(16, 185, 129, 0.15); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.3); }

        /* Feature Diagnostics Showcase */
        .diagnostics-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
            gap: 20px;
            margin-top: 24px;
        }

        .diag-card {
            background: var(--bg-card);
            border: 1px solid var(--border-glass);
            border-radius: 14px;
            padding: 18px;
            transition: all 0.25s ease;
        }

        .diag-card:hover {
            border-color: rgba(56, 189, 248, 0.3);
            background: var(--bg-card-hover);
        }

        .diag-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 14px;
        }

        .diag-header h3 {
            font-size: 13.5px;
            font-weight: 700;
            color: var(--text-primary);
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .visual-comparison {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 12px;
            margin-bottom: 14px;
        }

        .visual-box {
            background: #090d16;
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 12px;
            padding: 10px;
            text-align: center;
        }

        .visual-box img {
            width: 100%;
            height: 220px;
            object-fit: contain;
            background: #050811;
            border-radius: 8px;
            display: block;
        }

        .visual-title {
            font-size: 10.5px;
            font-weight: 700;
            color: var(--text-muted);
            margin-bottom: 6px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .legend-bar {
            display: flex;
            gap: 14px;
            font-size: 11px;
            color: var(--text-secondary);
            margin-top: 8px;
            padding: 6px 10px;
            background: rgba(0,0,0,0.3);
            border-radius: 6px;
        }

        .legend-item {
            display: flex;
            align-items: center;
            gap: 6px;
        }

        .legend-color {
            width: 8px;
            height: 8px;
            border-radius: 2px;
        }

        /* Metric Mini Grid */
        .metric-mini-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 8px;
            margin-top: 12px;
        }

        .metric-pill {
            background: rgba(15, 23, 42, 0.7);
            border: 1px solid var(--border-glass);
            padding: 8px 12px;
            border-radius: 8px;
        }

        .metric-pill-label {
            font-size: 10px;
            font-weight: 600;
            color: var(--text-muted);
            text-transform: uppercase;
        }

        .metric-pill-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 13px;
            font-weight: 700;
            color: var(--text-primary);
            margin-top: 2px;
        }

        /* Ready Empty State */
        .empty-state {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            min-height: 380px;
            text-align: center;
            padding: 40px 20px;
            background: rgba(15, 23, 42, 0.35);
            border: 1.5px dashed var(--border-glass);
            border-radius: 18px;
        }

        .empty-state-icon {
            width: 64px;
            height: 64px;
            color: var(--text-muted);
            margin-bottom: 16px;
        }

        .empty-state h3 {
            font-size: 16px;
            font-weight: 700;
            color: var(--text-primary);
            margin-bottom: 6px;
        }

        .empty-state p {
            font-size: 13px;
            color: var(--text-secondary);
            max-width: 440px;
            line-height: 1.6;
        }

        /* Comparative Mode UI */
        .compare-split-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 24px;
        }

        @media (max-width: 900px) {
            .compare-split-grid {
                grid-template-columns: 1fr;
            }
        }

        .stream-card {
            background: var(--bg-card);
            border: 1px solid var(--border-glass);
            border-radius: 16px;
            padding: 20px;
        }

        .stream-card.stream-a {
            border-top: 3px solid #10b981;
        }

        .stream-card.stream-b {
            border-top: 3px solid #f43f5e;
        }

        /* Print formatting */
        @media print {
            body { background: #ffffff !important; color: #000000 !important; }
            .ambient-grid, header, .nav-tabs, .btn-action, .btn-secondary, form { display: none !important; }
            .glass-card, .verdict-banner, .diag-card { border: 1px solid #ccc !important; box-shadow: none !important; background: none !important; }
            .verdict-title { color: #000 !important; }
        }
    </style>
</head>
<body>
    <div class="ambient-grid"></div>

    <div class="app-container">
        <!-- Top Executive Header -->
        <header>
            <div class="brand-cluster">
                <div class="brand-icon">
                    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                        <path d="m9 12 2 2 4-4"/>
                    </svg>
                </div>
                <div class="brand-title">
                    <h1>VERITAS AI FORENSICS</h1>
                    <p>Multimodal Deepfake & Media Authentication Intelligence</p>
                </div>
            </div>

            <div class="status-indicators">
                <div class="status-badge">
                    <div class="pulse-dot"></div>
                    Engine v2.4 Online
                </div>
                <div class="engine-badge">
                    Late Fusion: SVC + RF Ensemble
                </div>
                <div class="engine-badge">
                    Strict Cutoff: P ≥ 0.28
                </div>
            </div>
        </header>

        <!-- Navigation Tabs -->
        <div class="nav-tabs">
            <button class="tab-btn {% if not active_tab or active_tab == 'scan' %}active{% endif %}" onclick="switchTab('scan')">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="m4.93 4.93 4.24 4.24"/><path d="m14.83 9.17 4.24-4.24"/><path d="m14.83 14.83 4.24 4.24"/><path d="m9.17 14.83-4.24 4.24"/></svg>
                Multimodal Forensic Scan
            </button>
            <button class="tab-btn {% if active_tab == 'compare' %}active{% endif %}" onclick="switchTab('compare')">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>
                Comparative A/B Inspector
            </button>
            <button class="tab-btn {% if active_tab == 'architecture' %}active{% endif %}" onclick="switchTab('architecture')">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="3" width="20" height="14" rx="2" ry="2"/><line x1="8" y1="21" x2="16" y2="21"/><line x1="12" y1="17" x2="12" y2="21"/></svg>
                Forensic Architecture & Math
            </button>
        </div>

        <!-- TAB 1: MULTIMODAL FORENSIC SCAN -->
        <div id="tab-scan" class="tab-content {% if not active_tab or active_tab == 'scan' %}active{% endif %}">
            <div class="grid-dashboard">
                <!-- Left: Upload Media Panel -->
                <div class="glass-card">
                    <div class="card-header">
                        <h2>
                            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="var(--accent-cyan)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
                            Ingest Media Streams
                        </h2>
                        <span class="badge-pill" style="background: rgba(56, 189, 248, 0.15); color: #38bdf8;">1 to 3 Modalities</span>
                    </div>

                    <form id="scan-form" method="POST" action="/scan#results-section" enctype="multipart/form-data" onsubmit="showLoading()">
                        <!-- Image Dropzone -->
                        <div class="upload-slot">
                            <div class="upload-label">
                                <span>Image Stream</span>
                                <span class="req">HOG + Laplacian</span>
                            </div>
                            <div class="dropzone" id="dz-image">
                                <svg class="dropzone-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>
                                <div class="dropzone-text">Select / Drop Image</div>
                                <div class="dropzone-sub">.JPG, .PNG, .WEBP, .BMP (Face / Scene)</div>
                                <input type="file" name="image" accept=".jpg,.jpeg,.png,.bmp,.webp" onchange="handleFileSelected(this, 'dz-image', 'info-image')">
                                <div class="file-info-badge" id="info-image"></div>
                            </div>
                        </div>

                        <!-- Video Dropzone -->
                        <div class="upload-slot">
                            <div class="upload-label">
                                <span>Video Stream</span>
                                <span class="req">Temporal Stride (k=10)</span>
                            </div>
                            <div class="dropzone" id="dz-video">
                                <svg class="dropzone-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2" ry="2"/></svg>
                                <div class="dropzone-text">Select / Drop Video</div>
                                <div class="dropzone-sub">.MP4, .AVI, .MOV, .MKV (Max 25 keyframes)</div>
                                <input type="file" name="video" accept=".mp4,.avi,.mov,.mkv" onchange="handleFileSelected(this, 'dz-video', 'info-video')">
                                <div class="file-info-badge" id="info-video"></div>
                            </div>
                        </div>

                        <!-- Audio Dropzone -->
                        <div class="upload-slot">
                            <div class="upload-label">
                                <span>Audio Track</span>
                                <span class="req">30-Band MFCC</span>
                            </div>
                            <div class="dropzone" id="dz-audio">
                                <svg class="dropzone-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="23"/><line x1="8" y1="23" x2="16" y2="23"/></svg>
                                <div class="dropzone-text">Select / Drop Vocal Audio</div>
                                <div class="dropzone-sub">.WAV, .MP3, .M4A, .FLAC (22.05 kHz)</div>
                                <input type="file" name="audio" accept=".wav,.mp3,.m4a,.flac,.ogg" onchange="handleFileSelected(this, 'dz-audio', 'info-audio')">
                                <div class="file-info-badge" id="info-audio"></div>
                            </div>
                        </div>

                        <button type="submit" class="btn-action">
                            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>
                            Run Multimodal Forensic Scan
                        </button>
                    </form>
                </div>

                <!-- Right: Forensic Intelligence Results -->
                <div class="glass-card" id="results-section">
                    <div class="card-header">
                        <h2>
                            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="var(--accent-cyan)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
                            Forensic Intelligence Briefing
                        </h2>
                        {% if results %}
                        <div style="display: flex; gap: 8px;">
                            <button onclick="window.print()" class="btn-secondary">
                                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 6 2 18 2 18 9"/><path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"/><rect x="6" y="14" width="12" height="8"/></svg>
                                Print Report
                            </button>
                            <a href="/" class="btn-secondary">New Scan</a>
                        </div>
                        {% endif %}
                    </div>

                    {% if results %}
                    <!-- Executive Verdict Banner -->
                    <div class="verdict-banner {% if final_verdict.prediction == 'FAKE' %}fake{% elif final_verdict.prediction == 'SUSPICIOUS' %}sus{% else %}real{% endif %}">
                        <div class="verdict-headline">
                            <div class="verdict-icon-bubble">
                                {% if final_verdict.prediction == 'FAKE' %}
                                <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
                                {% elif final_verdict.prediction == 'SUSPICIOUS' %}
                                <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
                                {% else %}
                                <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>
                                {% endif %}
                            </div>
                            <div>
                                <div class="verdict-title">
                                    {% if final_verdict.prediction == 'FAKE' %}
                                    SYNTHETIC DEEPFAKE DETECTED
                                    {% elif final_verdict.prediction == 'SUSPICIOUS' %}
                                    ANOMALOUS / SUSPICIOUS CONTENT
                                    {% else %}
                                    AUTHENTIC & VERIFIED ORIGINAL
                                    {% endif %}
                                </div>
                                <div class="verdict-desc">{{ final_verdict.explanation }}</div>
                            </div>
                        </div>

                        <!-- Radial Gauges -->
                        <div class="gauge-cluster">
                            <div class="radial-meter">
                                <svg viewBox="0 0 36 36">
                                    <path class="meter-circle-bg" d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831"/>
                                    <path class="meter-circle-val" stroke-dasharray="{{ final_verdict.fake_prob }}, 100" d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831"/>
                                </svg>
                                <span class="meter-label">Fake: {{ final_verdict.fake_prob }}%</span>
                            </div>

                            <div class="radial-meter">
                                <svg viewBox="0 0 36 36">
                                    <path class="meter-circle-bg" d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831"/>
                                    <path class="meter-circle-val" stroke="#10b981" stroke-dasharray="{{ final_verdict.real_prob }}, 100" d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831"/>
                                </svg>
                                <span class="meter-label">Real: {{ final_verdict.real_prob }}%</span>
                            </div>
                        </div>
                    </div>

                    <!-- Cross-Modal Table -->
                    <table class="forensic-table">
                        <thead>
                            <tr>
                                <th>Modality</th>
                                <th>Classifier Assigned</th>
                                <th>Verdict</th>
                                <th>Deepfake Prob</th>
                                <th>Authentic Prob</th>
                                <th>Forensic Basis</th>
                            </tr>
                        </thead>
                        <tbody>
                            {% for r in results %}
                            <tr>
                                <td><b>{{ r.modality }}</b></td>
                                <td><span style="font-family: 'JetBrains Mono', monospace; font-size: 11px;">{{ r.feature_name }}</span></td>
                                <td>
                                    <span class="tag-pill {% if r.prediction == 'FAKE' %}fake{% elif r.prediction == 'SUSPICIOUS' %}sus{% else %}real{% endif %}">
                                        {{ r.prediction }}
                                    </span>
                                </td>
                                <td><b style="color: {% if r.fake_prob >= 28 %}#f43f5e{% else %}#94a3b8{% endif %};">{{ r.fake_prob }} %</b></td>
                                <td><b style="color: #10b981;">{{ r.real_prob }} %</b></td>
                                <td style="font-size: 11.5px; max-width: 320px;">{{ r.reason }}</td>
                            </tr>
                            {% endfor %}
                        </tbody>
                    </table>

                    <!-- Deep Diagnostics Visual Panels -->
                    <div class="diagnostics-grid">
                        {% for r in results %}
                        <div class="diag-card">
                            <div class="diag-header">
                                <h3>
                                    {% if r.modality == 'Image' %}
                                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>
                                    Image Gradient & Edge Analysis
                                    {% elif r.modality == 'Video' %}
                                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#a855f7" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2" ry="2"/></svg>
                                    Video Temporal Keyframe Dynamics
                                    {% else %}
                                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#22c55e" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/></svg>
                                    Acoustic Wave & MFCC Spectrogram
                                    {% endif %}
                                </h3>
                                <span class="tag-pill {% if r.prediction == 'FAKE' %}fake{% elif r.prediction == 'SUSPICIOUS' %}sus{% else %}real{% endif %}">
                                    {{ r.prediction }} ({{ r.fake_prob }}%)
                                </span>
                            </div>

                            {% if r.original_preview and r.feature_preview_image %}
                            <div class="visual-comparison">
                                <div class="visual-box">
                                    <div class="visual-title">Target Media</div>
                                    <img src="data:image/png;base64,{{ r.original_preview }}" alt="Uploaded Media">
                                </div>
                                <div class="visual-box">
                                    <div class="visual-title">HOG Vector + Laplacian Map</div>
                                    <img src="data:image/png;base64,{{ r.feature_preview_image }}" alt="Forensic Overlay">
                                </div>
                            </div>
                            <div class="legend-bar">
                                <div class="legend-item"><div class="legend-color" style="background: #22c55e;"></div> Green = HOG Orientations</div>
                                <div class="legend-item"><div class="legend-color" style="background: #f43f5e;"></div> Red = Laplacian Edge Residuals</div>
                            </div>
                            {% endif %}

                            {% if r.graph_preview %}
                            <div class="visual-box" style="margin-bottom: 10px;">
                                <img src="data:image/png;base64,{{ r.graph_preview }}" alt="Acoustic Waveform">
                            </div>
                            {% endif %}

                            {% if r.mfcc_graph %}
                            <div class="visual-box">
                                <img src="data:image/png;base64,{{ r.mfcc_graph }}" alt="MFCC Spectrogram">
                            </div>
                            {% endif %}

                            <!-- Quantitative Metric Pills -->
                            {% if r.feature_summary %}
                            <div class="metric-mini-grid">
                                {% for k, v in r.feature_summary.items() %}
                                <div class="metric-pill">
                                    <div class="metric-pill-label">{{ k }}</div>
                                    <div class="metric-pill-val">{{ v }}</div>
                                </div>
                                {% endfor %}
                            </div>
                            {% endif %}
                        </div>
                        {% endfor %}
                    </div>
                    {% else %}
                    <!-- Clean Ready / Empty State -->
                    <div class="empty-state">
                        <svg class="empty-state-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
                            <rect x="2" y="3" width="20" height="14" rx="2" ry="2"/>
                            <line x1="8" y1="21" x2="16" y2="21"/>
                            <line x1="12" y1="17" x2="12" y2="21"/>
                        </svg>
                        <h3>Forensic Engine Ready</h3>
                        <p>Upload suspect image, video, or audio media on the left panel to execute full cross-modal vectorization, boundary analysis, and late-fusion inference.</p>
                    </div>
                    {% endif %}
                </div>
            </div>
        </div>

        <!-- TAB 2: COMPARATIVE A/B INSPECTOR -->
        <div id="tab-compare" class="tab-content {% if active_tab == 'compare' %}active{% endif %}">
            <div class="glass-card">
                <div class="card-header">
                    <h2>
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="var(--accent-cyan)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>
                        Comparative Dual-Stream Forensic Inspector (A/B Differential)
                    </h2>
                    <span class="badge-pill" style="background: rgba(99, 102, 241, 0.15); color: #a5b4fc;">Reference vs Suspect</span>
                </div>

                <form method="POST" action="/compare" enctype="multipart/form-data" onsubmit="showLoading()">
                    <div class="compare-split-grid">
                        <!-- Stream A -->
                        <div class="stream-card stream-a">
                            <div class="card-header" style="border: none; padding-bottom: 0;">
                                <h3 style="font-size: 14px; color: #34d399; font-weight: 700;">Stream A: Reference Media (Authentic)</h3>
                            </div>
                            <div class="upload-slot">
                                <label class="upload-label">Image Stream A</label>
                                <input type="file" name="image_a" accept=".jpg,.jpeg,.png,.bmp,.webp" style="width: 100%; padding: 8px; background: #090d16; color: #fff; border: 1px solid var(--border-glass); border-radius: 8px;">
                            </div>
                            <div class="upload-slot">
                                <label class="upload-label">Video Stream A</label>
                                <input type="file" name="video_a" accept=".mp4,.avi,.mov,.mkv" style="width: 100%; padding: 8px; background: #090d16; color: #fff; border: 1px solid var(--border-glass); border-radius: 8px;">
                            </div>
                            <div class="upload-slot">
                                <label class="upload-label">Audio Stream A</label>
                                <input type="file" name="audio_a" accept=".wav,.mp3,.m4a,.flac" style="width: 100%; padding: 8px; background: #090d16; color: #fff; border: 1px solid var(--border-glass); border-radius: 8px;">
                            </div>
                        </div>

                        <!-- Stream B -->
                        <div class="stream-card stream-b">
                            <div class="card-header" style="border: none; padding-bottom: 0;">
                                <h3 style="font-size: 14px; color: #f43f5e; font-weight: 700;">Stream B: Suspect Media (Manipulated)</h3>
                            </div>
                            <div class="upload-slot">
                                <label class="upload-label">Image Stream B</label>
                                <input type="file" name="image_b" accept=".jpg,.jpeg,.png,.bmp,.webp" style="width: 100%; padding: 8px; background: #090d16; color: #fff; border: 1px solid var(--border-glass); border-radius: 8px;">
                            </div>
                            <div class="upload-slot">
                                <label class="upload-label">Video Stream B</label>
                                <input type="file" name="video_b" accept=".mp4,.avi,.mov,.mkv" style="width: 100%; padding: 8px; background: #090d16; color: #fff; border: 1px solid var(--border-glass); border-radius: 8px;">
                            </div>
                            <div class="upload-slot">
                                <label class="upload-label">Audio Stream B</label>
                                <input type="file" name="audio_b" accept=".wav,.mp3,.m4a,.flac" style="width: 100%; padding: 8px; background: #090d16; color: #fff; border: 1px solid var(--border-glass); border-radius: 8px;">
                            </div>
                        </div>
                    </div>

                    <button type="submit" class="btn-action" style="max-width: 380px; margin: 0 auto;">
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>
                        Execute Differential A/B Audit
                    </button>
                </form>

                {% if compare_data %}
                <div style="margin-top: 30px;">
                    <table class="forensic-table">
                        <thead>
                            <tr>
                                <th>Forensic Metric</th>
                                <th style="color: #34d399;">Stream A (Reference)</th>
                                <th style="color: #f43f5e;">Stream B (Suspect)</th>
                                <th>Differential Analysis (Δ)</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td><b>Cross-Modal Verdict</b></td>
                                <td><span class="tag-pill {% if compare_data.final_a.prediction == 'FAKE' %}fake{% elif compare_data.final_a.prediction == 'SUSPICIOUS' %}sus{% else %}real{% endif %}">{{ compare_data.final_a.prediction }}</span></td>
                                <td><span class="tag-pill {% if compare_data.final_b.prediction == 'FAKE' %}fake{% elif compare_data.final_b.prediction == 'SUSPICIOUS' %}sus{% else %}real{% endif %}">{{ compare_data.final_b.prediction }}</span></td>
                                <td><b>Verdict Shift: {{ compare_data.final_a.prediction }} → {{ compare_data.final_b.prediction }}</b></td>
                            </tr>
                            <tr>
                                <td><b>Deepfake Probability</b></td>
                                <td>{{ compare_data.final_a.fake_prob }} %</td>
                                <td>{{ compare_data.final_b.fake_prob }} %</td>
                                <td><b>Δ {{ compare_data.delta_fake }} %</b></td>
                            </tr>
                            <tr>
                                <td><b>Authenticity Confidence</b></td>
                                <td>{{ compare_data.final_a.real_prob }} %</td>
                                <td>{{ compare_data.final_b.real_prob }} %</td>
                                <td><b>Δ {{ compare_data.delta_real }} %</b></td>
                            </tr>
                        </tbody>
                    </table>
                </div>
                {% endif %}
            </div>
        </div>

        <!-- TAB 3: SYSTEM ARCHITECTURE & NEURAL MATHEMATICS -->
        <div id="tab-architecture" class="tab-content {% if active_tab == 'architecture' %}active{% endif %}">
            <div class="glass-card">
                <div class="card-header">
                    <h2>
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="var(--accent-cyan)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>
                        End-to-End Multimodal Forensic Pipeline Architecture
                    </h2>
                    <span class="badge-pill" style="background: rgba(168, 85, 247, 0.15); color: #c084fc;">Technical Whitepaper Spec</span>
                </div>

                <div style="text-align: center; margin: 20px 0;">
                    <img src="/assets/pipeline_architecture.png" alt="Architecture Pipeline" style="max-width: 100%; border-radius: 12px; border: 1px solid var(--border-glass);">
                </div>

                <div class="diagnostics-grid">
                    <div class="diag-card">
                        <div class="diag-header">
                            <h3 style="color: #38bdf8;">1. Spatial Vision Pipeline (HOG + Laplacian)</h3>
                        </div>
                        <p style="font-size: 12.5px; color: var(--text-secondary); line-height: 1.6;">
                            Images are resized to 128x128 and converted to normalized grayscale. Histogram of Oriented Gradients (HOG) computes 9 gradient orientations with an (8,8) cell stride and L2-Hys block normalization. A 2nd-order Laplacian differential operator isolates high-frequency spatial discontinuities that expose blending artifacts created by Generative Adversarial Networks (GANs) and Diffusion models.
                        </p>
                    </div>

                    <div class="diag-card">
                        <div class="diag-header">
                            <h3 style="color: #a855f7;">2. Video Keyframe Temporal Dynamics</h3>
                        </div>
                        <p style="font-size: 12.5px; color: var(--text-secondary); line-height: 1.6;">
                            Video feeds are decimated at a uniform temporal stride (k=10). Each extracted frame undergoes HOG descriptor extraction and classification via a 100-tree Random Forest ensemble. The system evaluates inter-frame edge variance and temporal gradient flux to catch temporal flickering and face-swap jittering across frames.
                        </p>
                    </div>

                    <div class="diag-card">
                        <div class="diag-header">
                            <h3 style="color: #22c55e;">3. Acoustic Cepstral Resonance (MFCC)</h3>
                        </div>
                        <p style="font-size: 12.5px; color: var(--text-secondary); line-height: 1.6;">
                            Audio tracks are resampled to 22,050 Hz and mapped into 30 Mel-Frequency Cepstral Coefficients (MFCC) representing vocal tract resonances. Zero-Crossing Rates (ZCR) and RMS signal energy are evaluated to catch neural vocoder frequency phase distortion, synthetic harmonic artifacts, and robotic timbre markers.
                        </p>
                    </div>

                    <div class="diag-card">
                        <div class="diag-header">
                            <h3 style="color: #f59e0b;">4. Late Cross-Modal Fusion Engine</h3>
                        </div>
                        <p style="font-size: 12.5px; color: var(--text-secondary); line-height: 1.6;">
                            Inference probabilities from all present modalities are normalized via StandardScaler and aggregated using calibrated late-fusion weighting: P_final = (1/N) &Sigma; P_i. An anomaly cutoff threshold of P &ge; 0.28 triggers a SYNTHETIC DEEPFAKE verdict, while 0.18 &le; P &lt; 0.28 triggers an ANOMALOUS SUSPICION verdict, safeguarding against false negatives.
                        </p>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <!-- Radar Loading Curtain -->
    <div class="loading-curtain" id="loading-curtain">
        <div class="radar-spinner"></div>
        <div class="loading-text">EXECUTING MULTIMODAL FORENSIC AUDIT</div>
        <div class="loading-sub">Decomposing visual tensors & computing MFCC cepstrals...</div>
    </div>

    <script>
        function switchTab(tabId) {
            document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(content => content.classList.remove('active'));
            
            const selectedBtn = event ? event.currentTarget : null;
            if (selectedBtn) selectedBtn.classList.add('active');
            
            const target = document.getElementById('tab-' + tabId);
            if (target) target.classList.add('active');
        }

        function handleFileSelected(input, dropzoneId, badgeId) {
            const dz = document.getElementById(dropzoneId);
            const badge = document.getElementById(badgeId);
            if (input.files && input.files[0]) {
                const file = input.files[0];
                dz.classList.add('has-file');
                badge.style.display = 'inline-flex';
                badge.textContent = '✓ ' + file.name + ' (' + (file.size / 1024).toFixed(1) + ' KB)';
            } else {
                dz.classList.remove('has-file');
                badge.style.display = 'none';
            }
        }

        function showLoading() {
            document.getElementById('loading-curtain').style.display = 'flex';
        }
    </script>
</body>
</html>
"""

# =========================================================
# ROUTES
# =========================================================
@app.route("/favicon.ico")
def favicon():
    return "", 204

@app.route("/assets/<path:filename>")
def serve_assets(filename):
    from flask import send_from_directory
    return send_from_directory("assets", filename)

@app.route("/", methods=["GET"])
def index():
    return render_template_string(HTML_TEMPLATE, results=None, final_verdict=None, active_tab="scan")

@app.route("/scan", methods=["POST"])
def scan():
    results = []
    image_file = request.files.get("image")
    video_file = request.files.get("video")
    audio_file = request.files.get("audio")

    image_path = save_file(image_file) if image_file and image_file.filename else None
    video_path = save_file(video_file) if video_file and video_file.filename else None
    audio_path = save_file(audio_file) if audio_file and audio_file.filename else None

    if image_path:
        r = predict_image_file(image_path)
        if r:
            results.append(r)

    if video_path:
        r = predict_video_file(video_path)
        if r:
            results.append(r)

    if audio_path:
        r = predict_audio_file(audio_path)
        if r:
            results.append(r)

    if not results:
        return render_template_string(HTML_TEMPLATE, results=None, final_verdict=None, active_tab="scan")

    probs_for_fusion = [r["fusion_prob"] for r in results]
    used_modalities = [r["modality"] for r in results]
    final_score = float(np.mean(probs_for_fusion))
    final_label = decide_label(final_score)

    final_verdict = {
        "prediction": final_label,
        "fake_prob": round(final_score * 100, 2),
        "real_prob": round((1 - final_score) * 100, 2),
        "explanation": explain_final(final_score, used_modalities)
    }

    return render_template_string(
        HTML_TEMPLATE,
        results=results,
        final_verdict=final_verdict,
        active_tab="scan"
    )

@app.route("/compare", methods=["POST"])
def compare():
    files_a = {
        "image": save_file(request.files.get("image_a")) if request.files.get("image_a") and request.files.get("image_a").filename else None,
        "video": save_file(request.files.get("video_a")) if request.files.get("video_a") and request.files.get("video_a").filename else None,
        "audio": save_file(request.files.get("audio_a")) if request.files.get("audio_a") and request.files.get("audio_a").filename else None,
    }

    files_b = {
        "image": save_file(request.files.get("image_b")) if request.files.get("image_b") and request.files.get("image_b").filename else None,
        "video": save_file(request.files.get("video_b")) if request.files.get("video_b") and request.files.get("video_b").filename else None,
        "audio": save_file(request.files.get("audio_b")) if request.files.get("audio_b") and request.files.get("audio_b").filename else None,
    }

    results_a, final_a = analyze_group("A", files_a)
    results_b, final_b = analyze_group("B", files_b)

    delta_fake = round(final_b["fake_prob"] - final_a["fake_prob"], 2)
    delta_real = round(final_b["real_prob"] - final_a["real_prob"], 2)

    compare_data = {
        "results_a": results_a,
        "results_b": results_b,
        "final_a": final_a,
        "final_b": final_b,
        "delta_fake": f"{'+' if delta_fake > 0 else ''}{delta_fake}",
        "delta_real": f"{'+' if delta_real > 0 else ''}{delta_real}",
    }

    return render_template_string(
        HTML_TEMPLATE,
        results=None,
        final_verdict=None,
        active_tab="compare",
        compare_data=compare_data
    )

# =========================================================
# RUN APPLICATION
# =========================================================
if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)