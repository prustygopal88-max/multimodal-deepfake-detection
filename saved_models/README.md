# Model Checkpoints & Pretrained Weights

This directory holds the serialized pre-trained machine learning models and feature scalers for the multimodal detection pipeline.

## Files
- `img_model.pkl` (~268 MB) - Scikit-learn Support Vector Machine (SVC) trained on 128x128 HOG visual features. *(Exceeds GitHub's 100MB single-file limit; store via Git LFS or external release download)*.
- `img_scaler.pkl` (~195 KB) - StandardScaler for HOG visual feature descriptors.
- `frm_model.pkl` (~5.9 MB) - Random Forest Classifier (100 estimators) trained on video keyframe features.
- `frm_scaler.pkl` (~195 KB) - StandardScaler for video frame descriptors.
- `aud_model.pkl` (~4.0 MB) - Scikit-learn Support Vector Machine (SVC) trained on 30-band MFCC acoustic features.
- `aud_scaler.pkl` (~8 KB) - StandardScaler for MFCC acoustic features.

## Note on GitHub File Size Limit
GitHub enforces a strict **100 MB maximum file size limit**. Since `img_model.pkl` is ~268 MB, either:
1. Use **Git LFS** (`git lfs track "saved_models/*.pkl"`), or
2. Download pre-trained weights from your repository's **GitHub Releases** / cloud storage, or
3. Retrain locally by running `python train.py`.
