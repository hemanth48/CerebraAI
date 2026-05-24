import torch
import pickle
import json
import numpy as np
from pathlib import Path
import sys
import os

# Add training folder to path so we can import shared code
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'training'))

from preprocess import stack_modalities, load_nifti, resize_volume, normalize
from extract_features import extract_lesion_features
from unet import UNet
from visualize import generate_heatmap


# ─── Base project directory ──────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent


# ─── Device setup ────────────────────────────────────────────────────────────
def get_device():
    if torch.backends.mps.is_available():
        return torch.device('mps')
    elif torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


DEVICE = get_device()
print(f"Inference device: {DEVICE}")


# ─── Load all models once at startup ─────────────────────────────────────────
def load_all_models():

    print("Loading models...")

    # U-Net segmentation model
    unet = UNet(in_channels=3, out_channels=1).to(DEVICE)

    unet_path = BASE_DIR / 'models/segmentation/best_unet.pth'

    if not unet_path.exists():
        raise FileNotFoundError(
            f"U-Net weights not found at {unet_path}. "
            "Run training/train_segmentation.py first."
        )

    unet.load_state_dict(
        torch.load(str(unet_path), map_location=DEVICE)
    )

    unet.eval()

    print("  U-Net loaded")

    # Prediction model paths
    time_path   = BASE_DIR / 'models/prediction/time_model.pkl'
    elig_path   = BASE_DIR / 'models/prediction/eligibility_model.pkl'
    scaler_path = BASE_DIR / 'models/prediction/scaler.pkl'

    for p in [time_path, elig_path, scaler_path]:

        if not p.exists():
            raise FileNotFoundError(
                f"Model not found at {p}. "
                "Run training/train_prediction.py first."
            )

    with open(time_path, 'rb') as f:
        time_model = pickle.load(f)

    with open(elig_path, 'rb') as f:
        elig_model = pickle.load(f)

    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)

    print("  Prediction models loaded")
    print("All models ready!\n")

    return unet, time_model, elig_model, scaler


# Load models once at startup
_unet, _time_model, _elig_model, _scaler = load_all_models()


FEATURE_COLS = [
    'lesion_volume_ml',
    'mean_dwi_intensity',
    'mean_adc_value',
    'mean_flair_signal',
    'dwi_flair_mismatch',
    'dwi_adc_ratio',
    'lesion_center_x',
    'lesion_center_y',
    'lesion_center_z',
    'hemisphere_ratio',
]


# ─── Full inference pipeline ─────────────────────────────────────────────────
def run_full_pipeline(
    dwi_path: str,
    flair_path: str,
    adc_path: str,
    session_id: str,
) -> dict:

    # ── Step 1: Preprocess ───────────────────────────────────────────────────
    volume = stack_modalities(dwi_path, flair_path, adc_path)

    dwi_3d   = normalize(resize_volume(load_nifti(dwi_path)))
    flair_3d = normalize(resize_volume(load_nifti(flair_path)))
    adc_3d   = normalize(resize_volume(load_nifti(adc_path)))

    # ── Step 2: Segmentation ─────────────────────────────────────────────────
    mid_idx = volume.shape[1] // 2

    img_slice = volume[:, mid_idx, :, :]

    img_tensor = torch.from_numpy(img_slice).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        mask_pred = _unet(img_tensor)

    mask_2d = mask_pred.squeeze().cpu().numpy()

    mask_3d = np.zeros_like(dwi_3d)

    binary_mask_2d = (mask_2d > 0.5).astype(np.float32)

    mask_3d[mid_idx, :, :] = binary_mask_2d

    # ── Step 3: Feature Extraction ───────────────────────────────────────────
    features = extract_lesion_features(
        dwi=dwi_3d,
        flair=flair_3d,
        adc=adc_3d,
        mask=mask_3d,
    )

    # ── Step 4: Predictions ──────────────────────────────────────────────────
    feat_array = np.array([[features[k] for k in FEATURE_COLS]])

    feat_scaled = _scaler.transform(feat_array)

    onset_hrs = float(_time_model.predict(feat_scaled)[0])

    onset_hrs = max(0.1, round(onset_hrs, 1))

    elig_proba = float(_elig_model.predict_proba(feat_scaled)[0][1])

    tpa_eligible = bool(elig_proba > 0.5)

    confidence = round(elig_proba * 100, 1)

    # ── Step 5: Heatmap ──────────────────────────────────────────────────────
    dwi_slice = volume[0, mid_idx, :, :]

    heatmap_b64 = generate_heatmap(dwi_slice, mask_2d)

    # ── Step 6: Build Result ─────────────────────────────────────────────────
    stroke_detected = bool(features['lesion_volume_ml'] > 0.1)

    result = {
        'session_id': session_id,
        'stroke_detected': stroke_detected,
        'lesion_volume_ml': round(features['lesion_volume_ml'], 2),
        'onset_hours_ago': onset_hrs,
        'tpa_eligible': tpa_eligible,
        'confidence_pct': confidence,
        'features': features,
        'heatmap_base64': heatmap_b64,
    }

    # ── Save result ──────────────────────────────────────────────────────────
    uploads_dir = BASE_DIR / f'uploads/{session_id}'

    uploads_dir.mkdir(parents=True, exist_ok=True)

    result_path = uploads_dir / 'result.json'

    result_copy = {
        k: v for k, v in result.items()
        if k != 'heatmap_base64'
    }

    with open(result_path, 'w') as f:
        json.dump(result_copy, f, indent=2)

    return result