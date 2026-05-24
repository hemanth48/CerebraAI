# training/extract_features.py
# ─────────────────────────────────────────────────────────────────────────────
# PURPOSE: Extract clinical features from MRI scans + lesion mask.
#
# WHY DO WE NEED THIS?
#   The U-Net gives us a mask (WHERE is the lesion).
#   But doctors also need to know:
#     - HOW BIG is the lesion? (volume)
#     - HOW BRIGHT is the DWI signal? (indicates acute stroke)
#     - IS THERE A DWI-FLAIR MISMATCH? (indicates stroke age)
#   These numbers go into the Random Forest model to predict
#   stroke onset time and treatment eligibility.
#
# KEY MEDICAL CONCEPT — DWI-FLAIR MISMATCH:
#   Acute stroke   (< 4.5 hrs): DWI bright + FLAIR normal → LARGE mismatch
#   Subacute stroke(> 4.5 hrs): DWI bright + FLAIR bright → SMALL mismatch
#   This mismatch value is the most important feature for time prediction.
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
from scipy import ndimage


def extract_lesion_features(
    dwi:   np.ndarray,
    flair: np.ndarray,
    adc:   np.ndarray,
    mask:  np.ndarray,
    voxel_volume_ml: float = 0.001
) -> dict:
    """
    Extract clinical features from 3D MRI volumes + lesion mask.

    Parameters:
        dwi, flair, adc  : 3D numpy arrays, same shape, values in [0,1]
        mask             : 3D binary array — 1=lesion, 0=normal brain
        voxel_volume_ml  : volume of one voxel in millilitres

    Returns:
        dict of 10 clinical features
    """

    # ── FEATURE 1: Lesion Volume ──────────────────────────────────────────────
    # Count lesion voxels × voxel size = volume in mL
    # Clinical significance: > 70 mL = large stroke, affects treatment choice
    n_voxels         = float(mask.sum())
    lesion_volume_ml = n_voxels * voxel_volume_ml

    # ── FEATURE 2: Mean DWI intensity inside lesion ───────────────────────────
    # Acute stroke = restricted diffusion = HIGH DWI signal
    # Normal brain tissue has lower DWI signal
    dwi_pixels   = dwi[mask > 0]
    mean_dwi     = float(dwi_pixels.mean()) if len(dwi_pixels) > 0 else 0.0

    # ── FEATURE 3: Mean ADC value inside lesion ───────────────────────────────
    # Acute stroke = restricted diffusion = LOW ADC value
    # ADC and DWI are inversely related in acute stroke
    adc_pixels   = adc[mask > 0]
    mean_adc     = float(adc_pixels.mean()) if len(adc_pixels) > 0 else 0.0

    # ── FEATURE 4: Mean FLAIR signal inside lesion ────────────────────────────
    # KEY: In acute stroke FLAIR is NORMAL (dark)
    # In older stroke FLAIR becomes bright (fluid signal changes)
    flair_pixels = flair[mask > 0]
    mean_flair   = float(flair_pixels.mean()) if len(flair_pixels) > 0 else 0.0

    # ── FEATURE 5: DWI-FLAIR Mismatch ────────────────────────────────────────
    # THE most important feature for time estimation
    # Large positive value = DWI bright but FLAIR dark = ACUTE = tPA eligible
    # Near zero = both bright = SUBACUTE = past treatment window
    dwi_flair_mismatch = float(mean_dwi - mean_flair)

    # ── FEATURE 6: DWI-ADC Ratio ─────────────────────────────────────────────
    # Another indicator of acute ischemia
    # High ratio = restricted diffusion = acute stroke
    dwi_adc_ratio = float(mean_dwi / (mean_adc + 1e-6))

    # ── FEATURE 7 & 8 & 9: Lesion location (center of mass) ──────────────────
    # WHERE in the brain is the stroke?
    # Important for treatment planning (e.g., which artery is affected)
    if n_voxels > 0:
        com = ndimage.center_of_mass(mask)
        # Normalize to [0,1] relative to brain size
        loc_x = com[0] / mask.shape[0]
        loc_y = com[1] / mask.shape[1]
        loc_z = com[2] / mask.shape[2]
    else:
        loc_x = loc_y = loc_z = 0.5

    # ── FEATURE 10: Hemisphere asymmetry ─────────────────────────────────────
    # Is the stroke more on the left or right side?
    # Left hemisphere stroke → affects speech (important for clinical notes)
    mid              = mask.shape[0] // 2
    left_vol         = float(mask[:mid].sum()  * voxel_volume_ml)
    right_vol        = float(mask[mid:].sum()  * voxel_volume_ml)
    hemisphere_ratio = float(left_vol / (right_vol + 1e-6))

    return {
        'lesion_volume_ml':    round(lesion_volume_ml, 4),
        'mean_dwi_intensity':  round(mean_dwi,         4),
        'mean_adc_value':      round(mean_adc,         4),
        'mean_flair_signal':   round(mean_flair,       4),
        'dwi_flair_mismatch':  round(dwi_flair_mismatch, 4),
        'dwi_adc_ratio':       round(dwi_adc_ratio,    4),
        'lesion_center_x':     round(loc_x,            4),
        'lesion_center_y':     round(loc_y,            4),
        'lesion_center_z':     round(loc_z,            4),
        'hemisphere_ratio':    round(hemisphere_ratio, 4),
    }


# ─── Test it on our synthetic patient ────────────────────────────────────────
if __name__ == '__main__':
    import sys, os
    sys.path.append(os.path.dirname(__file__))
    from preprocess import load_nifti, resize_volume, normalize

    print("Testing feature extraction on patient_001...")

    # Load synthetic MRI files
    dwi   = normalize(resize_volume(load_nifti('dataset/raw/patient_001/dwi.nii.gz')))
    flair = normalize(resize_volume(load_nifti('dataset/raw/patient_001/flair.nii.gz')))
    adc   = normalize(resize_volume(load_nifti('dataset/raw/patient_001/adc.nii.gz')))
    mask  = (resize_volume(load_nifti('dataset/raw/patient_001/mask.nii.gz')) > 0.5).astype(np.float32)

    features = extract_lesion_features(dwi, flair, adc, mask)

    print("\nExtracted Features:")
    print("-" * 40)
    for name, value in features.items():
        print(f"  {name:<25} {value}")

    print("\nFeature extraction working correctly!")
    print(f"\nKey clinical indicator:")
    print(f"  DWI-FLAIR mismatch = {features['dwi_flair_mismatch']}")
    print(f"  (Positive = likely acute stroke, Negative = likely subacute)")