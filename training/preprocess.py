# training/preprocess.py
# ─────────────────────────────────────────────────────────────────────────────
# PURPOSE: Load raw NIfTI MRI scans, clean them up, and save as numpy arrays
#          that our U-Net model can train on.
#
# WHAT THIS FILE DOES STEP BY STEP:
#   1. Load .nii.gz files using nibabel
#   2. Resize every scan to the same shape (128 x 128 x 64)
#   3. Normalize intensity values to [0, 1]
#   4. Stack DWI + FLAIR + ADC into one 3-channel volume
#   5. Extract 2D slices + matching mask slices
#   6. Save as .npy files ready for training
# ─────────────────────────────────────────────────────────────────────────────

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from pathlib import Path


# ─── FUNCTION 1: Load a NIfTI file ───────────────────────────────────────────
def load_nifti(filepath: str) -> np.ndarray:
    """
    Load a .nii or .nii.gz file and return as float32 numpy array.
    nibabel reads the file and .get_fdata() extracts the 3D array.
    """
    img  = nib.load(filepath)
    data = img.get_fdata(dtype=np.float32)
    return data                              # Shape: (H, W, Depth)


# ─── FUNCTION 2: Normalize intensity ─────────────────────────────────────────
def normalize(volume: np.ndarray) -> np.ndarray:
    """
    Scale all pixel values to [0.0, 1.0].
    Different MRI scanners produce different brightness ranges.
    Normalization makes them all consistent for the model.
    """
    v_min = volume.min()
    v_max = volume.max()
    if v_max - v_min == 0:
        return volume                        # Avoid divide-by-zero on empty scans
    return (volume - v_min) / (v_max - v_min)


# ─── FUNCTION 3: Resize to standard dimensions ───────────────────────────────
def resize_volume(volume: np.ndarray,
                  target_shape=(128, 128, 64)) -> np.ndarray:
    """
    Resize a 3D MRI volume to target_shape using linear interpolation.
    All scans must be the same size before going into the model.
    SimpleITK handles the resampling correctly for medical images.
    """
    sitk_img       = sitk.GetImageFromArray(volume)
    original_size  = sitk_img.GetSize()      # (W, H, D) — note SimpleITK is W,H,D
    original_space = sitk_img.GetSpacing()

    # Calculate new voxel spacing to hit target size
    new_spacing = [
        (orig_sz * orig_sp) / tgt_sz
        for orig_sz, orig_sp, tgt_sz
        in zip(original_size, original_space, target_shape[::-1])
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(list(target_shape[::-1]))
    resampler.SetInterpolator(sitk.sitkLinear)

    resampled = resampler.Execute(sitk_img)
    return sitk.GetArrayFromImage(resampled)  # Returns (D, H, W)


# ─── FUNCTION 4: Stack 3 modalities into one volume ──────────────────────────
def stack_modalities(dwi_path: str,
                     flair_path: str,
                     adc_path: str,
                     target_shape=(128, 128, 64)) -> np.ndarray:
    """
    Load DWI, FLAIR, ADC — preprocess each — stack into one array.

    Think of this like RGB channels in a photo:
      Red channel   = DWI
      Green channel = FLAIR
      Blue channel  = ADC

    Returns shape: (3, 64, 128, 128)
                    ^   ^    ^    ^
                    |   |    |    width
                    |   |    height
                    |   depth slices
                    3 modality channels
    """
    dwi   = normalize(resize_volume(load_nifti(dwi_path),   target_shape))
    flair = normalize(resize_volume(load_nifti(flair_path), target_shape))
    adc   = normalize(resize_volume(load_nifti(adc_path),   target_shape))

    stacked = np.stack([dwi, flair, adc], axis=0)   # (3, D, H, W)
    return stacked.astype(np.float32)


# ─── FUNCTION 5: Extract 2D slices for training ──────────────────────────────
def extract_slices(volume_3d: np.ndarray,
                   mask_3d: np.ndarray,
                   start: int = 12,
                   end: int = 52):
    """
    Extract 2D slices from 3D volume for U-Net training.

    Why 2D slices? U-Net is trained on 2D images (like photos).
    We slice through the brain depth and extract individual frames.
    Slices 12-52 are the middle portion — where brain tissue is.
    Top and bottom slices are mostly empty (skull edges).

    volume_3d: (3, D, H, W) — 3 channels, D depth slices
    mask_3d:   (D, H, W)    — binary lesion mask

    Returns: list of (img_slice, mask_slice) pairs
    """
    slices = []
    for i in range(start, min(end, volume_3d.shape[1])):
        img_slice  = volume_3d[:, i, :, :]   # Shape: (3, 128, 128)
        mask_slice = mask_3d[i, :, :]         # Shape: (128, 128)
        slices.append((img_slice, mask_slice))
    return slices


# ─── MAIN: Process entire dataset ────────────────────────────────────────────
def preprocess_dataset(raw_dir: str, output_dir: str):
    """
    Loop through every patient folder in raw_dir.
    For each patient: load MRIs → preprocess → extract slices → save .npy files.
    """
    raw_path = Path(raw_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    patients = [d for d in raw_path.iterdir() if d.is_dir()]
    print(f"Found {len(patients)} patient(s) to process...")

    total_slices = 0
    for patient_dir in patients:
        pid = patient_dir.name
        try:
            print(f"  Processing {pid}...")

            # Load and stack all 3 modalities
            volume = stack_modalities(
                str(patient_dir / 'dwi.nii.gz'),
                str(patient_dir / 'flair.nii.gz'),
                str(patient_dir / 'adc.nii.gz'),
            )

            # Load and resize the lesion mask
            mask_raw    = load_nifti(str(patient_dir / 'mask.nii.gz'))
            mask_3d     = resize_volume(mask_raw).astype(np.float32)

            # Extract 2D slices
            slices = extract_slices(volume, mask_3d)

            # Save each slice as a .npy file
            for idx, (img_s, mask_s) in enumerate(slices):
                np.save(out_path / f'{pid}_slice{idx:03d}_img.npy',  img_s)
                np.save(out_path / f'{pid}_slice{idx:03d}_mask.npy', mask_s)

            total_slices += len(slices)
            print(f"    Done — saved {len(slices)} slices")

        except FileNotFoundError as e:
            print(f"    Skipping {pid}: missing file — {e}")
        except Exception as e:
            print(f"    Error on {pid}: {e}")

    print(f"\nPreprocessing complete! Total slices saved: {total_slices}")
    print(f"Output location: {output_dir}")


# ─── Run it ───────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    preprocess_dataset(
        raw_dir    = 'dataset/raw',
        output_dir = 'dataset/processed'
    )
