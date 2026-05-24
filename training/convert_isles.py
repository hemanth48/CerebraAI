import shutil
from pathlib import Path

ISLES_ROOT = Path('dataset/raw/ISLES-2022/ISLES-2022')
OUT_ROOT   = Path('dataset/raw')

cases = sorted(ISLES_ROOT.glob('sub-strokecase*'))
print(f"Found {len(cases)} patient cases")

converted = 0
skipped   = 0

for case_dir in cases:
    pid = case_dir.name
    ses = case_dir / 'ses-0001'

    dwi_files   = [f for f in (ses / 'dwi').rglob('*.nii') if f.is_file() and 'dwi' in f.name.lower()]
    adc_files   = [f for f in (ses / 'dwi').rglob('*.nii') if f.is_file() and 'adc' in f.name.lower()]
    flair_files = [f for f in (ses / 'anat').rglob('*.nii') if f.is_file() and 'flair' in f.name.lower()]
    mask_files  = [f for f in (ISLES_ROOT / 'derivatives' / pid / 'ses-0001').rglob('*.nii') if f.is_file() and 'msk' in f.name.lower()]

    if not (dwi_files and adc_files and flair_files and mask_files):
        skipped += 1
        continue

    out_dir = OUT_ROOT / f'isles_{pid}'
    out_dir.mkdir(exist_ok=True)

    # Save as .nii.gz so preprocess.py finds them
    shutil.copy(dwi_files[0],   out_dir / 'dwi.nii.gz')
    shutil.copy(adc_files[0],   out_dir / 'adc.nii.gz')
    shutil.copy(flair_files[0], out_dir / 'flair.nii.gz')
    shutil.copy(mask_files[0],  out_dir / 'mask.nii.gz')

    converted += 1
    if converted % 20 == 0:
        print(f"  Converted {converted} patients...")

print(f"\nDone! Converted: {converted}, Skipped: {skipped}")
