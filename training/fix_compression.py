import gzip
import shutil
from pathlib import Path

RAW = Path('dataset/raw')
files_fixed = 0

for case_dir in sorted(RAW.glob('isles_sub-strokecase*')):
    for fname in ['dwi.nii.gz', 'flair.nii.gz', 'adc.nii.gz', 'mask.nii.gz']:
        f = case_dir / fname
        if not f.exists():
            continue
        # Check if it's actually gzipped
        with open(f, 'rb') as check:
            magic = check.read(2)
        if magic == b'\x1f\x8b':
            continue  # Already proper gzip, skip
        # It's a plain .nii pretending to be .gz — re-compress it
        plain = f.with_suffix('')  # removes .gz → gets .nii path
        f.rename(plain)            # rename back to .nii
        with open(plain, 'rb') as f_in:
            with gzip.open(f, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)
        plain.unlink()             # delete the uncompressed copy
        files_fixed += 1

print(f"Fixed {files_fixed} files")
