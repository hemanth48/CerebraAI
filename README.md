# 🧠 CerebraAI — Ischemic Stroke Lesion Detection & Treatment Prediction

A clinical AI system that analyzes brain MRI scans to detect ischemic stroke lesions and predict tPA treatment eligibility in real time.

## Results
- U-Net Dice Score: **0.78** on real stroke MRI data
- tPA Eligibility Accuracy: **99%**
- Trained on **250 real patients** from ISLES 2022 dataset

## Tech Stack
| Layer | Technology |
|-------|-----------|
| Segmentation | PyTorch U-Net |
| Prediction | Scikit-learn Random Forest |
| Backend | FastAPI + Uvicorn |
| Frontend | React + TypeScript + Vite |
| MRI Processing | nibabel, SimpleITK, MONAI |

## Setup & Run

### Backend
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=backend uvicorn backend.main:app --reload --port 8000
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

## Dataset
Uses the [ISLES 2022](https://isles-22.grand-challenge.org/) dataset. Download separately and place in `dataset/raw/`.
