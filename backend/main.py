# backend/main.py
# ─────────────────────────────────────────────────────────────────────────────
# PURPOSE: FastAPI server — the bridge between the React frontend and the AI.
#
# THREE ENDPOINTS:
#   POST /upload-mri              — doctor uploads 3 NIfTI files
#   POST /predict-stroke/{id}     — runs AI pipeline on uploaded files
#   GET  /get-result/{id}         — fetch saved result (without heatmap)
#
# HOW IT WORKS:
#   1. Doctor uploads files → saved to uploads/{session_id}/
#   2. Doctor triggers prediction → inference.py processes files
#   3. Result returned as JSON + base64 heatmap image
# ─────────────────────────────────────────────────────────────────────────────

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import shutil
import uuid
import json
from pathlib import Path

from inference import run_full_pipeline

# ─── App setup ───────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "Stroke Detection API",
    description = "AI-powered ischemic stroke lesion detection system",
    version     = "1.0.0",
)

# Allow React frontend (localhost:5173) to call this API
# Without this, the browser blocks cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["http://localhost:5173", "http://localhost:3000"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


# ─── Health check ────────────────────────────────────────────────────────────
@app.get("/")
def health_check():
    return {
        "status":  "Stroke Detection API is running",
        "version": "1.0.0",
    }


# ─── ENDPOINT 1: Upload MRI files ────────────────────────────────────────────
@app.post("/upload-mri")
async def upload_mri(
    dwi:   UploadFile = File(..., description="DWI NIfTI file (.nii.gz)"),
    flair: UploadFile = File(..., description="FLAIR NIfTI file (.nii.gz)"),
    adc:   UploadFile = File(..., description="ADC NIfTI file (.nii.gz)"),
):
    """
    Accepts 3 NIfTI files (DWI, FLAIR, ADC) and saves them to a
    unique session folder. Returns a session_id for subsequent calls.
    """
    # Create unique session folder for this patient
    session_id  = str(uuid.uuid4())[:8]
    session_dir = UPLOAD_DIR / session_id
    session_dir.mkdir()

    # Save each uploaded file
    file_map = {
        'dwi.nii.gz':   dwi,
        'flair.nii.gz': flair,
        'adc.nii.gz':   adc,
    }
    for filename, upload in file_map.items():
        dest = session_dir / filename
        with dest.open('wb') as f:
            shutil.copyfileobj(upload.file, f)

    return {
        "session_id": session_id,
        "message":    "Files uploaded successfully",
        "files":      list(file_map.keys()),
    }


# ─── ENDPOINT 2: Run stroke prediction ───────────────────────────────────────
@app.post("/predict-stroke/{session_id}")
async def predict_stroke(session_id: str):
    """
    Runs the full AI pipeline on previously uploaded files:
    Preprocessing → U-Net → Feature Extraction → Prediction → Heatmap
    Returns complete clinical result with heatmap image.
    """
    session_dir = UPLOAD_DIR / session_id
    if not session_dir.exists():
        raise HTTPException(
            status_code = 404,
            detail      = f"Session '{session_id}' not found. Upload files first."
        )

    # Check all files exist
    for fname in ['dwi.nii.gz', 'flair.nii.gz', 'adc.nii.gz']:
        if not (session_dir / fname).exists():
            raise HTTPException(
                status_code = 400,
                detail      = f"Missing file: {fname}"
            )

    try:
        result = run_full_pipeline(
            dwi_path   = str(session_dir / 'dwi.nii.gz'),
            flair_path = str(session_dir / 'flair.nii.gz'),
            adc_path   = str(session_dir / 'adc.nii.gz'),
            session_id = session_id,
        )
        return JSONResponse(content=result)

    except Exception as e:
        raise HTTPException(
            status_code = 500,
            detail      = f"Inference failed: {str(e)}"
        )


# ─── ENDPOINT 3: Get saved result ────────────────────────────────────────────
@app.get("/get-result/{session_id}")
def get_result(session_id: str):
    """
    Fetch a previously computed result by session ID.
    Useful for retrieving results without rerunning inference.
    """
    result_path = UPLOAD_DIR / session_id / 'result.json'
    if not result_path.exists():
        raise HTTPException(
            status_code = 404,
            detail      = "Result not found. Run /predict-stroke first."
        )
    with open(result_path) as f:
        return JSONResponse(content=json.load(f))


# ─── Run server ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)