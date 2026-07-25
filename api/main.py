"""
api/main.py
===========
FastAPI service exposing the trained plant-disease model.

Run locally:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health          - liveness check
    GET  /classes          - list of class names the model can predict
    POST /predict           - multipart image upload -> top-k predictions
    POST /predict/gradcam   - multipart image upload -> prediction + Grad-CAM overlay (PNG)
"""

import base64
import io
import sys
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from PIL import Image
from pydantic import BaseModel

# Make src/ importable regardless of where uvicorn is launched from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from predict import load_model, predict_image, INFER_TRANSFORM  # noqa: E402
from gradcam import GradCAM, overlay_cam  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

app = FastAPI(
    title="Plant Disease Detector API",
    description="EfficientNetB3 + Grad-CAM inference over the PlantVillage dataset.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_class_names = None
_device = None


class PredictionItem(BaseModel):
    class_name: str
    confidence: float


class PredictResponse(BaseModel):
    predictions: list[PredictionItem]


class GradCamResponse(BaseModel):
    predicted_class: str
    confidence: float
    gradcam_image_base64: str


@app.on_event("startup")
def startup_event():
    global _model, _class_names, _device
    try:
        _model, _class_names, _device = load_model()
        print(f"Model loaded on {_device}. {len(_class_names)} classes.")
    except FileNotFoundError as e:
        # Let the app start so /health still works, but predict endpoints
        # will report a clear error until a model is trained.
        print(f"WARNING: {e}")


def _require_model():
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train it first: python src/train.py "
                   "(or python run.py), then restart the API.",
        )


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.get("/classes")
def classes():
    _require_model()
    return {"classes": _class_names}


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...), top_k: int = 3):
    _require_model()
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    contents = await file.read()
    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    tensor = INFER_TRANSFORM(img).unsqueeze(0).to(_device)
    with torch.no_grad():
        probs = torch.softmax(_model(tensor), 1)[0]
    top_probs, top_idxs = torch.topk(probs, k=min(top_k, len(_class_names)))

    predictions = [
        PredictionItem(class_name=_class_names[i], confidence=p.item())
        for p, i in zip(top_probs, top_idxs)
    ]
    return PredictResponse(predictions=predictions)


@app.post("/predict/gradcam", response_model=GradCamResponse)
async def predict_gradcam(file: UploadFile = File(...)):
    _require_model()
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    contents = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    img_arr = np.array(pil_img.resize((224, 224)))
    tensor = INFER_TRANSFORM(pil_img).unsqueeze(0).to(_device)

    with torch.no_grad():
        probs = torch.softmax(_model(tensor), 1)[0]
    pred_idx = probs.argmax().item()
    pred_class = _class_names[pred_idx]
    confidence = probs[pred_idx].item()

    cam_engine = GradCAM(_model, _model.features[-1])
    cam, _ = cam_engine(tensor, class_idx=pred_idx)
    overlay = overlay_cam(img_arr, cam)

    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")

    return GradCamResponse(
        predicted_class=pred_class,
        confidence=confidence,
        gradcam_image_base64=encoded,
    )


@app.post("/predict/gradcam/image")
async def predict_gradcam_image(file: UploadFile = File(...)):
    """Same as /predict/gradcam but returns the overlay as a raw PNG stream
    (convenient for <img> tags / curl --output)."""
    _require_model()
    contents = await file.read()
    pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
    img_arr = np.array(pil_img.resize((224, 224)))
    tensor = INFER_TRANSFORM(pil_img).unsqueeze(0).to(_device)

    with torch.no_grad():
        probs = torch.softmax(_model(tensor), 1)[0]
    pred_idx = probs.argmax().item()

    cam_engine = GradCAM(_model, _model.features[-1])
    cam, _ = cam_engine(tensor, class_idx=pred_idx)
    overlay = overlay_cam(img_arr, cam)

    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format="PNG")
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")
