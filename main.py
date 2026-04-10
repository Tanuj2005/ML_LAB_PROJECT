"""
Background Remover – FastAPI Backend
Serves the trained segmentation model via REST API.

Install:
    pip install fastapi uvicorn python-multipart pillow torch torchvision albumentations

Run:
    uvicorn app:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
    POST /remove-background   → upload image, returns PNG with transparent background
    POST /get-mask            → upload image, returns binary mask PNG
    GET  /health              → health check + model info
"""

import io
import os
import time
import logging
from pathlib import Path
from contextlib import asynccontextmanager

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
import albumentations as A
from albumentations.pytorch import ToTensorV2

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import Response, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────

MODEL_PATH   = Path(os.getenv("MODEL_PATH", "model_inference.pth"))
DEVICE_PREF  = os.getenv("DEVICE", "auto")           # auto | cpu | cuda
MAX_IMG_SIZE = int(os.getenv("MAX_IMG_SIZE", 10 * 1024 * 1024))  # 10 MB
IMG_H, IMG_W = 512, 384
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger("bg_remover_api")

# ─────────────────────────────────────────────
# Model singleton
# ─────────────────────────────────────────────

_model: nn.Module = None
_device: torch.device = None


def get_device() -> torch.device:
    if DEVICE_PREF == "cpu":
        return torch.device("cpu")
    if DEVICE_PREF == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(num_classes=2) -> nn.Module:
    import torchvision.models.segmentation as seg_models
    model = seg_models.deeplabv3_resnet50(
        weights=None,
        weights_backbone=None,  # prevents ResNet50 download at startup
        aux_loss=True,          # must exist because checkpoint has aux_classifier.* keys
    )
    in_ch = model.classifier[4].in_channels
    model.classifier[4] = nn.Conv2d(in_ch, num_classes, kernel_size=1)
    if model.aux_classifier is not None:
        aux_in = model.aux_classifier[4].in_channels
        model.aux_classifier[4] = nn.Conv2d(aux_in, num_classes, kernel_size=1)
    return model


def load_model() -> nn.Module:
    global _model, _device
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model weights not found at {MODEL_PATH}. "
            "Set MODEL_PATH env var or place model_inference.pth in ./checkpoints/"
        )
    _device = get_device()
    logger.info(f"Loading model from {MODEL_PATH} on {_device}")
    model = build_model().to(_device)
    state = torch.load(MODEL_PATH, map_location=_device)
    # Accept both raw state_dict and wrapped checkpoint
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state)
    model.eval()
    logger.info("Model ready.")
    return model


# ─────────────────────────────────────────────
# Inference helpers
# ─────────────────────────────────────────────

_transform = A.Compose([
    A.Resize(IMG_H, IMG_W),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])


def preprocess(image_np: np.ndarray) -> torch.Tensor:
    """Convert HxWx3 uint8 → model input tensor."""
    result = _transform(image=image_np)
    return result["image"].unsqueeze(0)


def run_inference(image_np: np.ndarray) -> np.ndarray:
    """
    Args:
        image_np: HxWx3 RGB uint8 array
    Returns:
        binary mask (H, W) uint8 — same spatial size as input
    """
    orig_h, orig_w = image_np.shape[:2]
    img_t = preprocess(image_np).to(_device)

    with torch.no_grad():
        output = _model(img_t)
        pred = output["out"].argmax(1).squeeze().cpu().numpy().astype(np.uint8)

    # Resize mask back to original resolution
    mask = np.array(
        Image.fromarray(pred * 255).resize((orig_w, orig_h), Image.NEAREST)
    )
    return (mask > 127).astype(np.uint8)


def apply_mask_to_image(image_np: np.ndarray, mask: np.ndarray) -> Image.Image:
    """Composites mask as alpha channel → RGBA PNG (transparent background)."""
    rgba = Image.fromarray(image_np, "RGB").convert("RGBA")
    alpha = Image.fromarray((mask * 255).astype(np.uint8), "L")
    rgba.putalpha(alpha)
    return rgba


def read_image_bytes(data: bytes) -> np.ndarray:
    """Parse bytes → RGB numpy array. Raises HTTPException on bad input."""
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, Exception) as e:
        raise HTTPException(status_code=422, detail=f"Cannot decode image: {e}")
    return np.array(img)


def validate_upload(file: UploadFile):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type '{file.content_type}'. "
                   f"Allowed: {', '.join(ALLOWED_TYPES)}",
        )


# ─────────────────────────────────────────────
# App lifecycle
# ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model
    try:
        _model = load_model()
    except FileNotFoundError as e:
        logger.warning(str(e))
        logger.warning("Server starting without model – /health will report unready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Background Remover API",
    description="Fine-tuned DeepLabV3+ for person background removal",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Restrict to your frontend domain in production
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# Request logging middleware
# ─────────────────────────────────────────────

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    elapsed = (time.time() - start) * 1000
    logger.info(f"{request.method} {request.url.path} → {response.status_code} ({elapsed:.1f}ms)")
    return response


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "ok" if _model is not None else "model_not_loaded",
        "device": str(_device) if _device else None,
        "model_path": str(MODEL_PATH),
        "model_loaded": _model is not None,
    }


@app.post(
    "/remove-background",
    response_class=Response,
    responses={
        200: {"content": {"image/png": {}}, "description": "PNG with transparent background"},
        415: {"description": "Unsupported image type"},
        422: {"description": "Cannot decode image"},
        503: {"description": "Model not loaded"},
    },
)
async def remove_background(file: UploadFile = File(...)):
    """
    Upload an image → receive PNG with person kept, background transparent.
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    validate_upload(file)

    data = await file.read()
    if len(data) > MAX_IMG_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max {MAX_IMG_SIZE // 1024 // 1024} MB.",
        )

    image_np = read_image_bytes(data)

    try:
        mask = run_inference(image_np)
    except RuntimeError as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=500, detail="Inference failed. See server logs.")

    result_img = apply_mask_to_image(image_np, mask)

    buf = io.BytesIO()
    result_img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@app.post(
    "/get-mask",
    response_class=Response,
    responses={
        200: {"content": {"image/png": {}}, "description": "Binary mask PNG (white=person)"},
    },
)
async def get_mask(file: UploadFile = File(...)):
    """
    Upload an image → receive binary mask PNG (white = person, black = background).
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    validate_upload(file)
    data = await file.read()
    image_np = read_image_bytes(data)

    mask = run_inference(image_np)
    mask_img = Image.fromarray((mask * 255).astype(np.uint8), "L")

    buf = io.BytesIO()
    mask_img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


# ─────────────────────────────────────────────
# Run directly
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
