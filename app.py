"""Aesthetic Intelligence: NIMA (MobileNet) aesthetic scoring served by FastAPI.

Images are decoded and scored in memory and never written to disk.
"""

import io
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import List

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from utils.score_utils import mean_score, std_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("aesthetic")

# Settings (overridable through the environment)
MAX_FILES = int(os.getenv("MAX_FILES", "10"))
MAX_FILE_MB = float(os.getenv("MAX_FILE_MB", "10"))
COOLDOWN_SECONDS = int(os.getenv("COOLDOWN_SECONDS", "15"))
ACCEPT_THRESHOLD = float(os.getenv("ACCEPT_THRESHOLD", "5.0"))
WEIGHTS_PATH = os.getenv("WEIGHTS_PATH", "weights/mobilenet_weights.h5")

MAX_FILE_BYTES = int(MAX_FILE_MB * 1024 * 1024)
INPUT_SIZE = 224
Image.MAX_IMAGE_PIXELS = 60_000_000  # refuse decompression bombs

_model = None
_model_lock = threading.Lock()   # one prediction at a time: the server is small
_last_upload: dict = {}
_last_upload_lock = threading.Lock()


def load_model():
    """Build MobileNet + NIMA head and load the trained weights."""
    global _model
    if _model is None:
        # Imported here so the module loads fast and TensorFlow is only pulled in once.
        from tensorflow.keras import applications as apps
        from tensorflow.keras.layers import Dense, Dropout
        from tensorflow.keras.models import Model

        logger.info("Loading NIMA model...")
        base = apps.MobileNet(input_shape=(None, None, 3), alpha=1, include_top=False,
                              pooling="avg", weights=None)
        x = Dropout(0.75)(base.output)
        x = Dense(10, activation="softmax")(x)
        model = Model(base.input, x)
        model.load_weights(WEIGHTS_PATH)
        model.predict(np.zeros((1, INPUT_SIZE, INPUT_SIZE, 3), dtype=np.float32), verbose=0)
        _model = model
        logger.info("NIMA model ready")
    return _model


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model()
    yield


app = FastAPI(title="Aesthetic Intelligence", lifespan=lifespan, docs_url=None, redoc_url=None)
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.mount("/static", StaticFiles(directory="static"), name="static")


def prepare(data: bytes) -> np.ndarray:
    """Decode image bytes into a MobileNet-ready array (224x224, scaled to [-1, 1])."""
    img = Image.open(io.BytesIO(data))
    img.draft("RGB", (INPUT_SIZE * 2, INPUT_SIZE * 2))  # cheap JPEG downscale while decoding
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = img.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    return arr / 127.5 - 1.0


def client_ip(request: Request) -> str:
    # uvicorn runs with --proxy-headers, so this is the visitor's IP behind Caddy.
    return request.client.host if request.client else "unknown"


def check_cooldown(ip: str):
    now = time.time()
    with _last_upload_lock:
        # Forget visitors whose cooldown is long over, so the dict stays small.
        if len(_last_upload) > 5000:
            for k in [k for k, t in _last_upload.items() if now - t > COOLDOWN_SECONDS]:
                del _last_upload[k]
        wait = COOLDOWN_SECONDS - (now - _last_upload.get(ip, 0))
        if wait > 0:
            raise HTTPException(
                status_code=429,
                detail=f"Please wait {int(wait) + 1} seconds before scoring more images.",
                headers={"Retry-After": str(int(wait) + 1)},
            )
        _last_upload[ip] = now


@app.get("/", include_in_schema=False)
def index():
    return FileResponse("static/index.html", headers={"Cache-Control": "no-cache"})


@app.get("/health", include_in_schema=False)
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.get("/config", include_in_schema=False)
def config():
    return {
        "max_files": MAX_FILES,
        "max_file_mb": MAX_FILE_MB,
        "cooldown_seconds": COOLDOWN_SECONDS,
        "accept_threshold": ACCEPT_THRESHOLD,
    }


@app.post("/curate/")
def curate_images(request: Request, files: List[UploadFile] = File(...)):
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"Up to {MAX_FILES} images at a time, please.")

    check_cooldown(client_ip(request))

    results, batch, slots = [], [], []
    for f in files:
        name = os.path.basename(f.filename or "image")[:200]
        entry = {"filename": name, "status": "error", "mean_score": None,
                 "std_score": None, "distribution": None, "error": None}
        data = f.file.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            entry["error"] = f"Larger than {MAX_FILE_MB:g} MB."
        else:
            try:
                batch.append(prepare(data))
                slots.append(len(results))
            except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
                entry["error"] = "Not an image we can read."
        results.append(entry)

    if batch:
        model = load_model()
        with _model_lock:
            preds = model.predict(np.stack(batch), batch_size=len(batch), verbose=0)
        for i, p in zip(slots, preds):
            mean = float(mean_score(p))
            results[i].update(
                status="accepted" if mean >= ACCEPT_THRESHOLD else "rejected",
                mean_score=round(mean, 3),
                std_score=round(float(std_score(p)), 3),
                distribution=[round(float(v), 4) for v in p],
            )

    logger.info("Scored %d of %d files", len(batch), len(files))
    return results


@app.exception_handler(Exception)
async def unhandled(_request: Request, exc: Exception):
    logger.exception("Unhandled error: %s", exc)
    return JSONResponse(status_code=500, content={"detail": "Something went wrong. Please try again."})
