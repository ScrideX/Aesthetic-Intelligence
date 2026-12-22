"""Aesthetic Intelligence: NIMA (InceptionResNetV2, trained on AVA) aesthetic scoring served by FastAPI.

Images are decoded and scored in memory and never written to disk.

Scores are calibrated: the model's raw panel average is placed among the raw averages of
1,200 reference photos rated by people (calibration.json), and that rank is shown on a
1-10 scale where 5.0 is the middle photo, 6.5 the top 16% and 8.0 the top 2%.
"""

import bisect
import io
import json
import logging
import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from statistics import NormalDist
from typing import List

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("aesthetic")

# Settings (overridable through the environment)
MAX_FILES = int(os.getenv("MAX_FILES", "10"))
MAX_FILE_MB = float(os.getenv("MAX_FILE_MB", "10"))
COOLDOWN_SECONDS = int(os.getenv("COOLDOWN_SECONDS", "15"))
MAX_IMAGES_PER_HOUR = int(os.getenv("MAX_IMAGES_PER_HOUR", "100"))  # per visitor, rolling hour
MAX_WAITING_BATCHES = int(os.getenv("MAX_WAITING_BATCHES", "6"))    # queued behind the one being scored
ACCEPT_THRESHOLD = float(os.getenv("ACCEPT_THRESHOLD", "5.0"))
WEIGHTS_PATH = os.getenv("WEIGHTS_PATH", "weights/NIMA_InceptionV2_ava-b0c77c00.pth")
CALIBRATION_PATH = os.getenv("CALIBRATION_PATH", "calibration.json")
TORCH_THREADS = int(os.getenv("TORCH_THREADS", "1"))

MAX_FILE_BYTES = int(MAX_FILE_MB * 1024 * 1024)
INPUT_SIZE = 299  # InceptionResNetV2
Image.MAX_IMAGE_PIXELS = 60_000_000  # refuse decompression bombs

# Calibrated scale: score = CENTER + SPREAD * z, where z is the normal quantile of the rank.
SCALE_CENTER, SCALE_SPREAD = 5.0, 1.5
_normal = NormalDist()

_model = None
_model_lock = threading.Lock()   # one batch at a time: the server gives this app one core
_waiting = 0
_waiting_lock = threading.Lock()
_visitors: dict = {}             # ip -> {"last": t, "hour": deque[(t, n)]}
_visitors_lock = threading.Lock()

_cal = json.load(open(CALIBRATION_PATH)) if os.path.exists(CALIBRATION_PATH) else None
_ref = (_cal or {}).get("reference")
CONSENSUS = (_cal or {}).get("consensus") or [1.45, 1.6]


def load_model():
    """Build InceptionResNetV2 + NIMA head (the pyiqa layout) and load the AVA weights."""
    global _model
    if _model is None:
        # Imported here so the module loads fast and torch is only pulled in once.
        import timm
        import torch
        from torch import nn

        torch.set_num_threads(TORCH_THREADS)
        torch.set_num_interop_threads(1)
        logger.info("Loading NIMA model...")

        class NIMA(nn.Module):
            def __init__(self):
                super().__init__()
                self.base_model = timm.create_model("inception_resnet_v2", pretrained=False, features_only=True)
                self.global_pool = nn.AdaptiveAvgPool2d(1)
                channels = self.base_model.feature_info.channels()[-1]
                self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.0), nn.Linear(channels, 10), nn.Softmax(dim=-1))

            def forward(self, x):
                return self.classifier(self.global_pool(self.base_model(x)[-1]))

        model = NIMA()
        state = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(state.get("params", state), strict=True)
        model.eval()
        with torch.inference_mode():
            model(torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE))
        _model = model
        logger.info("NIMA model ready")
    return _model


def predict(batch: np.ndarray) -> np.ndarray:
    """Score a (N, 3, 299, 299) batch; returns (N, 10) vote distributions."""
    import torch

    with torch.inference_mode():
        return load_model()(torch.from_numpy(batch)).numpy()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model()
    yield


app = FastAPI(title="Aesthetic Intelligence", lifespan=lifespan, docs_url=None, redoc_url=None)
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.mount("/static", StaticFiles(directory="static"), name="static")


def prepare(data: bytes) -> np.ndarray:
    """Decode image bytes: short side to 299 px, centre crop 299 x 299, scaled to [-1, 1], CHW."""
    img = Image.open(io.BytesIO(data))
    img.draft("RGB", (INPUT_SIZE * 2, INPUT_SIZE * 2))  # cheap JPEG downscale while decoding
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    k = INPUT_SIZE / min(w, h)
    nw, nh = max(INPUT_SIZE, round(w * k)), max(INPUT_SIZE, round(h * k))
    img = img.resize((nw, nh), Image.BILINEAR)
    left, top = (nw - INPUT_SIZE) // 2, (nh - INPUT_SIZE) // 2
    img = img.crop((left, top, left + INPUT_SIZE, top + INPUT_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return arr.transpose(2, 0, 1)


def raw_stats(dist: np.ndarray):
    votes = np.arange(1, 11)
    mean = float((dist * votes).sum())
    std = float(np.sqrt((dist * (votes - mean) ** 2).sum()))
    return mean, std


def calibrate(raw_mean: float):
    """Rank among the reference photos -> (percentile 0-100, score 1-10)."""
    if not _ref:
        return None, raw_mean
    n = len(_ref)
    lo, hi = bisect.bisect_left(_ref, raw_mean), bisect.bisect_right(_ref, raw_mean)
    p = (lo + hi) / 2 / n
    p = min(max(p, 0.5 / n), 1 - 0.5 / n)
    score = SCALE_CENTER + SCALE_SPREAD * _normal.inv_cdf(p)
    return round(p * 100, 1), min(10.0, max(1.0, score))


def client_ip(request: Request) -> str:
    # uvicorn runs with --proxy-headers, so this is the visitor's IP behind Caddy.
    return request.client.host if request.client else "unknown"


def too_many(detail: str, wait: float):
    wait = int(wait) + 1
    raise HTTPException(status_code=429, detail=detail, headers={"Retry-After": str(wait)})


def check_limits(ip: str, count: int):
    """One batch per COOLDOWN_SECONDS and at most MAX_IMAGES_PER_HOUR images per visitor."""
    now = time.time()
    with _visitors_lock:
        if len(_visitors) > 5000:  # forget visitors who have been quiet for an hour
            for k in [k for k, v in _visitors.items() if now - v["last"] > 3600]:
                del _visitors[k]
        v = _visitors.setdefault(ip, {"last": 0.0, "hour": deque()})
        wait = COOLDOWN_SECONDS - (now - v["last"])
        if wait > 0:
            too_many(f"Please wait {int(wait) + 1} seconds before scoring more images.", wait)
        hour = v["hour"]
        while hour and now - hour[0][0] >= 3600:
            hour.popleft()
        used = sum(n for _, n in hour)
        if used + count > MAX_IMAGES_PER_HOUR:
            # wait until enough of this hour's images age out
            need, freed, wait = used + count - MAX_IMAGES_PER_HOUR, 0, 3600
            for t, n in hour:
                freed += n
                if freed >= need:
                    wait = 3600 - (now - t)
                    break
            left = max(0, MAX_IMAGES_PER_HOUR - used)
            minutes = max(1, round(wait / 60))
            msg = (f"You've reached the limit of {MAX_IMAGES_PER_HOUR} images an hour. "
                   + (f"You can score {left} more now, or " if left else "")
                   + f"try again in about {minutes} minute{'s' if minutes != 1 else ''}.")
            too_many(msg, wait)
        v["last"] = now
        hour.append((now, count))


@app.get("/", include_in_schema=False)
def index():
    return FileResponse("static/index.html", headers={"Cache-Control": "no-cache"})


@app.get("/health", include_in_schema=False)
def health():
    return {"status": "ok", "model_loaded": _model is not None, "calibrated": _ref is not None}


@app.get("/config", include_in_schema=False)
def config():
    return {
        "max_files": MAX_FILES,
        "max_file_mb": MAX_FILE_MB,
        "cooldown_seconds": COOLDOWN_SECONDS,
        "max_images_per_hour": MAX_IMAGES_PER_HOUR,
        "accept_threshold": ACCEPT_THRESHOLD,
        "consensus": CONSENSUS,
        "reference_photos": len(_ref) if _ref else 0,
    }


@app.post("/curate/")
def curate_images(request: Request, files: List[UploadFile] = File(...)):
    global _waiting
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"Up to {MAX_FILES} images at a time, please.")

    with _waiting_lock:
        if _waiting > MAX_WAITING_BATCHES:
            raise HTTPException(status_code=503, detail="Lots of people are scoring right now. Please try again in a minute.",
                                headers={"Retry-After": "60"})
        _waiting += 1
    try:
        check_limits(client_ip(request), len(files))

        results, batch, slots = [], [], []
        for f in files:
            name = os.path.basename(f.filename or "image")[:200]
            entry = {"filename": name, "status": "error", "score": None, "percentile": None,
                     "panel_mean": None, "std_score": None, "distribution": None, "error": None}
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
            t0 = time.time()
            with _model_lock:
                preds = predict(np.stack(batch))
            for i, p in zip(slots, preds):
                mean, std = raw_stats(p)
                pct, score = calibrate(mean)
                results[i].update(
                    status="accepted" if score >= ACCEPT_THRESHOLD else "rejected",
                    score=round(score, 2),
                    percentile=pct,
                    panel_mean=round(mean, 3),
                    std_score=round(std, 3),
                    distribution=[round(float(v), 4) for v in p],
                )
            logger.info("Scored %d of %d files in %.1fs", len(batch), len(files), time.time() - t0)
        return results
    finally:
        with _waiting_lock:
            _waiting -= 1


@app.exception_handler(Exception)
async def unhandled(_request: Request, exc: Exception):
    logger.exception("Unhandled error: %s", exc)
    return JSONResponse(status_code=500, content={"detail": "Something went wrong. Please try again."})
