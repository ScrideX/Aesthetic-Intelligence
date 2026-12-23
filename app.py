"""Aesthetic Intelligence: NIMA (InceptionResNetV2, trained on AVA) aesthetic scoring served by FastAPI.

Images are decoded and scored in memory and never written to disk.

Scores are calibrated: the model's raw panel average is placed among the raw averages of
1,200 reference photos rated by people (calibration.json), and that rank is shown on a
1-10 scale where 5.0 is the middle photo, 6.5 the top 16% and 8.0 the top 2%.
"""

import bisect
import hashlib
import io
import json
import logging
import os
import secrets
import threading
import time
import traceback
from collections import deque
import urllib.request
from contextlib import asynccontextmanager
from statistics import NormalDist
from typing import List

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from starlette.formparsers import MultiPartParser

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("aesthetic")

# Settings (overridable through the environment)
MAX_FILES = int(os.getenv("MAX_FILES", "50"))
MAX_FILE_MB = float(os.getenv("MAX_FILE_MB", "10"))
# After a batch is scored, the same visitor waits COOLDOWN_SECONDS before the next one, plus
# LARGE_BATCH_EXTRA_SECONDS when more than LARGE_BATCH images were scored. Only scored images count.
COOLDOWN_SECONDS = int(os.getenv("COOLDOWN_SECONDS", "900"))
LARGE_BATCH = int(os.getenv("LARGE_BATCH", "10"))
LARGE_BATCH_EXTRA_SECONDS = int(os.getenv("LARGE_BATCH_EXTRA_SECONDS", "900"))
# "The server is busy": a new batch is refused when
#  - the whole server is at CPU_SOFT_CAP (90%) CPU or MEMORY_SOFT_CAP (90%) memory, so the Discord bot always has room;
#  - or finishing it would take longer than MAX_WAIT_SECONDS, counting the images already queued and how much of our
#    core other processes are using right now.
MAX_WAIT_SECONDS = float(os.getenv("MAX_WAIT_SECONDS", "90"))
CPU_SOFT_CAP = float(os.getenv("CPU_SOFT_CAP", "0.9"))
MEMORY_SOFT_CAP = float(os.getenv("MEMORY_SOFT_CAP", "0.9"))
CPU_QUOTA = float(os.getenv("CPU_QUOTA", "0.9"))   # the container's own ceiling (compose `cpus`), in cores
SECONDS_PER_IMAGE = 0.85 / CPU_QUOTA                 # 0.85 s measured on one full Ampere A1 core
CHUNK = 5                  # images per model call: keeps memory flat for big batches
# Keep uploads in memory: Starlette otherwise spools files over 1 MB to a temporary file on disk.
MultiPartParser.max_file_size = int((MAX_FILE_MB + 2) * 1024 * 1024)
ACCEPT_THRESHOLD = float(os.getenv("ACCEPT_THRESHOLD", "5.0"))
WEIGHTS_PATH = os.getenv("WEIGHTS_PATH", "weights/NIMA_InceptionV2_ava-b0c77c00.pth")
CALIBRATION_PATH = os.getenv("CALIBRATION_PATH", "calibration.json")
TORCH_THREADS = int(os.getenv("TORCH_THREADS", "1"))
MAX_MEGAPIXELS = float(os.getenv("MAX_MEGAPIXELS", "60"))
MIN_SIDE = int(os.getenv("MIN_SIDE", "64"))          # pixels on the short side
MAX_ASPECT = float(os.getenv("MAX_ASPECT", "10"))    # long side / short side
# Errors on our side go to the Egghead bot's errors channel (Egghead utils/reports.py). Optional.
REPORT_URL = os.getenv("REPORT_URL", "")
REPORT_TOKEN = os.getenv("REPORT_TOKEN", "")

MAX_FILE_BYTES = int(MAX_FILE_MB * 1024 * 1024)
INPUT_SIZE = 299  # InceptionResNetV2
Image.MAX_IMAGE_PIXELS = int(MAX_MEGAPIXELS * 1_000_000)  # Pillow refuses outright above twice this

# Calibrated scale: score = CENTER + SPREAD * z, where z is the normal quantile of the rank.
SCALE_CENTER, SCALE_SPREAD = 5.0, 1.5
_normal = NormalDist()

_model = None
_model_lock = threading.Lock()   # one batch at a time: the server gives this app one core
_queued = 0                      # images being scored or waiting, across all visitors
_queued_lock = threading.Lock()
_visitors: dict = {}             # ip -> {"until": end of cooldown, "busy": scoring a batch now}
_visitors_lock = threading.Lock()

_cal = json.load(open(CALIBRATION_PATH)) if os.path.exists(CALIBRATION_PATH) else None
_ref = (_cal or {}).get("reference")
CONSENSUS = (_cal or {}).get("consensus") or [1.45, 1.6]


# ---------- Load from other apps on our core ----------
class LoadMonitor:
    """Samples, every 2 s: the whole server's CPU and memory use, and how busy our core(s) are with work that isn't ours."""

    def __init__(self, window: int = 5):
        try:
            self.cores = sorted(os.sched_getaffinity(0))
        except AttributeError:
            self.cores = []
        self.samples = deque(maxlen=window)  # (wall, core busy, core total, own usage usec, server busy, server total)
        self.other = 0.0       # share of our cores used by other processes, 0..1 (over the last ~10 s)
        self.server = 0.0      # share of all the server's CPUs in use, 0..1 (over the last ~10 s)
        self.memory = 0.0      # share of the server's memory in use, 0..1
        self.free_mb = None
        self.ok = False

    @staticmethod
    def _jiffies(cores):
        """(busy, total) for our cores, and (busy, total) for the whole server."""
        busy = total = all_busy = all_total = 0
        with open("/proc/stat") as f:
            for line in f:
                name, *vals = line.split()
                if not name.startswith("cpu"):
                    continue
                v = [int(x) for x in vals]
                idle = v[3] + (v[4] if len(v) > 4 else 0)
                if name == "cpu":
                    all_busy, all_total = sum(v[:8]) - idle, sum(v[:8])
                elif name[3:].isdigit() and int(name[3:]) in cores:
                    busy += sum(v[:8]) - idle
                    total += sum(v[:8])
        return busy, total, all_busy, all_total

    @staticmethod
    def _own_usec():
        with open("/sys/fs/cgroup/cpu.stat") as f:
            for line in f:
                if line.startswith("usage_usec"):
                    return int(line.split()[1])
        return 0

    def sample(self):
        try:
            busy, total, all_busy, all_total = self._jiffies(self.cores)
            self.samples.append((time.time(), busy, total, self._own_usec(), all_busy, all_total))
            if len(self.samples) >= 2:
                (_, b0, n0, u0, ab0, at0), (_, b1, n1, u1, ab1, at1) = self.samples[0], self.samples[-1]
                if n1 > n0 and at1 > at0:
                    hz = os.sysconf("SC_CLK_TCK")
                    core_seconds = (n1 - n0) / hz                 # total time across our cores
                    others = (b1 - b0) / hz - (u1 - u0) / 1e6      # busy time that wasn't our container
                    self.other = min(1.0, max(0.0, others / core_seconds))
                    self.server = min(1.0, max(0.0, (ab1 - ab0) / (at1 - at0)))
                    self.ok = True
            mem = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    key, value = line.split(":", 1)
                    if key in ("MemTotal", "MemAvailable"):
                        mem[key] = int(value.split()[0])
            if mem.get("MemTotal"):
                self.free_mb = mem.get("MemAvailable", 0) // 1024
                self.memory = 1 - mem.get("MemAvailable", 0) / mem["MemTotal"]
        except (OSError, ValueError):
            self.ok = False

    def run(self):
        while True:
            self.sample()
            time.sleep(2)

    def slowdown(self) -> float:
        """How much slower than our full quota we expect to score right now (1 = full speed)."""
        # The heavy apps share 90% of the core with equal weights, so we still get about half of it (measured 2.0x)
        return CPU_QUOTA / max(CPU_QUOTA / 2, CPU_QUOTA - self.other) if self.ok else 1.0


load = LoadMonitor()
threading.Thread(target=load.run, daemon=True).start()


def busy_reason(queued: int, count: int):
    """Why a new batch of `count` images should be refused for traffic, with an estimated wait, or None."""
    if load.ok and load.server >= CPU_SOFT_CAP:
        return f"the server's CPU is at {load.server:.0%} (soft cap {CPU_SOFT_CAP:.0%}; the bot comes first)", 60
    if load.memory >= MEMORY_SOFT_CAP:
        return (f"the server's memory is at {load.memory:.0%}, {load.free_mb} MB free "
                f"(soft cap {MEMORY_SOFT_CAP:.0%}; the bot comes first)"), 60
    slow = load.slowdown()
    finish = (queued + count) * SECONDS_PER_IMAGE * slow
    if finish <= MAX_WAIT_SECONDS:
        return None
    wait = max(30, round(queued * SECONDS_PER_IMAGE * slow)) if queued else 60
    why = f"{queued} images already queued" if queued else "no queue"
    if load.other >= 0.2:
        why += f"; other apps are using {load.other:.0%} of our core, so scoring runs about {slow:.1f}x slower"
    return f"this batch of {count} would finish in about {finish:.0f} s ({why}; limit {MAX_WAIT_SECONDS:g} s)", wait


# ---------- Error reports ----------
_report_lock = threading.Lock()
_report_seen: dict = {}       # signature -> (last sent, repeats since)
REPORT_EVERY = 600            # the same error is sent at most once per 10 minutes; repeats are counted
_salt = secrets.token_hex(8)  # visitor IPs are hashed with a per-process salt, never sent


def new_ref() -> str:
    return secrets.token_hex(3).upper()


def visitor_tag(ip: str) -> str:
    return hashlib.sha256((_salt + ip).encode()).hexdigest()[:8]


def report(title: str, signature: str, *, ref: str = None, detail: str = "", tb: str = "", context: dict = None):
    """Log an error on our side and send it to the bot's errors channel (in the background, never raising)."""
    logger.error("%s%s: %s", title, f" (ref {ref})" if ref else "", detail)
    if not (REPORT_URL and REPORT_TOKEN):
        return
    now = time.time()
    with _report_lock:
        last, repeats = _report_seen.get(signature, (0.0, 0))
        if now - last < REPORT_EVERY:
            _report_seen[signature] = (last, repeats + 1)
            return
        if len(_report_seen) > 500:
            _report_seen.clear()
        _report_seen[signature] = (now, 0)
    payload = {"source": "aesthetic", "title": title, "ref": ref, "detail": detail[:900], "traceback": tb[-5600:],
               "context": {k: str(v)[:200] for k, v in (context or {}).items()}, "repeats": repeats}
    threading.Thread(target=_send_report, args=(payload,), daemon=True).start()


def _send_report(payload: dict):
    try:
        req = urllib.request.Request(REPORT_URL, data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "X-Report-Token": REPORT_TOKEN})
        urllib.request.urlopen(req, timeout=10).read()
    except Exception as e:  # reporting must never break scoring
        logger.warning("Couldn't send the error report: %s", e)


def report_exception(title: str, exc: BaseException, *, ref: str, context: dict = None):
    frames = traceback.extract_tb(exc.__traceback__)
    where = next((f"{os.path.basename(f.filename)}:{f.lineno}" for f in reversed(frames) if "/app/" in f.filename
                  or f.filename.endswith("app.py")), frames[-1].filename.rsplit("/", 1)[-1] if frames else "?")
    report(title, f"{type(exc).__name__}@{where}", ref=ref, detail=f"{type(exc).__name__}: {exc}",
           tb="".join(traceback.format_exception(type(exc), exc, exc.__traceback__)), context=context)


# ---------- Image problems: the visitor sees exactly why a file wasn't scored ----------
class ImageProblem(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def sniff(data: bytes) -> str:
    """Name formats Pillow can't score, from their first bytes."""
    head = data[:64]
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in (b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1", b"heim", b"heis"):
            return "heic"
        if brand in (b"avif", b"avis"):
            return "avif"
        return "video"
    if head.startswith(b"\x1aE\xdf\xa3") or (head.startswith(b"RIFF") and head[8:12] == b"AVI "):
        return "video"
    if head.startswith(b"%PDF"):
        return "pdf"
    low = data[:512].lower()
    if b"<svg" in low or (low.lstrip().startswith(b"<?xml") and b"svg" in low):
        return "svg"
    return ""


UNSUPPORTED = {
    "heic": "iPhone HEIC photos aren't supported yet. Share or export it as JPEG (on iPhone: Settings > Camera > Formats > Most Compatible).",
    "avif": "This AVIF image couldn't be read. Save it as JPEG, PNG or WebP.",
    "video": "This looks like a video. Upload a still photo instead (JPEG, PNG or WebP).",
    "pdf": "PDF files aren't supported. Export the page as a JPEG or PNG image.",
    "svg": "SVG (vector) images aren't supported. Export it as PNG.",
}
UNKNOWN = "We couldn't recognise this file as an image. Supported formats: JPEG, PNG, WebP, AVIF, GIF, BMP and TIFF."
DAMAGED = "This file is incomplete or damaged (it may not have finished downloading). Try exporting or saving it again."

# EXIF orientation -> transpose. Done by hand: Pillow's exif_transpose rewrites the EXIF block and crashes on
# some phone photos whose EXIF holds a fraction with a zero denominator (seen 23 December 2026).
_ORIENT = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180, 4: Image.Transpose.FLIP_TOP_BOTTOM,
           5: Image.Transpose.TRANSPOSE, 6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
           8: Image.Transpose.ROTATE_90}


def orientation(img) -> int:
    try:
        return int(img.getexif().get(0x0112) or 1)
    except Exception:  # unreadable EXIF: score the image as stored
        return 1


def to_rgb(img):
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):  # 16-bit or float: scale to 8-bit instead of clipping
        arr = np.asarray(img, dtype=np.float32)
        top = float(arr.max()) or 1.0
        img = Image.fromarray((arr * (255.0 / top)).clip(0, 255).astype(np.uint8))
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))  # transparent areas count as white, not black
        img = Image.alpha_composite(bg, img)
    return img.convert("RGB")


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

    model = load_model()
    with torch.inference_mode():
        return np.concatenate([model(torch.from_numpy(batch[i:i + CHUNK])).numpy()
                               for i in range(0, len(batch), CHUNK)])


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        load_model()
    except Exception as e:
        report_exception("The model failed to load: the site can't score anything", e, ref=new_ref())
        time.sleep(3)  # let the report go out before the container restarts
        raise
    yield


app = FastAPI(title="Aesthetic Intelligence", lifespan=lifespan, docs_url=None, redoc_url=None)
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.mount("/static", StaticFiles(directory="static"), name="static")


def open_image(data: bytes):
    """Open and check an upload. Raises ImageProblem with a message for the visitor."""
    if not data:
        raise ImageProblem("empty", "This file is empty.")
    kind = sniff(data)
    if kind in ("heic", "video", "pdf", "svg"):
        raise ImageProblem(kind, UNSUPPORTED[kind])
    try:
        img = Image.open(io.BytesIO(data))
    except Image.DecompressionBombError:
        raise ImageProblem("too_many_pixels", f"This image has far too many pixels (over {2 * MAX_MEGAPIXELS:g} megapixels). "
                                              f"Resize it to under {MAX_MEGAPIXELS:g} megapixels first.")
    except UnidentifiedImageError:
        raise ImageProblem(kind or "unknown", UNSUPPORTED.get(kind, UNKNOWN))
    except (OSError, SyntaxError, ValueError, EOFError):
        raise ImageProblem("damaged", DAMAGED)
    w, h = img.size
    if orientation(img) in (5, 6, 7, 8):
        w, h = h, w
    if w * h > MAX_MEGAPIXELS * 1_000_000:
        raise ImageProblem("too_many_pixels", f"Too many pixels: {w:,} x {h:,} ({w * h / 1e6:.0f} megapixels). "
                                              f"The limit is {MAX_MEGAPIXELS:g} megapixels, so resize it first.")
    if min(w, h) < MIN_SIDE:
        raise ImageProblem("too_small", f"Too small to judge: {w} x {h} pixels. "
                                        f"Use an image at least {MIN_SIDE} pixels on its short side.")
    ratio = max(w, h) / min(w, h)
    if ratio > MAX_ASPECT:
        raise ImageProblem("bad_aspect", f"Too long and thin: {w:,} x {h:,} pixels, about {ratio:.0f}:1. The model looks at "
                                         f"the centre square, so crop it to under {MAX_ASPECT:g}:1 first.")
    return img


def prepare(data: bytes) -> np.ndarray:
    """Decode image bytes: short side to 299 px, centre crop 299 x 299, scaled to [-1, 1], CHW."""
    img = open_image(data)
    turn = _ORIENT.get(orientation(img))
    try:
        img.draft("RGB", (INPUT_SIZE * 2, INPUT_SIZE * 2))  # cheap JPEG downscale while decoding
        img.load()
    except (OSError, SyntaxError, ValueError, EOFError):
        raise ImageProblem("damaged", DAMAGED)
    img = to_rgb(img)
    if turn is not None:
        img = img.transpose(turn)
    w, h = img.size
    k = INPUT_SIZE / min(w, h)
    nw, nh = max(INPUT_SIZE, round(w * k)), max(INPUT_SIZE, round(h * k))
    img = img.resize((nw, nh), Image.Resampling.BILINEAR)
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
    """The visitor's IP address, for the per-visitor limits.

    Behind Caddy, the last X-Forwarded-For entry is the address Caddy itself saw the visitor connect from; anything
    before it was sent by the visitor and can be faked, so it is ignored. (uvicorn's --proxy-headers would trust the
    first entry, which let a visitor skip the break by sending a made-up header.) Without the header (no proxy), the
    connecting address is used.
    """
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        last = forwarded.split(",")[-1].strip()
        if last:
            return last
    return request.client.host if request.client else "unknown"


def wait_words(seconds: float) -> str:
    seconds = int(seconds) + 1
    if seconds < 90:
        return f"{seconds} seconds"
    minutes = round(seconds / 60)
    return f"{minutes} minute{'s' if minutes != 1 else ''}"


def too_many(detail: str, wait: float):
    raise HTTPException(status_code=429, detail=detail, headers={"Retry-After": str(int(wait) + 1)})


def cooldown_for(scored: int) -> int:
    if not scored:
        return 0
    return COOLDOWN_SECONDS + (LARGE_BATCH_EXTRA_SECONDS if scored > LARGE_BATCH else 0)


def start_visit(ip: str):
    """Refuse a visitor who is still cooling down or already has a batch being scored."""
    now = time.time()
    with _visitors_lock:
        if len(_visitors) > 5000:  # forget visitors whose cooldown is over
            for k in [k for k, v in _visitors.items() if not v["busy"] and v["until"] < now]:
                del _visitors[k]
        v = _visitors.setdefault(ip, {"until": 0.0, "busy": False})
        if v["busy"]:
            too_many("Your last batch is still being scored. Please wait for it to finish.", 10)
        wait = v["until"] - now
        if wait > 0:
            too_many(f"You've scored a batch recently. You can score more in {wait_words(wait)}.", wait)
        v["busy"] = True


def end_visit(ip: str, scored: int) -> int:
    """Start this visitor's cooldown; returns its length in seconds (0 when nothing was scored)."""
    seconds = cooldown_for(scored)
    with _visitors_lock:
        v = _visitors.setdefault(ip, {"until": 0.0, "busy": False})
        v["busy"] = False
        if seconds:
            v["until"] = time.time() + seconds
    return seconds


@app.get("/", include_in_schema=False)
def index():
    return FileResponse("static/index.html", headers={"Cache-Control": "no-cache"})


@app.get("/health", include_in_schema=False)
def health():
    return {"status": "ok", "model_loaded": _model is not None, "calibrated": _ref is not None,
            "queued_images": _queued, "server_cpu": round(load.server, 2), "server_memory": round(load.memory, 2),
            "core_other_load": round(load.other, 2), "free_memory_mb": load.free_mb}


@app.get("/config", include_in_schema=False)
def config():
    return {
        "max_files": MAX_FILES,
        "max_file_mb": MAX_FILE_MB,
        "cooldown_seconds": COOLDOWN_SECONDS,
        "large_batch": LARGE_BATCH,
        "large_batch_extra_seconds": LARGE_BATCH_EXTRA_SECONDS,
        "accept_threshold": ACCEPT_THRESHOLD,
        "consensus": CONSENSUS,
        "reference_photos": len(_ref) if _ref else 0,
    }


@app.post("/curate/")
def curate_images(request: Request, files: List[UploadFile] = File(...)):
    global _queued
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"Up to {MAX_FILES} images at a time, please.")

    ip = client_ip(request)
    with _queued_lock:
        busy = busy_reason(_queued, len(files))
        if busy:
            why, wait = busy
            report("Server busy: visitors are being turned away", "traffic:busy",
                   detail=f"Refused because {why}. Visitors are told to try again in about {wait_words(wait - 1)}.")
            raise HTTPException(status_code=503, headers={"Retry-After": str(wait)},
                                detail=f"The server is busy right now. "
                                       f"Please try again in about {wait_words(wait - 1)}"
                                       + (", or with fewer images." if len(files) > 10 else "."))
        start_visit(ip)  # may refuse with 429; nothing is queued yet
        _queued += len(files)
    scored = 0
    try:
        agent = (request.headers.get("user-agent") or "?")[:160]

        results, batch, slots, info = [], [], [], []
        for f in files:
            name = os.path.basename(f.filename or "image")[:200]
            entry = {"filename": name, "status": "error", "score": None, "percentile": None, "panel_mean": None,
                     "std_score": None, "distribution": None, "error": None, "code": None, "ref": None}
            data = f.file.read(MAX_FILE_BYTES + 1)
            context = {"file": name, "size": f"{len(data) / 1e6:.2f} MB" if len(data) <= MAX_FILE_BYTES else "too big",
                       "type": f.content_type, "batch": f"{len(files)} files", "browser": agent, "visitor": visitor_tag(ip)}
            if len(data) > MAX_FILE_BYTES:
                size = f.size / 1e6 if getattr(f, "size", None) else None
                entry.update(code="too_big", error=(f"This file is {size:.1f} MB; " if size else "This file is over ")
                             + f"the limit is {MAX_FILE_MB:g} MB. Export a smaller JPEG.")
            else:
                try:
                    batch.append(prepare(data))
                    slots.append(len(results))
                    info.append(context)
                except ImageProblem as p:
                    entry.update(code=p.code, error=p.message)
                except Exception as e:  # a bug on our side: tell the visitor, report it, score the rest
                    ref = new_ref()
                    report_exception("Couldn't read an uploaded image", e, ref=ref, context=context)
                    entry.update(code="internal", ref=ref,
                                 error=f"Something failed on our side while reading this image (ref {ref}). "
                                       "It's been reported. Try again, or try another image.")
            results.append(entry)

        if batch:
            t0 = time.time()
            try:
                with _model_lock:
                    preds = predict(np.stack(batch))
            except Exception as e:
                ref = new_ref()
                report_exception("The model failed while scoring a batch", e, ref=ref,
                                 context={"batch": f"{len(batch)} images", "files": ", ".join(c["file"] for c in info),
                                          "browser": agent, "visitor": visitor_tag(ip)})
                for i in slots:
                    results[i].update(code="internal", ref=ref,
                                      error=f"Scoring failed on our side (ref {ref}). It's been reported. Please try again.")
                return JSONResponse(results, headers={"X-Cooldown-Seconds": "0"})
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
            scored = len(slots)
            logger.info("Scored %d of %d files in %.1fs", len(batch), len(files), time.time() - t0)
        return JSONResponse(results, headers={"X-Cooldown-Seconds": str(cooldown_for(scored))})
    finally:
        end_visit(ip, scored)
        with _queued_lock:
            _queued -= len(files)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    ref = new_ref()
    report_exception("Unexpected server error", exc, ref=ref, context={"path": request.url.path,
                     "browser": (request.headers.get("user-agent") or "?")[:160]})
    return JSONResponse(status_code=500, content={
        "detail": f"Something failed on our side (ref {ref}). It's been reported, so please try again in a moment.",
        "code": "internal", "ref": ref})
