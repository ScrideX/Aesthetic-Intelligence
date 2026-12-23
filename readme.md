# Aesthetic Intelligence

A FastAPI application that scores how visually appealing a photo is. It runs **NIMA (Neural Image Assessment)** on an **InceptionResNetV2** backbone trained on the AVA dataset, then ranks the prediction against 1,200 photos that people have rated, so the score means something you can compare.

Upload one image or a batch through the page or the API, and get back a 1 to 10 score, the share of rated photos it beats, and the predicted spread of votes.

[![Live Preview](./static/assets/imgs/preview.png)](https://iabnormal.com/aesthetic/)

---

## Table of Contents
- [The model](#the-model)
- [How a score is made](#how-a-score-is-made)
- [Accuracy](#accuracy)
- [Setup](#setup)
- [Contact](#contact)
- [License](#license)

---

## The model

[NIMA](https://ieeexplore.ieee.org/document/8352823) predicts how a panel of photographers would vote on an image, as a distribution over the scores 1 to 10, rather than a single number.

- **Backbone:** InceptionResNetV2, through [timm](https://github.com/huggingface/pytorch-image-models).
- **Head:** global average pooling and a 10-way softmax.
- **Weights:** trained on AVA (about 250,000 photos, each rated by around 200 photographers) by [IQA-PyTorch (pyiqa)](https://github.com/chaofengc/IQA-PyTorch). The Docker build downloads them from the project's Hugging Face repository and checks their SHA-256.

The site used NIMA on MobileNet (TensorFlow) until December 2026. It was replaced after the comparison in [Accuracy](#accuracy).

---

## How a score is made

1. **Preprocessing:** the image is decoded in memory and rotated according to its EXIF data. It's resized so the short side is 299 pixels, and the centre 299 × 299 square is used.
2. **Prediction:** the model outputs a probability for each vote from 1 to 10. Their weighted average is the *panel average*; their standard deviation shows how much raters would disagree.
3. **Calibration:** the panel average is ranked among the panel averages of 1,200 reference photos (`calibration.json`: 600 from AVA and 600 from the TAD66K test split). The rank *p* becomes the score `5 + 1.5 × z(p)`, where *z* is the standard normal quantile, clipped to 1 to 10. So 5.0 is the middle photo, 6.5 the top 16%, 8.0 the top 2% and 3.5 the bottom 16%. Raw panel averages bunch up between about 4 and 6.5, which made the old 5.0 cutoff feel arbitrary.
4. **Verdict:** a score of 5.0 or more (the top half) is "accepted" (a keeper); the rest are "rejected".

**Privacy:** the page shrinks each photo in the browser (short side 1,000 px, JPEG; photos already smaller than that, under 2 MB, go untouched) before uploading it, so the full-size original never leaves the device; files the browser can't decode are sent as they are. On the server, images are never written to disk (uploads are kept in memory, not spooled to temporary files): they are scored in memory on the server and discarded within the request. They are never sent to any other service or AI company, and never used to train anything; the model's weights are fixed. The page shows previews from the visitor's own browser. Error reports carry a file's name, size and type, never the image.

---

## Accuracy

Measured in December 2026 on 600 photos from the TAD66K test split, which none of the models were trained on (each photo rated by at least 1,200 people), on one ARM core:

| Model | Rank agreement (SRCC) | Picks the photo people preferred* | Time per photo |
|---|---|---|---|
| NIMA InceptionResNetV2 (this app) | 0.40 | 66% | 0.8 s |
| NIMA MobileNet (previous app) | 0.28 | 61% | 0.2 s |
| TOPIQ Swin (pyiqa `topiq_iaa`) | 0.43 | not measured | 3.6 s |
| TOPIQ ResNet-50 (pyiqa `topiq_iaa_res50`) | 0.41 | not measured | 2.5 s |

\* Among pairs of photos whose human ratings differ by at least 0.5.

TOPIQ Swin was marginally better but more than three times slower, and returns only a single number, not a vote distribution. Aesthetic judgement is subjective, so no model agrees closely with people on photos it hasn't seen: treat the score as a strong hint.

---

## Setup

### Prerequisites
- Python 3.12 and Git, or Docker.

### Run locally

```bash
git clone https://github.com/ScrideX/Aesthetic-Intelligence.git
cd Aesthetic-Intelligence
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 torchvision==0.29.2
pip install -r requirements.txt
mkdir -p weights
curl -L -o weights/NIMA_InceptionV2_ava-b0c77c00.pth \
  https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/NIMA_InceptionV2_ava-b0c77c00.pth
uvicorn app:app --host 0.0.0.0 --port 8000
```

The app is then at `http://localhost:8000`. The model loads at startup (a few seconds).

### Run with Docker

The image builds for both amd64 and arm64 and downloads the weights itself.

```bash
docker build -t aesthetic-intelligence .
docker run -p 8000:8000 aesthetic-intelligence
```

It peaks at about 1 GB of RAM and scores a photo in under a second on one CPU core. Behind a reverse proxy it can live under a sub-path (for example `/aesthetic/`): every link in the page is relative, so the proxy only needs to strip the prefix.

### Settings

Environment variables, all optional:

| Variable | Default | Meaning |
|---|---|---|
| `MAX_FILES` | 50 | Images per request (scored 5 at a time to keep memory flat) |
| `MAX_FILE_MB` | 10 | Size limit per image |
| `COOLDOWN_SECONDS` | 900 | Break after a visitor's batch before their next one (15 minutes). Only scored images count: a batch with none scored starts no break |
| `LARGE_BATCH` | 10 | Batches with more scored images than this get the extra break below |
| `LARGE_BATCH_EXTRA_SECONDS` | 900 | Extra break after a large batch (so 30 minutes in all) |
| `MAX_WAIT_SECONDS` | 90 | A new batch gets 503 "server is busy" when finishing it would take longer than this, counting images already queued and how busy the app's CPU core is (sampled every 2 s) |
| `CPU_SOFT_CAP` | 0.9 | New batches also get "server is busy" when the whole server's CPU use is at this share or above, so it never runs flat out |
| `MEMORY_SOFT_CAP` | 0.9 | ...or when the server's memory use is at this share or above |
| `CPU_QUOTA` | 0.9 | The container's own CPU limit in cores (Docker `cpus`), used to estimate how long a batch takes |
| `ACCEPT_THRESHOLD` | 5.0 | Score at which an image counts as accepted |
| `TORCH_THREADS` | 1 | CPU threads for the model |
| `MAX_MEGAPIXELS` | 60 | Largest image, in megapixels |
| `MIN_SIDE` | 64 | Smallest short side, in pixels |
| `MAX_ASPECT` | 10 | Longest allowed ratio of long side to short side |
| `REPORT_URL`, `REPORT_TOKEN` | not set | Where errors on the server's side are sent, with a shared token (on iabnormal.com: the Egghead Discord bot's errors channel). Leave unset to only log them |

### API

- `POST /curate/`: multipart form with one or more `files`. Returns one object per file:
  - `filename`;
  - `status`: `accepted`, `rejected` or `error`;
  - `score`: the calibrated score from 1 to 10;
  - `percentile`: the share of reference photos it beats, 0 to 100;
  - `panel_mean` and `std_score`: the raw predicted panel average and spread;
  - `distribution`: 10 probabilities for votes 1 to 10;
  - `error`: why the file wasn't scored, written for the visitor;
  - `code`: the reason as a word: `too_big`, `too_many_pixels`, `too_small`, `bad_aspect`, `heic`, `avif`, `video`, `pdf`, `svg`, `unknown`, `damaged`, `empty` or `internal`;
  - `ref`: for `internal` errors, a short code that also appears in the server log and the error report.

  The header `X-Cooldown-Seconds` gives the break before this visitor's next batch. Returns 429 with `Retry-After` during the break or while the visitor's previous batch is still being scored, 503 with `Retry-After` when there's too much traffic, and 500 with `detail` and `ref` for an unexpected error. One unreadable file never fails the rest of the batch.
- `GET /config`: the limits above, the consensus thresholds and the number of reference photos.
- `GET /health`: `{"status": "ok", "model_loaded": true, "calibrated": true, "queued_images": 0, "server_cpu": 0.04, "server_memory": 0.21, "core_other_load": 0.02, "free_memory_mb": 9400}`. `server_cpu` and `server_memory` are shares of the whole server (the soft caps compare against them); `core_other_load` is the share of the app's core used by other processes.

---

## Contact

Questions or feedback: [whois@iabnormal.com](mailto:whois@iabnormal.com)

---

## License

This project's code is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

The NIMA weights come from [IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch), which is licensed for **non-commercial use only** ([PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0/)). Using them in a commercial product needs the authors' permission.
