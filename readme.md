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

Images are never written to disk: they are scored in memory and discarded within the request. The page shows previews from the visitor's own browser.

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
| `MAX_FILES` | 10 | Images per request |
| `MAX_FILE_MB` | 10 | Size limit per image |
| `COOLDOWN_SECONDS` | 15 | Seconds between requests from one visitor |
| `MAX_IMAGES_PER_HOUR` | 100 | Images per visitor in any rolling hour |
| `MAX_WAITING_BATCHES` | 6 | Requests allowed to queue behind the one being scored; beyond that the API returns 503 |
| `ACCEPT_THRESHOLD` | 5.0 | Score at which an image counts as accepted |
| `TORCH_THREADS` | 1 | CPU threads for the model |

### API

- `POST /curate/`: multipart form with one or more `files`. Returns one object per file:
  - `filename`;
  - `status`: `accepted`, `rejected` or `error`;
  - `score`: the calibrated score from 1 to 10;
  - `percentile`: the share of reference photos it beats, 0 to 100;
  - `panel_mean` and `std_score`: the raw predicted panel average and spread;
  - `distribution`: 10 probabilities for votes 1 to 10;
  - `error`.

  Returns 429 with `Retry-After` during the cooldown or when the hourly limit is reached, and 503 when the queue is full.
- `GET /config`: the limits above, the consensus thresholds and the number of reference photos.
- `GET /health`: `{"status": "ok", "model_loaded": true, "calibrated": true}`.

---

## Contact

Questions or feedback: [whois@iabnormal.com](mailto:whois@iabnormal.com)

---

## License

This project's code is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

The NIMA weights come from [IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch), which is licensed for **non-commercial use only** ([PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0/)). Using them in a commercial product needs the authors' permission.
