# Aesthetic Intelligence

A FastAPI application that implements **NIMA (Neural Image Assessment)**, a deep learning model designed to predict the aesthetic quality of images. 
This application leverages the power of NIMA, built on top of **MobileNet**, to score images based on how visually appealing they are. 
Users can upload single images or a batch of images through this FastAPI service and receive aesthetic quality scores in return. 
The scores are based on a 10-point scale, where the more aesthetically pleasing the image is, the higher the score will be.

[![Live Preview](./static/assets/imgs/preview.png)](https://iab-aestheticintelligence.onrender.com)

---

## Table of Contents
- [NIMA Model Overview](#nima-model-overview)
- [Scoring Methodology](#scoring-methodology)
- [Setup Instructions](#setup-instructions)
- [Contact](#contact)
- [License](#license)

---

## NIMA Model Overview

In this implementation, we utilize **MobileNet** as the backbone of the NIMA model. MobileNet is a lightweight CNN (Convolutional Neural Network) designed for mobile and edge devices, which makes it suitable for image scoring tasks where computational resources might be limited.

The key idea behind NIMA is:
1. **Model Architecture**: MobileNet extracts image features, and the NIMA model then applies a softmax output layer with 10 nodes representing scores from 1 to 10.
2. **Scoring Mechanism**: The model outputs probabilities for each score, and a weighted average is calculated to get the mean score, which reflects the perceived aesthetic quality of the image.

For more on NIMA, [click here](https://ieeexplore.ieee.org/document/8352823)

### Why MobileNet?
MobileNet is known for its efficiency and accuracy in various image classification tasks. Its small size and fast inference speed make it ideal for mobile applications and scenarios where resources are limited, without sacrificing performance.

---

## Scoring Methodology

The image scoring process involves the following steps:
1. **Preprocessing**: Each image is decoded in memory, rotated according to its EXIF data and resized to 224x224 (the input size expected by MobileNet).
2. **Prediction**: The image is passed through the MobileNet-based NIMA model, which outputs a probability distribution over scores ranging from 1 to 10.
3. **Score Calculation**: The mean of that distribution is the score; its standard deviation shows how much raters would disagree.
4. **Classification**: Images scoring 5.0 or more are marked "accepted" (keepers); the rest are "rejected".

Images are never written to disk: they are scored in memory and discarded within the request. The page shows previews from the visitor's own browser.

---

## Setup Instructions

### Prerequisites
- Python 3.12 (TensorFlow 2.16 does not support newer versions), or Docker
- Git

### Run locally

```bash
git clone https://github.com/ScrideX/Aesthetic-Intelligence.git
cd Aesthetic-Intelligence
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

The app is then at `http://localhost:8000`. The model loads at startup (a few seconds).

### Run with Docker

The image builds for both amd64 and arm64.

```bash
docker build -t aesthetic-intelligence .
docker run -p 8000:8000 aesthetic-intelligence
```

It uses about 500 MB of RAM. Behind a reverse proxy it can live under a sub-path (for example `/aesthetic/`): every link in the page is relative, so the proxy only needs to strip the prefix.

### Model Weights

The pre-trained NIMA MobileNet weights are included at `weights/mobilenet_weights.h5`.

### Settings

Environment variables, all optional:

| Variable | Default | Meaning |
|---|---|---|
| `MAX_FILES` | 10 | Images per request |
| `MAX_FILE_MB` | 10 | Size limit per image |
| `COOLDOWN_SECONDS` | 15 | Seconds between requests from one visitor |
| `ACCEPT_THRESHOLD` | 5.0 | Score at which an image counts as accepted |

### API

- `POST /curate/`: multipart form with one or more `files`. Returns one object per file: `filename`, `status` (`accepted`, `rejected` or `error`), `mean_score`, `std_score`, `distribution` (10 probabilities for scores 1 to 10) and `error`. Returns 429 with `Retry-After` during the cooldown.
- `GET /config`: the limits above.
- `GET /health`: `{"status": "ok", "model_loaded": true}`.

---

## Contact

Questions or feedback: [whois@iabnormal.com](mailto:whois@iabnormal.com)

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
