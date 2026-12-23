# Builds for amd64 and arm64 (Oracle Ampere A1).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# CPU-only PyTorch (the default wheels pull in GPU libraries this server can't use).
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 torchvision==0.29.2
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# NIMA InceptionResNetV2 weights trained on AVA, from IQA-PyTorch (pyiqa); too big for git, checked by SHA-256.
ARG WEIGHTS_URL=https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/NIMA_InceptionV2_ava-b0c77c00.pth
ARG WEIGHTS_SHA256=b0c77c00c789565be8e6af96c1641bbad716c1592bff1cdc749c6006b95bd34e
RUN mkdir weights && python -c "import hashlib,sys,urllib.request; \
p='weights/NIMA_InceptionV2_ava-b0c77c00.pth'; urllib.request.urlretrieve(sys.argv[1], p); \
h=hashlib.sha256(open(p,'rb').read()).hexdigest(); assert h==sys.argv[2], 'weights checksum mismatch: '+h" \
    "$WEIGHTS_URL" "$WEIGHTS_SHA256"

COPY app.py calibration.json ./
COPY static ./static

RUN useradd --system --uid 10001 app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=60s --timeout=5s --start-period=90s \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"

# --no-proxy-headers: the app reads the visitor's IP itself from the last X-Forwarded-For entry (see client_ip),
# which a visitor can't fake; uvicorn's own handling would trust the first one.
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT} --no-proxy-headers --workers 1"]
