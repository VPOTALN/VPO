FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Paire PyTorch CPU ; les poids de modèles et COCO ne sont pas intégrés à l'image.
RUN python -m pip install --upgrade pip \
    && python -m pip install torch==2.5.1 torchvision==0.20.1 \
       --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt ./requirements.txt
RUN python -m pip install -r requirements.txt

CMD ["sh"]
