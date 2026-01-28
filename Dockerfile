FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY app/requirements.txt /app/requirements.txt

ARG INSTALL_FLASH_ATTN=0
RUN pip install -r /app/requirements.txt && \
    if [ "$INSTALL_FLASH_ATTN" = "1" ]; then \
        pip install -U flash-attn --no-build-isolation; \
    fi

COPY app /app/app

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
