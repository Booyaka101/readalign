FROM python:3.11-slim

ARG INSTALL_CUDA=0

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir . \
    && if [ "$INSTALL_CUDA" = "1" ]; then \
        pip install --no-cache-dir nvidia-cublas-cu12 nvidia-cudnn-cu12; \
    fi

ENV XDG_CACHE_HOME=/cache

VOLUME ["/in", "/out", "/cache"]

ENTRYPOINT ["readalign"]
CMD ["watch", "--in", "/in", "--out", "/out"]
