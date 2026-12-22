FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir .

ENV XDG_CACHE_HOME=/cache

VOLUME ["/in", "/out", "/cache"]

ENTRYPOINT ["readalign"]
CMD ["watch", "--in", "/in", "--out", "/out"]
