# syntax=docker/dockerfile:1
# Build stage: install pinned dependencies and the package into a venv.
FROM python:3.11-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

# Runtime stage: no compilers, non-root user. The model binary and data are NOT in the image:
# mount ./models at /app/models (see docker-compose.yml and the README).
FROM python:3.11-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 appuser
COPY --from=build /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 NOSHOW_MODEL_DIR=/app/models NOSHOW_LOG_PATH=/app/logs/predictions.jsonl
WORKDIR /app
RUN mkdir -p /app/models /app/logs && chown appuser /app/logs
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "noshow.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
