# Ingestion with OCR. Build from the repository root:
#   docker build --platform linux/amd64 -f deploy/ingest.Dockerfile -t tribunal-ingest .
#   add --build-arg PIP_EXTRAS=openai,s3,postgres to bundle the generation client
#   add --build-arg TESSERACT_LANGS="eng hin tam" to change the OCR languages
FROM python:3.12-slim

ARG TESSERACT_LANGS="eng hin"
RUN apt-get update \
    && apt-get install -y --no-install-recommends ocrmypdf tesseract-ocr fonts-dejavu-core \
        $(for l in $TESSERACT_LANGS; do echo "tesseract-ocr-$l"; done) \
    && rm -rf /var/lib/apt/lists/*

# Only what the install and the runtime read; tests and stray local files stay out of the image.
COPY backend/pyproject.toml backend/README.md /src/backend/
COPY backend/src /src/backend/src
COPY backend/config /src/backend/config
ARG PIP_EXTRAS="s3,postgres"
RUN pip install --no-cache-dir "/src/backend[${PIP_EXTRAS}]" \
    && mkdir -p /app \
    && cp -r /src/backend/config /app/config \
    && rm -rf /src \
    && useradd --system --create-home --uid 10010 tribunal \
    && mkdir -p /data/storage \
    && chown tribunal /data/storage

WORKDIR /app
# APP_PROFILE, DATABASE_URL, secrets and RUNTIME_CONFIG are supplied at start.
ENV HOST=0.0.0.0 \
    PORT=8080 \
    PDF_FONT_REGULAR=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf \
    PDF_FONT_BOLD=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
USER tribunal
EXPOSE 8080
CMD ["tribunal", "serve"]
