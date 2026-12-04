# API and generation jobs. Build from the repository root:
#   docker build --platform linux/amd64 -f deploy/api.Dockerfile -t tribunal-api .
FROM node:22.22.0-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

# Only what the install and the runtime read; tests and stray local files stay out of the image.
COPY backend/pyproject.toml backend/README.md /src/backend/
COPY backend/src /src/backend/src
COPY backend/config /src/backend/config
RUN pip install --no-cache-dir "/src/backend[openai,s3,postgres]" \
    && mkdir -p /app \
    && cp -r /src/backend/config /app/config \
    && rm -rf /src \
    && useradd --system --create-home --uid 10010 tribunal \
    && mkdir -p /data/storage \
    && chown tribunal /data/storage
COPY --from=web /web/dist /app/frontend

WORKDIR /app
# APP_PROFILE, DATABASE_URL, secrets and RUNTIME_CONFIG (for example
# /app/config/runtime.example.yaml) are supplied as environment variables at start.
ENV HOST=0.0.0.0 \
    PORT=8080 \
    PDF_FONT_REGULAR=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf \
    PDF_FONT_BOLD=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
USER tribunal
EXPOSE 8080
CMD ["tribunal", "serve"]
