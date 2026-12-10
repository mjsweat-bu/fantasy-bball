# Hosted dashboard: one container serving the API and the built page on port 7860 (Hugging Face Spaces).
# Build context = the repo root (locally: docker build -f dashboard/Dockerfile .) or the deploy bundle the
# GitHub Action assembles with the same layout. Secrets come from the host as environment variables:
#   DASHBOARD_PASSWORD, DATABASE_URL (read-only role), ESPN_LEAGUE_ID, ESPN_S2, ESPN_SWID

# ---- page: Vite build
FROM node:22-bookworm-slim AS web
WORKDIR /web
COPY dashboard/web/package.json dashboard/web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY dashboard/web/ ./
RUN npm run build

# ---- API
FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FBB_REQUIRE_PASSWORD=1
# Spaces run the container as uid 1000
RUN useradd -m -u 1000 user
WORKDIR /app
COPY dashboard/requirements.txt dashboard/requirements.txt
RUN pip install -r dashboard/requirements.txt
COPY src/ src/
COPY analysis/lineup.py analysis/daily_lineup.py analysis/trade_eval.py analysis/
COPY sql/analysis/ sql/analysis/
COPY dashboard/api/ dashboard/api/
COPY --from=web /web/dist dashboard/web/dist
RUN chown -R user /app
USER user
EXPOSE 7860
CMD ["python", "-m", "uvicorn", "app:app", "--app-dir", "dashboard/api", "--host", "0.0.0.0", "--port", "7860", \
     "--proxy-headers", "--forwarded-allow-ips", "*"]
