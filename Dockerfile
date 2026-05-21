FROM python:3.11-slim

WORKDIR /app

# Install uv for fast dependency resolution
RUN pip install uv --no-cache-dir

# Copy dependency manifest first so layer is cached until deps change
COPY pyproject.toml README.md ./

# Install runtime dependencies only (no dev extras)
RUN uv pip install --system -e . --no-cache

# Copy source code and config
COPY src/ ./src/
COPY config.yaml ./

# Create runtime directories (bind-mounted at runtime; pre-create for fallback)
RUN mkdir -p data/processed models reports mlruns

# Default: run the API with 4 workers so SHAP CPU work doesn't bottleneck
# a single event loop. Override via docker-compose command: field if needed.
EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
