FROM python:3.11-slim

WORKDIR /app

# Install uv for fast dependency resolution
RUN pip install uv --no-cache-dir

# Copy dependency files first for layer caching
COPY pyproject.toml ./

# Install runtime dependencies only (no dev extras)
RUN uv pip install --system -e . --no-cache

# Copy source code
COPY src/ ./src/
COPY config.yaml ./

# Create runtime directories
RUN mkdir -p data/processed models reports

# Default: run the API
EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
