FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install PyTorch CPU-only terlebih dahulu agar image lebih ringkas dan cepat di-build
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Copy manifest dan install dependensi proyek
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# Copy aplikasi, konfigurasi, dan index produksi (heading_aware)
COPY app ./app
COPY configs ./configs
COPY data/indexes/heading_aware ./data/indexes/heading_aware

EXPOSE 8501

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
