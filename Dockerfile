# This Dockerfile is intentionally left blank.
# Only Milvus runs in Docker (see docker-compose.yml).
# Run your Python app locally in a virtual environment for best chunking and dev experience.
FROM python:3.11-slim

# Create app directory
WORKDIR /app

# Prevent Python from writing .pyc files and enable stdout buffering
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system deps in one layer
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        libmupdf-dev \
        mupdf-tools \
        curl \
        && rm -rf /var/lib/apt/lists/* \
        && apt-get clean

# Copy requirements first for better caching
COPY requirements.txt /app/requirements.txt

# Install Python packages with optimizations
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy only necessary app files
COPY app.py /app/
COPY pdf_to_milvus.py /app/
COPY chunking_utils.py /app/

# Create pdfs directory
RUN mkdir -p /app/pdfs

# Expose Streamlit port
EXPOSE 8501

# Simplified health check
HEALTHCHECK --interval=60s --timeout=10s --start-period=30s --retries=2 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Default command runs Streamlit UI
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
