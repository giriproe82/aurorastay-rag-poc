FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/app/hf_cache

# CPU-only PyTorch keeps the image small (no GPU needed for a 33M-parameter embedder)
RUN pip install --no-cache-dir --default-timeout=120 filelock typing-extensions sympy networkx jinja2 fsspec setuptools && pip install --no-cache-dir --default-timeout=120 torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the embedding model weights into the image so start-up needs no internet access
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY . .
EXPOSE 8000
CMD ["gunicorn", "-b", "0.0.0.0:8000", "--workers", "1", "--timeout", "180", "app:app"]
