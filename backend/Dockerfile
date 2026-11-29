# ==============================================================================
# BACKEND CONTAINER IMAGE FOR AURORASTAY POLICY RAG API
# Builds a self-contained CPU runtime image with pre-cached Hugging Face
# embeddings, the serialized FAISS vector index, and Gunicorn serving `app:rag_api`.
# ==============================================================================

# Use a slim Python 3.13 base image to keep the container footprint small.
FROM python:3.13.15-slim

# Stream logs immediately without stdout/stderr buffering and prevent writing
# `.pyc` bytecode files inside the container filesystem.
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# ------------------------------------------------------------------------------
# 1. INSTALL PYTORCH (CPU WHEEL) AND APPLICATION DEPENDENCIES
# ------------------------------------------------------------------------------
# Install CPU-only PyTorch first so pip does not pull large GPU/CUDA wheels,
# then install the remaining pinned packages from `requirements.txt`.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ------------------------------------------------------------------------------
# 2. PRE-CACHE EMBEDDING MODEL & ENFORCE OFFLINE RUNTIME MODE
# ------------------------------------------------------------------------------
# Store Hugging Face weights in a predictable path inside `/app` and bake the
# embedding model into the image layer during build time.
ENV HF_HOME=/app/hf_cache
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('HarishMaths/Hotel-Policy-Embedding')"

# Disable runtime Hub network checks so container startup stays deterministic
# and does not block on external Hugging Face requests.
ENV TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1

# ------------------------------------------------------------------------------
# 3. COPY APPLICATION CODE & SERIALIZED VECTORSTORE ARTIFACTS
# ------------------------------------------------------------------------------
# Copy the Flask entry point (`app.py`), RAG helpers (`rag_utils.py`), and the
# pre-built FAISS index directory (`index.faiss` + `index.pkl`). Ensure the
# folder name here matches `INDEX_DIR` / `VECTORSTORE_PATH` in your app code.
COPY rag_utils.py app.py ./
COPY rag_vectorstore ./rag_vectorstore

# ------------------------------------------------------------------------------
# 4. EXPOSE PORT & START GUNICORN WSGI SERVER
# ------------------------------------------------------------------------------
# Expose port 7860 (standard for Hugging Face Spaces and container health probes).
EXPOSE 7860

# Run a single Gunicorn worker (`-w 1`) to avoid duplicating embeddings/FAISS in
# RAM, with a 120s timeout to accommodate model/LLM latency.
CMD ["gunicorn", "-w", "1", "--timeout", "120", "-b", "0.0.0.0:7860", "app:rag_api"]
