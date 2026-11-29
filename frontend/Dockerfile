# ==============================================================================
# FRONTEND CONTAINER IMAGE FOR AURORASTAY POLICY ASSISTANT (STREAMLIT UI)
# Builds a lightweight Python 3.13 container that serves the Streamlit web UI
# on port 8501 and communicates with the Flask RAG backend over HTTP.
# ==============================================================================

# Use a slim Python 3.13 image to keep the frontend runtime image small.
FROM python:3.13.15-slim

# Flush stdout/stderr immediately so container logs appear in real time, and
# skip `.pyc` file generation inside `/app`.
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# ------------------------------------------------------------------------------
# 1. INSTALL FRONTEND DEPENDENCIES
# ------------------------------------------------------------------------------
# Install only `requests` and `streamlit` (no heavy ML/vector packages needed).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ------------------------------------------------------------------------------
# 2. COPY STREAMLIT APPLICATION
# ------------------------------------------------------------------------------
# Copy the UI entry point (`app.py`); `BACKEND_URL` is supplied at runtime via
# environment configuration rather than baked into the image.
COPY app.py .

# ------------------------------------------------------------------------------
# 3. EXPOSE PORT & START STREAMLIT SERVER
# ------------------------------------------------------------------------------
# Default Streamlit HTTP port.
EXPOSE 8501

# Bind to `0.0.0.0` so external/container network interfaces can reach the UI.
# XSRF protection is disabled only because Codespaces' port-forwarding proxy
# breaks Streamlit's XSRF cookie check.
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.enableXsrfProtection=false"]
