"""
Flask REST API for the Aurora Stay policy assistant.
Loads the Hugging Face embedding model and persisted FAISS index once at
startup, and exposes endpoints for health checks, top-k chunk retrieval, and
grounded policy Q&A.
"""

import os
from flask import Flask, jsonify, request
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Import RAG helpers; ensure `rag_utils.py` defines `retrieve(...)` and
# `rag(...)` with matching keyword arguments (`vectorstore`, `model_name`, etc.).
from rag_utils import rag, retrieve


# ------------------------------------------------------------------------------
# 1. CONFIGURATION & PATH RESOLUTION
# ------------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "HarishMaths/Hotel-Policy-Embedding")

# Resolve relative vectorstore paths against `backend_files/` so the service
# starts reliably whether launched from `backend_files/` or the project root.
_raw_vs_path = os.getenv("VECTORSTORE_PATH", "faiss_index")
VECTORSTORE_PATH = (
    _raw_vs_path
    if os.path.isabs(_raw_vs_path)
    else os.path.join(BASE_DIR, _raw_vs_path)
)

DEFAULT_K = 2
MIN_K = 1
MAX_K = 8
MAX_QUERY_CHARS = 1000


# ------------------------------------------------------------------------------
# 2. INITIALIZE FLASK APP, EMBEDDINGS & FAISS VECTORSTORE (ONCE AT IMPORT)
# ------------------------------------------------------------------------------
rag_api = Flask("Aurora Stay API")

# Load embeddings on CPU with normalized vectors to match cosine/IP indexing.
embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": os.getenv("EMBEDDING_DEVICE", "cpu")},
    encode_kwargs={"normalize_embeddings": True},
)

if not os.path.isdir(VECTORSTORE_PATH):
    raise FileNotFoundError(
        f"FAISS vectorstore directory not found at '{VECTORSTORE_PATH}'. "
        "Save the index first using `vectorstore.save_local(...)`."
    )

# `allow_dangerous_deserialization=True` is required by modern LangChain to
# deserialize `index.pkl` from our trusted local build artifact.
vectorstore = FAISS.load_local(
    VECTORSTORE_PATH,
    embeddings,
    allow_dangerous_deserialization=True,
)
print(f"Vectors stored: {vectorstore.index.ntotal}")


# ------------------------------------------------------------------------------
# 3. REQUEST PARSING & VALIDATION HELPER
# ------------------------------------------------------------------------------
def _parse_rag_request(*, include_gen_params: bool = False):
    """
    Validates and normalizes the incoming JSON payload for POST query endpoints.

    Args:
        include_gen_params (bool): When True, also parses optional
            `model_name`, `temperature`, `top_p`, and `max_tokens` fields.

    Returns:
        tuple: `(payload_dict, error_response)` where `error_response` is a
        `(Response, status_code)` tuple on invalid input, or `None` if valid.
    """
    # `silent=True` returns `None` on invalid/empty JSON so we can return a
    # structured 400 JSON error instead of an unhandled parse exception.
    raw_data = request.get_json(silent=True)
    data = raw_data if isinstance(raw_data, dict) else {}

    raw_query = data.get("query")
    query = raw_query.strip() if isinstance(raw_query, str) else ""
    if not query:
        return None, (jsonify({"error": "'query' is required"}), 400)
    if len(query) > MAX_QUERY_CHARS:
        return (
            None,
            (jsonify({"error": f"'query' must be <= {MAX_QUERY_CHARS} characters"}), 400),
        )

    raw_k = data.get("k", DEFAULT_K)
    if isinstance(raw_k, bool):
        return None, (jsonify({"error": "'k' must be an integer"}), 400)
    try:
        k = max(MIN_K, min(int(raw_k), MAX_K))
    except (TypeError, ValueError):
        return None, (jsonify({"error": "'k' must be an integer"}), 400)

    parsed = {"query": query, "k": k}

    if include_gen_params:
        model_name = str(data.get("model_name") or os.getenv("LLM_MODEL", "gpt-4o-mini")).strip()
        try:
            temperature = float(data.get("temperature", 0.0))
            top_p = float(data.get("top_p", 1.0))
            max_tokens = int(data.get("max_tokens", 512))
        except (TypeError, ValueError):
            return None, (jsonify({"error": "Invalid generation parameter type"}), 400)

        if isinstance(data.get("max_tokens"), bool) or max_tokens <= 0:
            return None, (jsonify({"error": "'max_tokens' must be a positive integer"}), 400)

        parsed.update({
            "model_name": model_name,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        })

    return parsed, None


# ------------------------------------------------------------------------------
# 4. ROUTES / ENDPOINTS
# ------------------------------------------------------------------------------
@rag_api.get("/")
def home():
    """Handles GET requests to the root URL."""
    return "Welcome to the Aurora Stay RAG API!"


@rag_api.get("/health")
def health():
    """Health check endpoint reporting index readiness and stored vector count."""
    return jsonify({
        "status": "ok",
        "vectors_stored": int(vectorstore.index.ntotal),
    })


@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    """
    Retrieves the top-k relevant policy chunks from the FAISS vectorstore
    without invoking the LLM.

    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 3
    }
    """
    parsed, err = _parse_rag_request(include_gen_params=False)
    if err:
        return err

    try:
        chunks = retrieve(
            query=parsed["query"],
            k=parsed["k"],
            vectorstore=vectorstore,
        )
        return jsonify({
            "query": parsed["query"],
            "k": parsed["k"],
            "relevant_chunks": chunks,
        })
    except Exception as e:
        rag_api.logger.exception("Failed in /v1/relevant_chunks")
        return jsonify({"error": f"retrieval failed: {type(e).__name__}"}), 500


@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    """
    Runs the full RAG pipeline and returns the generated answer, retrieved
    chunks, and generation parameters used.

    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 3,
        "model_name": "gpt-4o-mini",
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 512
    }
    """
    parsed, err = _parse_rag_request(include_gen_params=True)
    if err:
        return err

    try:
        answer, chunks = rag(
            query=parsed["query"],
            k=parsed["k"],
            model_name=parsed["model_name"],
            temperature=parsed["temperature"],
            top_p=parsed["top_p"],
            max_tokens=parsed["max_tokens"],
            vectorstore=vectorstore,
        )
        return jsonify({
            "query": parsed["query"],
            "k": parsed["k"],
            "model_name": parsed["model_name"],
            "temperature": parsed["temperature"],
            "top_p": parsed["top_p"],
            "max_tokens": parsed["max_tokens"],
            "relevant_chunks": chunks,
            "answer": answer,
        })
    except Exception as e:
        rag_api.logger.exception("Failed in /v1/answer_with_relevant_chunks")
        return jsonify({"error": f"answer generation failed: {type(e).__name__}"}), 500


@rag_api.post("/v1/answer")
def answer():
    """
    Runs the full RAG pipeline and returns only the generated answer.

    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 3,
        "model_name": "gpt-4o-mini",
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 512
    }
    """
    parsed, err = _parse_rag_request(include_gen_params=True)
    if err:
        return err

    try:
        generated_answer, _ = rag(
            query=parsed["query"],
            k=parsed["k"],
            model_name=parsed["model_name"],
            temperature=parsed["temperature"],
            top_p=parsed["top_p"],
            max_tokens=parsed["max_tokens"],
            vectorstore=vectorstore,
        )
        return jsonify({"answer": generated_answer})
    except Exception as e:
        rag_api.logger.exception("Failed in /v1/answer")
        return jsonify({"error": f"answer generation failed: {type(e).__name__}"}), 500


# ------------------------------------------------------------------------------
# 5. RUN THE FLASK APPLICATION
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    # Bind to `0.0.0.0` on port 7860 for container/Spaces compatibility, and
    # keep `debug=False` by default so the reloader does not load models twice.
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "7860"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() in ("1", "true", "yes")
    rag_api.run(host=host, port=port, debug=debug)
