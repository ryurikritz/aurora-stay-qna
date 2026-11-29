"""
RAG helpers used by the Flask API:
  - Loads the Hugging Face embedding model and pre-built FAISS index once at
    module import time so per-request inference stays fast.
  - Retrieves top-k policy chunks (content + metadata) for a guest query.
  - Generates grounded answers strictly from retrieved policy chunks using
    AuroraStay's 12 policy rules.
"""

from functools import lru_cache
import os
from typing import List, Tuple

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

# ------------------------------------------------------------------------------
# 1. RUNTIME CONFIGURATION (ENVIRONMENT-DRIVEN WITH SAFE DEFAULTS)
# ------------------------------------------------------------------------------
# Anchor relative paths to this file's directory so launching Flask from the
# project root or from `backend_files/` resolves `rag_vectorstore` reliably.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "HarishMaths/Hotel-Policy-Embedding")

_raw_index_dir = os.getenv("INDEX_DIR", "rag_vectorstore")
INDEX_DIR = (
    _raw_index_dir
    if os.path.isabs(_raw_index_dir)
    else os.path.join(BASE_DIR, _raw_index_dir)
)

# ------------------------------------------------------------------------------
# 2. ONE-TIME EMBEDDING & FAISS VECTORSTORE INITIALIZATION AT STARTUP
# ------------------------------------------------------------------------------
# Fail fast with a clear diagnostic if the serialized FAISS directory is absent.
if not os.path.isdir(INDEX_DIR):
    raise FileNotFoundError(
        f"FAISS index directory not found at '{INDEX_DIR}'. "
        "Ensure `rag_vectorstore/` (`index.faiss` and `index.pkl`) is present."
    )

# Initialize embeddings and load the persisted FAISS index once at import time
# rather than per HTTP request.
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

# `allow_dangerous_deserialization=True` is required by modern LangChain to
# unpickle `index.pkl`; safe here because we load our own serialized artifact.
vectorstore = FAISS.load_local(
    INDEX_DIR,
    embeddings,
    allow_dangerous_deserialization=True,
)


@lru_cache(maxsize=8)
def _get_chat_model(
    model_name: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> ChatOpenAI:
    """
    Caches and reuses `ChatOpenAI` clients keyed by generation parameters so
    connection pools are shared across requests while still honoring per-request
    tuning overrides. Picks up API keys and base URLs from the environment.
    """
    return ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )


def retrieve(query: str, k: int = 3) -> List[str]:
    """
    Retrieves the top-k most similar policy chunks for `query` from FAISS and
    formats each result with both its text content and chunk metadata.

    Args:
        query (str): Guest policy question.
        k (int): Number of top-matching chunks to return (default: 3).

    Returns:
        list[str]: Formatted strings ordered from highest to lowest similarity.
    """
    docs = vectorstore.similarity_search(query, k=int(k))
    return [f"Content: {d.page_content}\nMetadata: {d.metadata}" for d in docs]


def generate(query: str, retrieved_chunks: List[str], model: ChatOpenAI) -> str:
    """
    Prompts the LLM to answer `query` strictly using `retrieved_chunks` and
    AuroraStay's grounding, abstention, and property-scoping rules.

    Args:
        query (str): Guest policy question.
        retrieved_chunks (list[str]): Formatted chunks returned by `retrieve()`.
        model (ChatOpenAI): Configured chat model client.

    Returns:
        str: Grounded answer string produced by the model.
    """
    # Format retrieved chunks explicitly so the prompt clearly separates the
    # guest question from the policy context block.
    context_text = (
        "\n\n---\n\n".join(retrieved_chunks)
        if retrieved_chunks
        else "(No policy chunks retrieved.)"
    )

    prompt = f"""
    You are an AI assistant helping AuroraStay hotel staff answer guest questions using the hotel's policy documents.

    User Query:
    {query}

    Retrieved Policy Information:
    {context_text}

    Rules:
    1. Use only information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge, assumptions, or information not present in the retrieved policy information.
    3. Include all relevant information needed to answer the query completely.
    4. Do not omit important conditions, exclusions, limitations, exceptions, deadlines, or fees.
    5. Focus only on information directly relevant to the user's query.
    6. Do not include unrelated information from the retrieved policy information.
    7. Answer the user's specific question directly and ensure the response addresses what was asked.
    8. Keep the answer concise, clear, and easy to understand.
    9. Do not invent fees, amounts, times, deadlines, limits, conditions, or exceptions.
    10. If the information is insufficient, say:
        "The available policy documents do not contain enough information to answer this question."
        If the retrieved information conflicts, clearly mention the conflict.
    11. Property-specific amounts and times apply only to the property named in the retrieved information. Never apply one property's value to another property.
    12. If the question is about a property that does not appear in the retrieved information, say that it cannot be confirmed from the policy documents and that the live property profile should be checked.

    Answer:
    """
    response = model.invoke(prompt)
    return str(getattr(response, "content", response) or "").strip()


def rag(
    query: str,
    k: int = 3,
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
) -> Tuple[str, List[str]]:
    """
    Executes the full retrieval-augmented generation flow (`retrieve` -> `generate`).

    Args:
        query (str): Guest policy question.
        k (int): Number of chunks to retrieve.
        temperature (float): Sampling temperature for generation.
        top_p (float): Nucleus sampling probability mass.
        max_tokens (int): Maximum completion tokens.

    Returns:
        tuple[str, list[str]]: `(answer, retrieved_chunks)` tuple for API callers.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return "Please provide a guest policy question.", []

    # Obtain a cached `ChatOpenAI` instance matching the requested decoding settings
    model = _get_chat_model(
        MODEL,
        float(temperature),
        float(top_p),
        int(max_tokens),
    )

    # Step 1: Retrieve top-k policy chunks with metadata
    chunks = retrieve(clean_query, k=int(k))

    # Step 2: Generate a grounded answer from those chunks alone
    answer = generate(clean_query, chunks, model)
    return answer, chunks

