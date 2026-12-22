"""Small Ollama client. Only queries receive the mxbai retrieval instruction."""
import httpx
import numpy as np

from . import config as C


class ModelError(RuntimeError):
    """Ollama was unavailable or returned an invalid response."""


def _post(endpoint, payload, timeout):
    try:
        response = httpx.post(
            C.OLLAMA_BASE_URL.rstrip("/") + endpoint,
            json=payload,
            timeout=timeout,
        )
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise ModelError(f"Ollama request failed: {exc}") from exc


def embed(texts, *, query=False):
    """Return an L2-normalized float32 matrix shaped (len(texts), EMBED_DIM)."""
    if not texts:
        return np.empty((0, C.EMBED_DIM), dtype=np.float32)

    parts = []
    for start in range(0, len(texts), C.EMBED_BATCH_SIZE):
        batch = texts[start:start + C.EMBED_BATCH_SIZE]
        inputs = [C.QUERY_PREFIX + t if query else t for t in batch]
        data = _post("/api/embed", {
            "model": C.EMBED_MODEL,
            "input": inputs,
            "truncate": True,
        }, C.OLLAMA_TIMEOUT)
        try:
            matrix = np.asarray(data["embeddings"], dtype=np.float32)
            if matrix.shape != (len(batch), C.EMBED_DIM):
                raise ValueError(f"Unexpected shape {matrix.shape}")
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            if not np.isfinite(matrix).all() or not np.isfinite(norms).all() or np.any(norms == 0):
                raise ValueError("Invalid or zero embeddings")
        except (KeyError, TypeError, ValueError) as exc:
            raise ModelError(f"Invalid embedding response: {exc}") from exc
        parts.append(matrix / norms)

    return np.vstack(parts)


def chat(system, user):
    """Ask the installed chat model to return one JSON object."""
    data = _post("/api/chat", {
        "model": C.GEN_MODEL,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.2, "num_ctx": 4096, "num_predict": 400},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }, max(180.0, C.OLLAMA_TIMEOUT))
    try:
        content = data["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Empty response")
        return content.strip()
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelError("Invalid generation response") from exc
