"""Local NumPy + JSON topic storage; no pickle and no external database."""
import json
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np

from . import config as C

ID_PATTERN = re.compile(r"[a-f0-9]{12}")
INDEX_VERSION = 1


class StoreError(RuntimeError):
    pass


def topic_dir(topic_id):
    if not isinstance(topic_id, str) or not ID_PATTERN.fullmatch(topic_id):
        raise ValueError("Invalid topicId")
    return Path(C.DATA_DIR) / topic_id


def _validate(chunks, vectors):
    if not chunks or vectors.shape != (len(chunks), C.EMBED_DIM):
        raise StoreError("Index shape mismatch; upload the PDF again.")
    if not np.isfinite(vectors).all():
        raise StoreError("Invalid stored embeddings.")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise StoreError("Stored vectors are not normalized.")


def save(topic_id, chunks, vectors, *, source_name, page_count, has_sound_images):
    dest = topic_dir(topic_id)
    _validate(chunks, vectors)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise StoreError("Topic already exists.")
    tmp = Path(tempfile.mkdtemp(prefix=".index-", dir=dest.parent))
    try:
        (tmp / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
        np.save(tmp / "vectors.npy", vectors, allow_pickle=False)
        metadata = {
            "version": INDEX_VERSION,
            "embedding_model": C.EMBED_MODEL,
            "embedding_dim": C.EMBED_DIM,
            "query_prefix": C.QUERY_PREFIX,
            "source_name": source_name,
            "page_count": page_count,
            "has_sound_images": bool(has_sound_images),
        }
        (tmp / "meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        tmp.rename(dest)  # Publish only the fully written index.
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def load(topic_id):
    folder = topic_dir(topic_id)
    if not folder.exists():
        return None
    try:
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if (meta["version"], meta["embedding_model"], meta["embedding_dim"], meta["query_prefix"]) != (
            INDEX_VERSION, C.EMBED_MODEL, C.EMBED_DIM, C.QUERY_PREFIX
        ):
            raise StoreError("Embedding configuration changed. Upload the PDF again.")
        chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        vectors = np.load(folder / "vectors.npy", allow_pickle=False)
        _validate(chunks, vectors)
        return chunks, vectors, meta
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise StoreError("Could not read topic index; upload the PDF again.") from exc
