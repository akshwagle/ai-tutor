"""Semantic image ranking for the six supplied Sound diagrams."""
import json
import re
from threading import Lock
from urllib.parse import quote

import numpy as np
from . import config as C, llm

_lock = Lock()
_cached_index = None


def load_images():
    items = json.loads(C.IMAGES_METADATA.read_text(encoding="utf-8"))
    if len(items) != 6 or len({i["id"] for i in items}) != len(items):
        raise ValueError("Expected six diagrams with distinct IDs.")
    for item in items:
        name = item["filename"]
        if "/" in name or "\\" in name or not (C.IMAGES_DIR / name).is_file():
            raise ValueError(f"Missing or invalid image file: {name}")
    return items


def image_text(item):
    return f"{item['title']}. {', '.join(item['keywords'])}. {item['description']}"


def build_image_index(items):
    return llm.embed([image_text(i) for i in items])


def get_index():
    """Build lazily and cache; metadata or model edits require server restart."""
    global _cached_index
    with _lock:
        if _cached_index is None:
            items = load_images()
            _cached_index = items, build_image_index(items)
        return _cached_index


def with_url(item):
    return {**item, "url": "/static/images/" + quote(item["filename"])}


def rank_images(question, answer, items, vectors):
    if not items:
        return []
    qv, av = llm.embed([question, answer[:500]], query=True)
    question_scores = np.sum(vectors * qv, axis=1, dtype=np.float64)
    answer_scores = np.sum(vectors * av, axis=1, dtype=np.float64)

    scores = 0.6 * question_scores + 0.4 * answer_scores
    combined = question + " " + answer
    for j, item in enumerate(items):
        matches = sum(bool(re.search(r"\b" + re.escape(k) + r"\b", combined, re.I))
                      for k in item["keywords"])
        scores[j] += min(0.06, 0.03 * matches)
    return sorted(
        [{**with_url(item), "score": float(scores[j])} for j, item in enumerate(items)],
        key=lambda i: -i["score"],
    )


def pick_image(question, answer, items, vectors, grounded=True, min_sim=None):
    if not grounded:
        return None
    threshold = C.IMG_MIN_SIM if min_sim is None else min_sim
    ranked = rank_images(question, answer, items, vectors)
    if not ranked or ranked[0]["score"] < threshold:
        return None
    return {**ranked[0], "score": round(ranked[0]["score"], 4)}
