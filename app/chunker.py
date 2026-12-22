"""Sentence-aware chunks with bounded size, overlap and source pages."""
import re
from . import config as C

HEADING = re.compile(r"^\d{1,2}\.\d+(?:\.\d+)*\s+[A-Za-z].{2,100}$")
SENTENCES = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")


def chunk_pages(pages, target_words=None, overlap_words=None):
    target = C.CHUNK_WORDS if target_words is None else target_words
    overlap = C.CHUNK_OVERLAP if overlap_words is None else overlap_words
    if not 0 <= overlap < target:
        raise ValueError("Require 0 <= overlap < target")

    chunks = []
    section = "Introduction"
    buffer = []  # Each element: (word, original PDF page number)
    new_words = 0

    def flush(keep_overlap):
        nonlocal buffer, new_words
        if buffer and new_words:
            chunks.append({
                "id": f"c{len(chunks):03d}",
                "text": " ".join(w for w, _ in buffer),
                "pages": sorted({p for _, p in buffer}),
                "section": section,
            })
        buffer = buffer[-overlap:] if keep_overlap and overlap else []
        new_words = 0

    def add_sentence(sentence, page):
        nonlocal buffer, new_words
        words = sentence.split()
        # Prefer whole sentences; hard-split a single very long sentence.
        while words:
            if new_words and len(buffer) + len(words) > target:
                flush(True)
            room = target - len(buffer)
            if not room:
                flush(True)
                room = target - len(buffer)
            part, words = words[:room], words[room:]
            buffer.extend((w, page) for w in part)
            new_words += len(part)
            if len(buffer) >= target:
                flush(True)

    for page in pages:
        paragraph = []

        def add_paragraph():
            if paragraph:
                for sentence in SENTENCES.split(" ".join(paragraph)):
                    add_sentence(sentence, page["page"])
                paragraph.clear()

        for raw in page["text"].splitlines():
            line = raw.strip()
            if HEADING.fullmatch(line):
                add_paragraph()
                flush(False)
                section = line
                add_sentence(line, page["page"])
            elif not line:
                add_paragraph()
            else:
                paragraph.append(line)
        add_paragraph()

    flush(False)
    return chunks
