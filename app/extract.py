"""Extract text in approximate reading order while preserving page numbers."""
import re
import pymupdf

NOISE = re.compile(r"^(?:Reprint\s+\d{4}[–-]\d{2,4}|SCIENCE|SOUND|OUND|\d{1,3})$", re.I)


class InvalidPDF(ValueError):
    pass


class NoText(ValueError):
    pass


def _ordered_blocks(page):
    blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
    mid = (page.rect.x0 + page.rect.x1) / 2
    # Detect two real columns before reordering. A single-column page
    # should still be read top-to-bottom.
    left = any(b[0] < mid - 15 and b[2] <= mid + 18 for b in blocks)
    right = any(b[0] >= mid - 18 for b in blocks)
    if not (left and right):
        return sorted(blocks, key=lambda b: (round(b[1]), b[0]))

    # Full-width headings/paragraphs divide the page into vertical bands.
    full = sorted([b for b in blocks if b[0] < mid - 35 and b[2] > mid + 35],
                  key=lambda b: b[1])
    narrow = [b for b in blocks if b not in full]
    ordered = []

    def column_order(items):
        return sorted(items, key=lambda b: (b[0] >= mid - 18, round(b[1]), b[0]))

    for wide in full:
        above = [b for b in narrow if b[1] < wide[1]]
        ordered.extend(column_order(above))
        narrow = [b for b in narrow if b not in above]
        ordered.append(wide)
    ordered.extend(column_order(narrow))
    return ordered


def _clean(blocks):
    output = []
    previous = None
    for block in blocks:
        lines = []
        for raw in block[4].splitlines():
            line = " ".join(raw.split())
            if not line or NOISE.fullmatch(line) or line.casefold() == previous:
                continue
            lines.append(line)
            previous = line.casefold()
        if lines:
            output.append("\n".join(lines))
    return "\n\n".join(output)


def extract_pages(source):
    """Accept a filesystem path or PDF bytes; return [{page, text}, ...]."""
    try:
        doc = pymupdf.open(stream=source, filetype="pdf") if isinstance(source, bytes) else pymupdf.open(str(source))
    except (RuntimeError, ValueError, OSError) as exc:
        raise InvalidPDF("Could not open a valid PDF.") from exc

    with doc:
        if not doc.is_pdf or doc.page_count == 0:
            raise InvalidPDF("Not a readable PDF.")
        if doc.needs_pass:
            raise InvalidPDF("Password-protected PDFs are not supported.")
        try:
            pages = [{"page": i, "text": _clean(_ordered_blocks(p))}
                     for i, p in enumerate(doc, start=1)]
        except (RuntimeError, ValueError) as exc:
            raise InvalidPDF("Could not read this PDF.") from exc

    # Preserve empty page entries so the page count is the true PDF count.
    if not any(p["text"].strip() for p in pages):
        raise NoText("No extractable text found. Scanned PDFs require OCR, which is not supported.")
    return pages
