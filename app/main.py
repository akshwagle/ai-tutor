"""FastAPI API and frontend entry point."""
import hashlib
import logging
from pathlib import Path
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from . import config as C, extract, chunker, llm, store, rag, images

log = logging.getLogger(__name__)
app = FastAPI(title="AI Tutor", version="1.0")
app.mount("/static", StaticFiles(directory=C.STATIC_DIR), name="static")


@app.exception_handler(llm.ModelError)
async def model_error(request, exc):
    log.warning("Ollama error: %s", exc)
    return JSONResponse(status_code=503, content={"detail": "Ollama is unavailable or returned an invalid response. Check that it is running and the two models are installed."})


@app.exception_handler(store.StoreError)
async def store_error(request, exc):
    return JSONResponse(status_code=409, content={"detail": str(exc)})


@app.get("/")
def home():
    return FileResponse(C.STATIC_DIR / "index.html")


def _is_sound(data):
    # Only attach this topic-specific catalog to the exact supplied chapter.
    sample = C.DATA_DIR / "Sound.pdf"
    return sample.is_file() and hashlib.sha256(data).digest() == hashlib.sha256(sample.read_bytes()).digest()


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    # Sync route: FastAPI runs blocking file/PDF/HTTP work in a thread pool.
    try:
        name = Path(file.filename or "").name
        if not name.lower().endswith(".pdf"):
            raise HTTPException(400, "Only .pdf files are accepted.")
        data = file.file.read(C.MAX_PDF_BYTES + 1)
        if len(data) > C.MAX_PDF_BYTES:
            raise HTTPException(413, f"PDF exceeds {C.MAX_PDF_MB} MB.")
        if not data.startswith(b"%PDF-"):
            raise HTTPException(400, "File is not a real PDF.")
    finally:
        file.file.close()

    try:
        pages = extract.extract_pages(data)
    except extract.InvalidPDF as exc:
        raise HTTPException(400, str(exc)) from exc
    except extract.NoText as exc:
        raise HTTPException(422, str(exc)) from exc
    chunks = chunker.chunk_pages(pages)
    if not chunks:
        raise HTTPException(422, "No usable text found.")
    vectors = llm.embed([c["text"] for c in chunks])
    topic_id = uuid.uuid4().hex[:12]
    sound = _is_sound(data)
    store.save(topic_id, chunks, vectors, source_name=name,
               page_count=len(pages), has_sound_images=sound)
    return {"topicId": topic_id, "pages": len(pages), "chunks": len(chunks),
            "hasImages": sound, "filename": name}


class ChatIn(BaseModel):
    topicId: str
    question: str = Field(min_length=2, max_length=500)

    @field_validator("question", mode="before")
    @classmethod
    def trim_question(cls, value):
        return value.strip() if isinstance(value, str) else value


def get_topic(topic_id):
    try:
        topic = store.load(topic_id)
    except ValueError as exc:
        raise HTTPException(400, "Invalid topicId.") from exc
    if topic is None:
        raise HTTPException(404, "Unknown topicId. Upload a PDF first.")
    return topic


@app.post("/chat")
def chat(body: ChatIn):
    chunks, vectors, meta = get_topic(body.topicId)
    result = rag.answer(body.question, chunks, vectors)
    image = None
    if result["grounded"] and meta["has_sound_images"]:
        items, iv = images.get_index()
        image = images.pick_image(body.question, result["answer"], items, iv)
    return {
        "answer": result["answer"],
        "grounded": result["grounded"],
        "sources": result["sources"],
        "image": image,
        "debug": {"top_score": round(result["top_score"], 4),
                  "reason": result["reason"],
                  "retrieved": [{"chunk": h["id"], "pages": h["pages"],
                                 "score": round(h["score"], 4)} for h in result["hits"]]},
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    _, _, meta = get_topic(topic_id)
    return [images.with_url(item) for item in images.load_images()] if meta["has_sound_images"] else []
