
from pathlib import Path


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"
IMAGES_DIR = STATIC_DIR / "images"
IMAGES_METADATA = DATA_DIR / "images.json"


# Ollama configuration
OLLAMA_BASE_URL = "http://localhost:11434"

GEN_MODEL = "llama3.2:3b"
EMBED_MODEL = "mxbai-embed-large"

EMBED_DIM = 1024

QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
)

OLLAMA_TIMEOUT = 120.0


# Text chunking configuration
CHUNK_WORDS = 140
CHUNK_OVERLAP = 30


# Retrieval configuration
TOP_K = 4
MIN_SIM = 0.55


# Image retrieval configuration
IMG_MIN_SIM = 0.6983


# Upload and processing limits
MAX_PDF_MB = 20
MAX_PDF_BYTES = MAX_PDF_MB * 1024 * 1024

EMBED_BATCH_SIZE = 16
