"""Data ingestion module: parses resumes and stores chunks in ChromaDB."""

import os
import tempfile
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

_ROOT = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(_ROOT, "db")

SECTION_SEPARATORS = [
    "\n\n\n",   # Major section breaks
    "\n\n",     # Paragraph breaks
    "\n",       # Line breaks
    ". ",       # Sentence breaks
]


def get_embedding_model():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def load_resume_text(uploaded_file) -> str:
    """Extract text from an uploaded PDF or plain text file."""
    suffix = Path(uploaded_file.name).suffix.lower()

    if suffix == ".pdf":
        # Write to a real temp file (not inside DB_DIR)
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name
        try:
            loader = PyPDFLoader(tmp_path)
            pages = loader.load()
            return "\n\n".join(page.page_content for page in pages)
        finally:
            os.unlink(tmp_path)

    # Plain text / markdown
    return uploaded_file.getvalue().decode("utf-8")


def chunk_resume(text: str) -> list[str]:
    """Split resume text into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        separators=SECTION_SEPARATORS,
        chunk_size=500,
        chunk_overlap=80,
    )
    docs = splitter.create_documents([text])
    return [doc.page_content for doc in docs]


def store_in_chroma(chunks: list[str]) -> Chroma:
    """Store chunks in a local ChromaDB collection, replacing any prior data."""
    import shutil
    import chromadb
    from chromadb.api.shared_system_client import SharedSystemClient

    embeddings = get_embedding_model()

    # Remove the old DB directory entirely to get a clean slate.
    if os.path.exists(DB_DIR):
        shutil.rmtree(DB_DIR)
    os.makedirs(DB_DIR, exist_ok=True)

    # Clear ChromaDB's class-level singleton cache so PersistentClient
    # creates a fresh System instead of reusing stale SQLite handles.
    SharedSystemClient.clear_system_cache()

    client = chromadb.PersistentClient(path=DB_DIR)

    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        client=client,
        collection_name="master_resume",
    )
    return vectorstore


def load_chroma() -> Chroma | None:
    """Load an existing ChromaDB collection, or None if it doesn't exist."""
    import chromadb

    if not os.path.exists(DB_DIR):
        return None
    embeddings = get_embedding_model()
    try:
        client = chromadb.PersistentClient(path=DB_DIR)
        vs = Chroma(
            client=client,
            embedding_function=embeddings,
            collection_name="master_resume",
        )
        # Verify the collection has data
        if vs._collection.count() == 0:
            return None
        return vs
    except Exception:
        return None


def ingest_resume(uploaded_file) -> tuple[Chroma, str, int]:
    """Full pipeline: parse → chunk → store. Returns (vectorstore, raw_text, chunk_count)."""
    text = load_resume_text(uploaded_file)
    chunks = chunk_resume(text)
    vectorstore = store_in_chroma(chunks)
    return vectorstore, text, len(chunks)
