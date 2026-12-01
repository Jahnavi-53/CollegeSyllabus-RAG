"""Pipeline: PDF -> chunks -> embeddings -> FAISS -> top-k passages."""
from .chunker import chunk_pages
from .pdf_loader import load_pdf
from .vector_store import VectorStore


class Retriever:
    def __init__(self, files: list[tuple[str, bytes]], embedder):
        """files is a list of (file_name, pdf_bytes)."""
        pages = [p for name, data in files for p in load_pdf(data, name)]
        if not pages:
            raise ValueError("No text found. Scanned (image-only) PDFs need OCR first.")
        chunks = chunk_pages(pages)
        self.embedder = embedder
        self.store = VectorStore(chunks, embedder.encode([c["text"] for c in chunks]))

    def retrieve(self, question: str, k: int = 4) -> list[dict]:
        return self.store.search(self.embedder.encode([question])[0], k)
