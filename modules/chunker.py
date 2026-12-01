"""Split page text into overlapping word chunks."""


def chunk_pages(pages: list[dict], size: int = 120, overlap: int = 30) -> list[dict]:
    """Chunk each page separately so every chunk keeps an exact page citation."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Need size > 0 and 0 <= overlap < size")
    chunks = []
    for page in pages:
        words = page["text"].split()
        for start in range(0, len(words), size - overlap):
            chunks.append({
                "source": page["source"],
                "page": page["page"],
                "text": " ".join(words[start:start + size]),
            })
            if start + size >= len(words):
                break
    return chunks
