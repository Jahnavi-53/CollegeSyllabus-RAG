"""Extract text from PDF files, page by page."""
import pymupdf


def load_pdf(data: bytes, source: str) -> list[dict]:
    """Return [{source, page, text}] for every page that contains text."""
    pages = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for number, page in enumerate(doc, start=1):
            text = page.get_text("text", sort=True).strip()
            if text:
                pages.append({"source": source, "page": number, "text": text})
    return pages
