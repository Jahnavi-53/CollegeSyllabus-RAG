# CollegeSyllabus-RAG

Answers student questions from syllabus PDFs, with page references.

PDF (PyMuPDF) -> chunks -> embeddings (all-MiniLM-L6-v2) -> FAISS -> LLM (Groq)

## Setup (Windows, PowerShell)

    python -m venv venv
    venv\Scripts\python -m pip install -r requirements.txt
    copy .env.example .env      # then paste your Groq key into .env
    venv\Scripts\python -m streamlit run app.py

The first run downloads the embedding model, so it needs internet.
Without a key the app still shows the matching passages.

## Evaluation

    venv\Scripts\python -m evaluation.run_eval             # retrieval only
    venv\Scripts\python -m evaluation.run_eval --answers   # also score answers

- Hit rate@k: share of questions whose expected page is in the top k
- MRR: how high the first correct page ranks (within the top k)
- Keyword coverage and answer similarity: compare answers with references

The sample syllabus is fictional and only 3 pages, so use k=1 and do not
quote its scores as real-world accuracy. Add your own PDF and questions.

## Limitations

Scanned PDFs need OCR. Tables may lose their layout. The index is rebuilt
when the app restarts.
