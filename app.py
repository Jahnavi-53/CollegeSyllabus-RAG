"""Streamlit interface. Run with: streamlit run app.py"""
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from modules.embeddings import Embedder
from modules.evaluator import evaluate, load_questions
from modules.llm import LLMError, generate_answer, has_api_key
from modules.retriever import Retriever

ROOT = Path(__file__).parent
SAMPLE = ROOT / "data" / "sample_syllabus.pdf"
QUESTIONS = ROOT / "evaluation" / "questions.json"

load_dotenv(ROOT / ".env")
st.set_page_config(page_title="CollegeSyllabus-RAG", page_icon="📘")


@st.cache_resource(show_spinner="Loading the embedding model...")
def get_embedder():
    return Embedder()


@st.cache_resource(show_spinner="Indexing PDFs...", max_entries=5)
def get_retriever(files: tuple):
    return Retriever(list(files), get_embedder())


st.title("📘 CollegeSyllabus-RAG")
st.caption("Ask questions about your syllabus. Answers come with page references.")

uploads = st.sidebar.file_uploader("Syllabus PDFs", type="pdf", accept_multiple_files=True)
top_k = st.sidebar.slider("Passages to retrieve", 1, 8, 4)

if uploads:
    files = tuple((f.name, f.getvalue()) for f in uploads)
else:
    st.sidebar.info("Using the sample syllabus. Upload PDFs to use your own.")
    files = ((SAMPLE.name, SAMPLE.read_bytes()),)

try:
    retriever = get_retriever(files)
except Exception as error:  # bad PDF or model download failure
    st.error(f"Could not build the index: {error}")
    st.stop()

ask_tab, eval_tab = st.tabs(["Ask", "Evaluate"])

with ask_tab:
    with st.form("ask"):
        question = st.text_input("Your question", placeholder="What are the units in Machine Learning?")
        submitted = st.form_submit_button("Ask")
    if submitted and question.strip():
        passages = retriever.retrieve(question.strip(), top_k)
        if has_api_key():
            try:
                with st.spinner("Writing the answer..."):
                    st.markdown(generate_answer(question.strip(), passages))
            except LLMError as error:
                st.error(str(error))
        else:
            st.warning("No GROQ_API_KEY found, so only the matching passages are shown.")
        st.subheader("Sources")
        for p in passages:
            with st.expander(f"{p['source']}, page {p['page']} (score {p['score']:.2f})"):
                st.text(p["text"])

with eval_tab:
    st.write("Runs the test questions in `evaluation/questions.json`, "
             "which are written for the **sample syllabus**.")
    k = st.slider("k", 1, 8, 1)
    score_answers = st.checkbox("Also score LLM answers", disabled=not has_api_key())
    if st.button("Run evaluation"):
        try:
            with st.spinner("Evaluating..."):
                sample = get_retriever(((SAMPLE.name, SAMPLE.read_bytes()),))
                summary, rows = evaluate(
                    sample, load_questions(QUESTIONS), k,
                    generate_answer if score_answers else None,
                )
        except LLMError as error:
            st.error(str(error))
        else:
            for column, (name, value) in zip(st.columns(len(summary)), summary.items()):
                column.metric(name, f"{value:.2f}")
            st.dataframe(rows)
