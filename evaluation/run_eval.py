"""Command-line evaluation: python -m evaluation.run_eval [--answers]"""
import sys
from pathlib import Path

from dotenv import load_dotenv

from modules.embeddings import Embedder
from modules.evaluator import evaluate, load_questions
from modules.llm import generate_answer
from modules.retriever import Retriever

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

pdf = ROOT / "data" / "sample_syllabus.pdf"
retriever = Retriever([(pdf.name, pdf.read_bytes())], Embedder())
summary, rows = evaluate(
    retriever,
    load_questions(ROOT / "evaluation" / "questions.json"),
    k=1,  # the sample has few chunks, so k=1 is the informative setting
    answer_fn=generate_answer if "--answers" in sys.argv else None,
)
for row in rows:
    print(f"hit={row['hit']}  rr={row['reciprocal_rank']:.2f}  {row['question']}")
print({name: round(value, 3) for name, value in summary.items()})
