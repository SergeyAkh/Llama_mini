from rag.pdf_loader import _join_hyphenated, _lines_to_paragraphs, _repeated_edge_lines, _drop_edge_lines

def test_hyphen():
    assert _join_hyphenated("retrie-\nval works") == "retrieval works"

def test_paragraphs():
    text = ("The model reads the passages and answers the\n"
            "question from them. It was trained on SQuAD.\n"
            "Short title\n"
            "Next paragraph starts here and goes on for a while\n"
            "until it ends.")
    paras = _lines_to_paragraphs(text).split("\n\n")
    assert paras[0].startswith("The model reads") and "answers the question" in paras[0]

def test_header_footer():
    pages = [f"My Report\nbody text {i}\nPage {i}" for i in range(1, 6)]
    repeated = _repeated_edge_lines(pages)
    assert _drop_edge_lines(pages[2], repeated).strip() == "body text 3"

def test_bullets_split():
    text = "• First point about data analysis and modeling.\n• Second point about Python and SQL."
    assert len(_lines_to_paragraphs(text).split("\n\n")) == 2

from srs.training.help_func import get_tokenizer
from rag.pipeline import build_pdf_retriever

tok = get_tokenizer()
questions = ["Which company is he an analyst at?",
             "What experience does he have?",
             "Which languages does he speak?",
             "Does he know Power BI?"]

for kind in ("bm25", "dense", "hybrid"):
    r = build_pdf_retriever(["CV_Sergei_Akhmadulin.pdf"], tok, kind=kind)
    print(f"\n===== {kind}")
    for q in questions:
        print(f"\nQ: {q}")
        for chunk, score in r.search(q, k=3):
            print(f"  {score:.3f}  {chunk.chunk_id}  {chunk.text[:70]!r}")