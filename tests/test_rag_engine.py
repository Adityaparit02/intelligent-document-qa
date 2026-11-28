"""Tests for rag_engine. They use a tiny fake embedder and fake LLM, so they run offline
without downloading any model:  python -m pytest -q"""
import os
import sys
import hashlib

import numpy as np
import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rag_engine as rag


class FakeEmbedder:
    """Bag-of-words hashing embedder: texts sharing words get similar vectors."""
    def encode(self, texts, show_progress_bar=False):
        out = np.zeros((len(texts), 256), dtype="float32")
        for i, t in enumerate(texts):
            for w in t.lower().split():
                w = w.strip(".,?!:;")
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
        return out


@pytest.fixture
def sample_pdf(tmp_path):
    path = tmp_path / "company.pdf"
    c = canvas.Canvas(str(path), pagesize=A4)
    c.drawString(72, 800, "Marvellous Infosystems was founded in Pune and teaches Python and Java.")
    c.showPage()
    c.drawString(72, 800, "The refund policy allows a full refund within 30 days of purchase.")
    c.showPage()
    c.save()
    return str(path)


def test_extract_pages_keeps_page_numbers(sample_pdf):
    pages = rag.ExtractPages(sample_pdf)
    assert [p for p, _ in pages] == [1, 2]
    assert "refund" in pages[1][1]


def test_chunks_overlap_and_cover_all_words():
    words = ["w%d" % i for i in range(500)]
    chunks = rag.SplitIntoChunks([(1, " ".join(words))], "a.pdf", ChunkSize=200, Overlap=40)
    assert len(chunks) == 3
    assert chunks[0].text.split()[-40:] == chunks[1].text.split()[:40]
    covered = set(w for c in chunks for w in c.text.split())
    assert covered == set(words)
    assert all(c.page == 1 and c.source == "a.pdf" for c in chunks)


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValueError):
        rag.SplitIntoChunks([(1, "a b c")], "a.pdf", ChunkSize=50, Overlap=50)


def test_search_finds_right_page(sample_pdf):
    index = rag.DocumentIndex(FakeEmbedder())
    index.AddChunks(rag.SplitIntoChunks(rag.ExtractPages(sample_pdf), "company.pdf"))
    best_chunk, score = index.Search("What is the refund policy?", TopK=1)[0]
    assert best_chunk.page == 2 and score > 0
    assert index.Documents() == {"company.pdf": 2}


def test_prompt_contains_context_and_question():
    results = [(rag.Chunk("Refunds within 30 days.", "policy.pdf", 3), 0.9)]
    prompt = rag.BuildPrompt("How long for refunds?", results)
    assert "Refunds within 30 days." in prompt
    assert "How long for refunds?" in prompt
    assert "[policy.pdf, page 3]" in prompt
    assert "{context}" not in prompt and "{question}" not in prompt


def test_answer_uses_llm_with_sources(sample_pdf, monkeypatch):
    index = rag.DocumentIndex(FakeEmbedder())
    index.AddChunks(rag.SplitIntoChunks(rag.ExtractPages(sample_pdf), "company.pdf"))
    seen = {}
    monkeypatch.setattr(rag, "AskLLM", lambda prompt, model: seen.setdefault("p", prompt) and "Full refund within 30 days [company.pdf, page 2]")
    answer, sources = rag.AnswerQuestion(index, "refund policy days", TopK=2)
    assert "30 days" in answer
    assert sources and sources[0][0].page == 2
    assert "refund policy allows" in seen["p"]


def test_no_relevant_chunks_returns_not_available(monkeypatch):
    index = rag.DocumentIndex(FakeEmbedder())
    index.AddChunks([rag.Chunk("alpha beta gamma", "x.pdf", 1)])
    monkeypatch.setattr(rag, "AskLLM", lambda *a: pytest.fail("LLM must not be called"))
    answer, sources = rag.AnswerQuestion(index, "zebra quantum", MinScore=0.2)
    assert "not available" in answer.lower() and sources == []


def test_empty_index_search():
    assert rag.DocumentIndex(FakeEmbedder()).Search("anything") == []
