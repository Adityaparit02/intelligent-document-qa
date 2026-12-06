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


# --------------------------------------------------------------------------------------------
# Saving and loading the index
# --------------------------------------------------------------------------------------------
def _built_index():
    index = rag.DocumentIndex(FakeEmbedder())
    index.AddChunks([
        rag.Chunk("Marvellous Infosystems teaches Python and Java", "company.pdf", 1),
        rag.Chunk("The refund policy allows a full refund within 30 days", "company.pdf", 2),
    ])
    return index


def test_save_and_load_index_round_trip(tmp_path):
    folder = str(tmp_path / "saved")
    rag.SaveIndex(_built_index(), folder)

    loaded = rag.LoadIndex(folder, FakeEmbedder())
    assert len(loaded.chunks) == 2
    assert loaded.Documents() == {"company.pdf": 2}

    chunk, score = loaded.Search("what is the refund policy", TopK=1)[0]
    assert chunk.page == 2 and score > 0


def test_save_index_refuses_empty_index(tmp_path):
    with pytest.raises(ValueError):
        rag.SaveIndex(rag.DocumentIndex(FakeEmbedder()), str(tmp_path / "empty"))


def test_load_index_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        rag.LoadIndex(str(tmp_path / "nothing"), FakeEmbedder())


def test_load_index_detects_damaged_pair(tmp_path):
    import json
    folder = str(tmp_path / "saved")
    rag.SaveIndex(_built_index(), folder)

    # drop one chunk but keep both vectors
    path = os.path.join(folder, "chunks.json")
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data[:1], handle)

    with pytest.raises(ValueError):
        rag.LoadIndex(folder, FakeEmbedder())


# --------------------------------------------------------------------------------------------
# Streaming answers
# --------------------------------------------------------------------------------------------
def test_answer_stream_yields_pieces_and_sources(monkeypatch):
    monkeypatch.setattr(rag, "AskLLMStream", lambda prompt, model=None: iter(["Refunds ", "take 30 days."]))

    stream, results = rag.AnswerQuestionStream(_built_index(), "refund policy", TopK=2)
    assert "".join(stream) == "Refunds take 30 days."
    assert results and results[0][0].page == 2


def test_answer_stream_without_matches_refuses(monkeypatch):
    monkeypatch.setattr(rag, "AskLLMStream", lambda *a, **k: iter(["should not be called"]))

    stream, results = rag.AnswerQuestionStream(_built_index(), "quantum basket weaving",
                                               TopK=2, MinScore=0.99)
    assert "".join(stream) == "Information not available in the uploaded documents."
    assert results == []


# --------------------------------------------------------------------------------------------
# Follow-up questions
# --------------------------------------------------------------------------------------------
def test_condense_without_history_returns_question_unchanged():
    assert rag.CondenseQuestion([], "and on page 3?") == "and on page 3?"


def test_condense_rewrites_follow_up(monkeypatch):
    monkeypatch.setattr(rag, "AskLLM",
                        lambda prompt, model=None: "What does page 3 say about the refund policy?")
    history = [{"role": "user", "content": "What is the refund policy?"},
               {"role": "assistant", "content": "Full refund within 30 days."}]
    assert rag.CondenseQuestion(history, "and on page 3?") == \
        "What does page 3 say about the refund policy?"


def test_condense_strips_quotes_and_extra_lines(monkeypatch):
    monkeypatch.setattr(rag, "AskLLM",
                        lambda prompt, model=None: '"What is the refund window?"\nExplanation: ...')
    history = [{"role": "user", "content": "refunds?"}]
    assert rag.CondenseQuestion(history, "how long?") == "What is the refund window?"


def test_condense_falls_back_when_llm_fails(monkeypatch):
    def boom(prompt, model=None):
        raise RuntimeError("Ollama is not running.")
    monkeypatch.setattr(rag, "AskLLM", boom)

    history = [{"role": "user", "content": "refunds?"}]
    assert rag.CondenseQuestion(history, "how long?") == "how long?"


def test_condense_uses_only_recent_turns(monkeypatch):
    seen = {}

    def capture(prompt, model=None):
        seen["prompt"] = prompt
        return "standalone question"
    monkeypatch.setattr(rag, "AskLLM", capture)

    history = [{"role": "user", "content": "very old turn %d" % i} for i in range(20)]
    rag.CondenseQuestion(history, "and now?", MaxTurns=4)
    assert seen["prompt"].count("very old turn") == 4
