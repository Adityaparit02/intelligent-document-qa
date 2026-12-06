# Intelligent Document Q&A — RAG with FAISS, Sentence Transformers & Llama 3

Upload your PDFs and ask questions about them in a simple chat GUI. Answers come **only from your documents**, each with the file name and page it was taken from. Everything runs locally through Ollama, so your documents never leave your computer and no paid API is needed.

## How it works
```
PDF upload ─► pypdf (text per page) ─► overlapping chunks (with page numbers)
           ─► Sentence Transformers (all-MiniLM-L6-v2) embeddings ─► FAISS index
Question   ─► embedding ─► FAISS top-k cosine search ─► prompt with sources ─► Llama 3 (Ollama) ─► answer + sources
```

| File | Purpose |
|---|---|
| `app.py` | Streamlit GUI: upload several PDFs, process them, chat, see the sources behind every answer |
| `rag_engine.py` | All RAG logic: PDF reading, chunking, embeddings, FAISS index, retrieval, prompt, Ollama call |
| `ask_cli.py` | The same pipeline from the terminal: `python ask_cli.py file.pdf` |
| `tests/` | 19 offline tests (fake embedder and fake LLM, so no downloads are needed) |

## Features
- Upload **multiple PDFs** at once; already-processed files are skipped
- Chunk size, overlap, number of retrieved chunks and the Ollama model are adjustable in **Settings**
- Every answer shows its **sources** (file, page, similarity score, text)
- Says *"Information not available in the uploaded documents"* instead of guessing when nothing relevant is found
- Clear messages when Ollama is not running or the model is not installed, and a warning for scanned (image-only) PDFs
- **Answers stream in** as the model writes them, instead of appearing all at once
- **Save / load the knowledge base** — embeddings are kept on disk, so the same PDFs do not have to be processed again next run
- **Follow-up questions work** — "and on page 3?" is rewritten into a standalone question before searching, so retrieval still finds the right pages

## Setup
```bash
# 1. Install Ollama from https://ollama.com and pull a model
ollama pull llama3.2:1b          # small and fast; llama3 also works

# 2. Install Python packages
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Start the app (opens in your browser)
streamlit run app.py
```
The embedding model (about 90 MB) downloads automatically the first time.

## Run the tests
```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Tech stack
Python · Streamlit · pypdf · Sentence Transformers · FAISS · Ollama (Llama 3) · NumPy · pytest

## Author

**Aditya Namdeo Parit** · B.Tech CSE (Hons. AI & ML), KIT's College of Engineering, Kolhapur  
GitHub: [Adityaparit02](https://github.com/Adityaparit02) · LinkedIn: [aditya-parit-3702a4232](https://www.linkedin.com/in/aditya-parit-3702a4232)
