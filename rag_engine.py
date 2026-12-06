###############################################################################################
#
#   File          : rag_engine.py
#   Project       : Intelligent Document Question Answering System (RAG)
#   Description   : All Retrieval-Augmented Generation logic, kept separate from the GUI:
#                   1) Read PDF files page by page                       (pypdf)
#                   2) Split text into overlapping chunks                 (keeps page numbers)
#                   3) Convert chunks into embeddings                     (Sentence Transformers)
#                   4) Store embeddings in a vector index                 (FAISS)
#                   5) Retrieve the most relevant chunks for a question  (cosine similarity)
#                   6) Ask a local LLM to answer only from that context   (Ollama - Llama 3)
#   Author        : Aditya Namdeo Parit
#   Date          : 28/11/26
#
###############################################################################################

import re
from dataclasses import dataclass, field

import numpy as np
import faiss
from pypdf import PdfReader

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_LLM_MODEL = "llama3.2:1b"

PROMPT_TEMPLATE = """You are a helpful assistant that answers questions about the user's documents.
Answer the question using ONLY the context given below.
Mention the source in brackets like [file name, page number] after the facts you use.
If the answer is not available in the context, reply exactly: "Information not available in the uploaded documents."

Context:
{context}

Question: {question}

Answer:"""


#----------------------------------------------------------------------------------------------
# Class Name    : Chunk
# Description   : One piece of text with the document name and page number it came from
#----------------------------------------------------------------------------------------------
@dataclass
class Chunk:
    text: str
    source: str
    page: int


######################## Step 1 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : ExtractPages
# Description   : Reads a PDF (path or uploaded file object) and returns the text of every
#                 page. Scanned PDFs (images only) have no text layer and return nothing.
# Input         : PDF file , display name
# Output        : List of (page number, text)
#----------------------------------------------------------------------------------------------
def ExtractPages(PdfFile, Name="document.pdf"):
    Reader = PdfReader(PdfFile)
    Pages = []

    for Number, Page in enumerate(Reader.pages, start=1):
        Text = Page.extract_text() or ""
        Text = re.sub(r"[ \t]+", " ", Text)             # remove repeated spaces
        Text = re.sub(r"\n{2,}", "\n", Text).strip()   # remove empty lines
        if Text:
            Pages.append((Number, Text))

    return Pages


######################## Step 2 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : SplitIntoChunks
# Description   : Splits page text into chunks of about ChunkSize words. Neighbouring chunks
#                 share Overlap words so that a sentence cut at the border is not lost.
# Input         : Pages , document name , chunk size , overlap
# Output        : List of Chunk objects
#----------------------------------------------------------------------------------------------
def SplitIntoChunks(Pages, Source, ChunkSize=200, Overlap=40):
    if Overlap >= ChunkSize:
        raise ValueError("Overlap must be smaller than ChunkSize")

    Chunks = []
    Step = ChunkSize - Overlap

    for PageNumber, Text in Pages:
        Words = Text.split()
        for Start in range(0, len(Words), Step):
            Piece = Words[Start:Start + ChunkSize]
            if len(Piece) < 15 and Start > 0:          # skip tiny leftover tails
                continue
            Chunks.append(Chunk(" ".join(Piece), Source, PageNumber))
            if Start + ChunkSize >= len(Words):
                break

    return Chunks


######################## Step 3 and 4 #########################################################
#----------------------------------------------------------------------------------------------
# Class Name    : DocumentIndex
# Description   : Holds the embedding model, the FAISS index and the chunks.
#                 Vectors are normalised, so inner product = cosine similarity.
#----------------------------------------------------------------------------------------------
@dataclass
class DocumentIndex:
    embedder: object
    chunks: list = field(default_factory=list)
    index: object = None

    #------------------------------------------------------------------------------------------
    # Function Name : Embed
    # Description   : Converts a list of texts into normalised float32 vectors
    #------------------------------------------------------------------------------------------
    def Embed(self, Texts):
        Vectors = np.asarray(self.embedder.encode(Texts, show_progress_bar=False), dtype="float32")
        faiss.normalize_L2(Vectors)
        return Vectors

    #------------------------------------------------------------------------------------------
    # Function Name : AddChunks
    # Description   : Embeds new chunks and adds them to the FAISS index
    #------------------------------------------------------------------------------------------
    def AddChunks(self, NewChunks):
        if not NewChunks:
            return 0
        Vectors = self.Embed([c.text for c in NewChunks])
        if self.index is None:
            self.index = faiss.IndexFlatIP(Vectors.shape[1])
        self.index.add(Vectors)
        self.chunks.extend(NewChunks)
        return len(NewChunks)

    #------------------------------------------------------------------------------------------
    # Function Name : Search
    # Description   : Returns the TopK chunks most similar to the question
    #------------------------------------------------------------------------------------------
    def Search(self, Question, TopK=4):
        if self.index is None or not self.chunks:
            return []
        Scores, Ids = self.index.search(self.Embed([Question]), min(TopK, len(self.chunks)))
        return [(self.chunks[i], float(s)) for s, i in zip(Scores[0], Ids[0]) if i != -1]

    #------------------------------------------------------------------------------------------
    # Function Name : Documents
    # Description   : Names of all documents in the index with their chunk counts
    #------------------------------------------------------------------------------------------
    def Documents(self):
        Counts = {}
        for c in self.chunks:
            Counts[c.source] = Counts.get(c.source, 0) + 1
        return Counts


#----------------------------------------------------------------------------------------------
# Function Name : LoadEmbedder
# Description   : Loads the Sentence Transformer model (downloaded once, then cached)
#----------------------------------------------------------------------------------------------
def LoadEmbedder(ModelName=DEFAULT_EMBEDDING_MODEL):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(ModelName)


######################## Step 5 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : BuildPrompt
# Description   : Joins the retrieved chunks into a context with source labels and fills
#                 the prompt template (f-string formatting, so values are really inserted)
#----------------------------------------------------------------------------------------------
def BuildPrompt(Question, Results):
    Context = "\n\n".join("[%s, page %d]\n%s" % (c.source, c.page, c.text) for c, _ in Results)
    return PROMPT_TEMPLATE.format(context=Context, question=Question)


######################## Step 6 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : AskLLM
# Description   : Sends the prompt to the local Ollama model and returns the answer text.
#                 Raises a clear error if Ollama is not running or the model is missing.
#----------------------------------------------------------------------------------------------
def AskLLM(Prompt, ModelName=DEFAULT_LLM_MODEL):
    try:
        from ollama import chat
        Response = chat(model=ModelName, messages=[{"role": "user", "content": Prompt}],
                        options={"temperature": 0.1})
        return Response.message.content.strip()
    except ConnectionError as Error:
        raise RuntimeError("Ollama is not running. Start the Ollama app and try again.") from Error
    except Exception as Error:
        if "not found" in str(Error).lower():
            raise RuntimeError("Model '%s' is not installed. Run:  ollama pull %s" % (ModelName, ModelName)) from Error
        raise RuntimeError("Ollama error: %s" % Error) from Error


#----------------------------------------------------------------------------------------------
# Function Name : AnswerQuestion
# Description   : Complete RAG flow - retrieve, build prompt, ask the LLM
# Output        : answer text , list of (chunk, score) used as sources
#----------------------------------------------------------------------------------------------
def AnswerQuestion(Index, Question, TopK=4, ModelName=DEFAULT_LLM_MODEL, MinScore=0.2):
    Results = [r for r in Index.Search(Question, TopK) if r[1] >= MinScore]
    if not Results:
        return "Information not available in the uploaded documents.", []
    return AskLLM(BuildPrompt(Question, Results), ModelName), Results


######################## Improvement 1 : streaming answers ####################################
#----------------------------------------------------------------------------------------------
# Function Name : AskLLMStream
# Description   : Same as AskLLM but yields the answer piece by piece as the model writes it,
#                 so the GUI can show text immediately instead of waiting for the whole reply.
# Input         : prompt , model name
# Output        : generator of text pieces
#----------------------------------------------------------------------------------------------
def AskLLMStream(Prompt, ModelName=DEFAULT_LLM_MODEL):
    try:
        from ollama import chat
        for Part in chat(model=ModelName, messages=[{"role": "user", "content": Prompt}],
                         options={"temperature": 0.1}, stream=True):
            Piece = Part.message.content
            if Piece:
                yield Piece
    except ConnectionError as Error:
        raise RuntimeError("Ollama is not running. Start the Ollama app and try again.") from Error
    except Exception as Error:
        if "not found" in str(Error).lower():
            raise RuntimeError("Model '%s' is not installed. Run:  ollama pull %s" % (ModelName, ModelName)) from Error
        raise RuntimeError("Ollama error: %s" % Error) from Error


#----------------------------------------------------------------------------------------------
# Function Name : AnswerQuestionStream
# Description   : Same flow as AnswerQuestion, but the answer comes back as a generator.
# Output        : (generator of text pieces , list of (chunk, score) used as sources)
#                 When nothing relevant is found the generator yields the fixed refusal line.
#----------------------------------------------------------------------------------------------
def AnswerQuestionStream(Index, Question, TopK=4, ModelName=DEFAULT_LLM_MODEL, MinScore=0.2):
    Results = [r for r in Index.Search(Question, TopK) if r[1] >= MinScore]
    if not Results:
        return iter(["Information not available in the uploaded documents."]), []
    return AskLLMStream(BuildPrompt(Question, Results), ModelName), Results


######################## Improvement 2 : follow-up questions ##################################
CONDENSE_TEMPLATE = """Rewrite the follow-up question as one standalone question that can be
understood without the conversation. Keep the user's wording where possible.
Reply with the question only, nothing else.

Conversation so far:
{history}

Follow-up question: {question}

Standalone question:"""


#----------------------------------------------------------------------------------------------
# Function Name : CondenseQuestion
# Description   : Retrieval only ever sees one question, so a follow-up like "and on page 3?"
#                 searches badly - the subject is missing. This rewrites it into a standalone
#                 question using the recent conversation. Used for SEARCHING only; the user's
#                 own words are still what the model is asked to answer.
# Input         : message history (list of {"role","content"}) , question , model name
# Output        : standalone question (falls back to the original question on any failure)
#----------------------------------------------------------------------------------------------
def CondenseQuestion(History, Question, ModelName=DEFAULT_LLM_MODEL, MaxTurns=6):
    Recent = [M for M in History if M.get("role") in ("user", "assistant")][-MaxTurns:]
    if not Recent:
        return Question

    Lines = "\n".join("%s: %s" % (M["role"], M["content"][:300]) for M in Recent)
    try:
        Standalone = AskLLM(CONDENSE_TEMPLATE.format(history=Lines, question=Question), ModelName)
    except RuntimeError:
        return Question

    Lines = [L.strip().strip('"').strip() for L in Standalone.splitlines() if L.strip()]
    Standalone = Lines[0] if Lines else ""
    return Standalone or Question


######################## Improvement 3 : saving and loading the index #########################
#----------------------------------------------------------------------------------------------
# Function Name : SaveIndex
# Description   : Writes the FAISS index and the chunks to a folder so the documents do not
#                 have to be uploaded and embedded again on the next run.
# Input         : DocumentIndex , folder path
# Output        : folder path
#----------------------------------------------------------------------------------------------
def SaveIndex(Index, Folder="saved_index"):
    import json
    import os

    if Index.index is None or not Index.chunks:
        raise ValueError("There is nothing to save - process some documents first.")

    os.makedirs(Folder, exist_ok=True)
    faiss.write_index(Index.index, os.path.join(Folder, "vectors.faiss"))
    with open(os.path.join(Folder, "chunks.json"), "w", encoding="utf-8") as File:
        json.dump([{"text": c.text, "source": c.source, "page": c.page} for c in Index.chunks],
                  File, ensure_ascii=False)
    return Folder


#----------------------------------------------------------------------------------------------
# Function Name : LoadIndex
# Description   : Rebuilds a DocumentIndex from a folder written by SaveIndex.
# Input         : folder path , embedding model object
# Output        : DocumentIndex
#----------------------------------------------------------------------------------------------
def LoadIndex(Folder, Embedder):
    import json
    import os

    VectorFile = os.path.join(Folder, "vectors.faiss")
    ChunkFile = os.path.join(Folder, "chunks.json")
    if not (os.path.exists(VectorFile) and os.path.exists(ChunkFile)):
        raise FileNotFoundError("No saved index found in '%s'." % Folder)

    with open(ChunkFile, encoding="utf-8") as File:
        Chunks = [Chunk(d["text"], d["source"], d["page"]) for d in json.load(File)]

    Index = DocumentIndex(Embedder)
    Index.index = faiss.read_index(VectorFile)
    Index.chunks = Chunks

    if Index.index.ntotal != len(Chunks):
        raise ValueError("Saved index is damaged: %d vectors but %d chunks."
                         % (Index.index.ntotal, len(Chunks)))
    return Index
