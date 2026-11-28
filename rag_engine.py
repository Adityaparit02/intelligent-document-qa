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
