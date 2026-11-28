###############################################################################################
#
#   File          : app.py
#   Project       : Intelligent Document Question Answering System (RAG)
#   Description   : Streamlit GUI - upload PDFs, build the knowledge base and chat with the
#                   documents. Every answer shows the pages it was taken from.
#   Run           : streamlit run app.py
#   Author        : Aditya Namdeo Parit
#   Date          : 28/11/26
#
###############################################################################################

import streamlit as st

import rag_engine as rag

st.set_page_config(page_title="Marvellous Document Q&A", page_icon="📄", layout="wide")


#----------------------------------------------------------------------------------------------
# Function Name : GetEmbedder
# Description   : Loads the embedding model only once per app run (cached by Streamlit)
#----------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model (first time only)...")
def GetEmbedder(ModelName):
    return rag.LoadEmbedder(ModelName)


#----------------------------------------------------------------------------------------------
# Function Name : InitState
# Description   : Creates session variables which survive between button clicks
#----------------------------------------------------------------------------------------------
def InitState():
    if "index" not in st.session_state:
        st.session_state.index = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "processed" not in st.session_state:
        st.session_state.processed = set()


#----------------------------------------------------------------------------------------------
# Function Name : Sidebar
# Description   : Upload area and settings
#----------------------------------------------------------------------------------------------
def Sidebar():
    with st.sidebar:
        st.header("📂 Documents")
        Files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)

        with st.expander("⚙️ Settings"):
            Settings = {
                "llm": st.text_input("Ollama model", rag.DEFAULT_LLM_MODEL,
                                     help="Any model you have pulled, e.g. llama3.2:1b or llama3"),
                "chunk": st.slider("Chunk size (words)", 100, 500, 200, 50),
                "overlap": st.slider("Chunk overlap (words)", 0, 100, 40, 10),
                "topk": st.slider("Chunks used per answer", 1, 8, 4),
            }

        if st.button("📥 Process documents", type="primary", disabled=not Files, use_container_width=True):
            ProcessFiles(Files, Settings)

        if st.session_state.index is not None:
            st.subheader("Knowledge base")
            for Name, Count in st.session_state.index.Documents().items():
                st.write("✅ %s — %d chunks" % (Name, Count))

        if st.button("🗑️ Clear everything", use_container_width=True):
            st.session_state.index = None
            st.session_state.messages = []
            st.session_state.processed = set()
            st.rerun()

    return Settings


#----------------------------------------------------------------------------------------------
# Function Name : ProcessFiles
# Description   : Reads, chunks and indexes the uploaded PDFs (skips already processed ones)
#----------------------------------------------------------------------------------------------
def ProcessFiles(Files, Settings):
    if st.session_state.index is None:
        st.session_state.index = rag.DocumentIndex(GetEmbedder(rag.DEFAULT_EMBEDDING_MODEL))

    Progress = st.sidebar.progress(0.0, text="Starting...")
    for Number, File in enumerate(Files, start=1):
        if File.name in st.session_state.processed:
            continue
        Progress.progress((Number - 1) / len(Files), text="Reading " + File.name)

        Pages = rag.ExtractPages(File, File.name)
        if not Pages:
            st.sidebar.warning("%s has no readable text (it may be a scanned image PDF)." % File.name)
            continue

        Chunks = rag.SplitIntoChunks(Pages, File.name, Settings["chunk"], Settings["overlap"])
        st.session_state.index.AddChunks(Chunks)
        st.session_state.processed.add(File.name)

    Progress.progress(1.0, text="Done")
    st.sidebar.success("Documents are ready - ask your questions!")


#----------------------------------------------------------------------------------------------
# Function Name : ShowSources
# Description   : Shows the chunks used for an answer inside an expander
#----------------------------------------------------------------------------------------------
def ShowSources(Sources):
    if not Sources:
        return
    with st.expander("📑 Sources (%d)" % len(Sources)):
        for Item in Sources:
            st.markdown("**%s — page %d** · similarity %.2f" % (Item["source"], Item["page"], Item["score"]))
            st.caption(Item["text"][:600] + ("..." if len(Item["text"]) > 600 else ""))


#----------------------------------------------------------------------------------------------
# Function Name : Chat
# Description   : Chat area - history, question box and answer generation
#----------------------------------------------------------------------------------------------
def Chat(Settings):
    st.title("📄 Marvellous Document Q&A")
    st.caption("Upload PDFs, then ask questions. Answers come only from your documents, "
               "using a local LLM (Ollama) - nothing leaves your computer.")

    for Message in st.session_state.messages:
        with st.chat_message(Message["role"]):
            st.markdown(Message["content"])
            ShowSources(Message.get("sources"))

    Ready = st.session_state.index is not None and st.session_state.index.chunks
    Question = st.chat_input("Ask a question about your documents..." if Ready
                             else "Upload and process a PDF first", disabled=not Ready)
    if not Question:
        return

    st.session_state.messages.append({"role": "user", "content": Question})
    with st.chat_message("user"):
        st.markdown(Question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and thinking..."):
            try:
                Answer, Results = rag.AnswerQuestion(st.session_state.index, Question,
                                                     Settings["topk"], Settings["llm"])
            except RuntimeError as Error:
                Answer, Results = "⚠️ " + str(Error), []
        Sources = [{"source": c.source, "page": c.page, "score": s, "text": c.text} for c, s in Results]
        st.markdown(Answer)
        ShowSources(Sources)

    st.session_state.messages.append({"role": "assistant", "content": Answer, "sources": Sources})


#----------------------------------------------------------------------------------------------
# Function Name : main
#----------------------------------------------------------------------------------------------
def main():
    InitState()
    Settings = Sidebar()
    Chat(Settings)


if __name__ == "__main__":
    main()
