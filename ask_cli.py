###############################################################################################
#
#   File          : ask_cli.py
#   Project       : Intelligent Document Question Answering System (RAG)
#   Description   : Command line version (no GUI) - same flow as the Streamlit app.
#   Usage         : python ask_cli.py notes.pdf another.pdf
#   Author        : Aditya Namdeo Parit
#   Date          : 28/11/26
#
###############################################################################################

import os
import sys

import rag_engine as rag

Border = "-" * 70


def main():
    if len(sys.argv) < 2:
        print("Usage : python ask_cli.py file1.pdf [file2.pdf ...]")
        return

    print("Loading embedding model...")
    Index = rag.DocumentIndex(rag.LoadEmbedder())

    for Path in sys.argv[1:]:
        Name = os.path.basename(Path)
        Pages = rag.ExtractPages(Path, Name)
        Count = Index.AddChunks(rag.SplitIntoChunks(Pages, Name))
        print("Indexed %-40s %3d pages  %4d chunks" % (Name, len(Pages), Count))

    print(Border)
    print("Ask questions about your documents (type 'exit' to quit)")
    while True:
        Question = input("\nQuestion : ").strip()
        if Question.lower() in ("exit", "quit", ""):
            break
        try:
            Answer, Sources = rag.AnswerQuestion(Index, Question)
        except RuntimeError as Error:
            print("Error :", Error)
            continue
        print(Border)
        print("Answer :", Answer)
        if Sources:
            print("Sources :", ", ".join("%s p.%d" % (c.source, c.page) for c, _ in Sources))


if __name__ == "__main__":
    main()
