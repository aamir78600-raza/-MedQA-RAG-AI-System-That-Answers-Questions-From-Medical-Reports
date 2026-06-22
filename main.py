# main.py

from pdf_loader import load_documents
from chunker import split_documents
from embeddings import get_embeddings
from vector_db import create_vector_db
from retriever import get_retriever
from rag_chain import create_rag_chain


def build_system():

    print("\nLoading PDFs...")
    documents = load_documents()

    print("Splitting documents...")
    chunks = split_documents(documents)

    print("Creating embeddings...")
    embeddings = get_embeddings()

    print("Building vector database...")
    db = create_vector_db(chunks, embeddings)

    print("Creating retriever...")
    retriever = get_retriever(db)

    print("Creating RAG chain...")
    qa_chain = create_rag_chain(retriever)

    print("System ready!\n")

    return qa_chain


def main():

    qa_chain = build_system()

    while True:

        question = input("\nAsk a medical question (type 'exit' to quit): ")

        if question.lower() == "exit":
            break

        try:
            response = qa_chain.invoke({"query": question})

            print("\nAnswer:")
            print(response["result"])

        except Exception as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    main()