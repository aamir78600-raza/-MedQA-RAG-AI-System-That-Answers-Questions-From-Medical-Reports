import streamlit as st
from pypdf import PdfReader

from langchain.schema import Document
from chunker import split_documents
from embeddings import get_embeddings
from vector_db import create_vector_db
from retriever import get_retriever
from rag_chain import create_rag_chain

st.set_page_config(page_title="Medical Assistant", layout="centered")

st.title("🩺 MedQA-RAG: A Retrieval-Augmented Generation System for Intelligent Question Answering on Medical Reports")

uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])


# 🔥 STEP 1: CACHE PDF TEXT
@st.cache_data
def load_pdf(file):
    pdf = PdfReader(file)
    text = ""
    for page in pdf.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text
    return text


# 🔥 STEP 2: CACHE VECTOR DB BUILDING
@st.cache_resource
def build_vector_db(text):

    documents = [Document(page_content=text)]

    chunks = split_documents(documents)

    embeddings = get_embeddings()

    db = create_vector_db(chunks, embeddings)

    return db


if uploaded_file:

    with st.spinner("Processing..."):

        text = load_pdf(uploaded_file)

        db = build_vector_db(text)

        retriever = get_retriever(db)

        qa_chain = create_rag_chain(retriever)

    st.success("PDF Ready!")

    question = st.text_input("Ask a question:")

    if question:

        with st.spinner("Thinking..."):

            response = qa_chain.invoke({"query": question})

            st.write(response["result"])