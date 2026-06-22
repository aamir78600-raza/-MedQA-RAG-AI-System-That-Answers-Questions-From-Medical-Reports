from langchain_community.vectorstores import FAISS

VECTOR_STORE_PATH = "vector_store"

def create_vector_db(chunks, embeddings):

    db = FAISS.from_documents(
        chunks,
        embeddings
    )

    db.save_local("vector_store")

    return db

