from langchain_community.document_loaders import PyPDFLoader


def load_documents():

    loader = PyPDFLoader(
        r"C:\Users\HP 840\Desktop\Medical assistant\data\medical_test_dataset.pdf"
    )

    documents = loader.load()

    return documents