from langchain_core.prompts import PromptTemplate


template = """
You are a medical research assistant.

Answer ONLY from the context.

Context:
{context}

Question:
{question}

Answer:
"""

prompt = PromptTemplate(
    template=template,
    input_variables=["context", "question"]
)