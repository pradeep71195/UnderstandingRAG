# Handles similarity search

from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

import config

def load_vectorstore():
    embeddings = OllamaEmbeddings(model=config.EMBEDDING_MODEL)
    vectorstore = FAISS.load_local(
        config.FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
    return vectorstore

def retrieve_with_scores(query):
    vectorstore = load_vectorstore()

    docs_and_score = vectorstore.similarity_search_with_score(
        query,
        k=config.TOP_K
    )

    results = []

    for doc, score in docs_and_score:
        results.append({
            "content": doc.page_content,
            "metadata": doc.metadata,
            "score": float(score)
        })
    return results