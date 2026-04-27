# Handles similarity search

from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

import config

def load_vectorstore():
    embeddings  =OllamaEmbeddings(model=config.EMBEDDING_MODEL)
    vectorstore = FAISS.load_local(
        config.FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
    return vectorstore

def retrieve_with_scores(query):
    vectorstore = load_vectorstore()

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k":config.TOP_K}
    )

    docs = retriever.invoke(query) 
    return docs