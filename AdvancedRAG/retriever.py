# Handles similarity search

from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from sentence_transformers import CrossEncoder

import config

def load_vectorstore():
    embeddings = OllamaEmbeddings(model=config.EMBEDDING_MODEL)
    vectorstore = FAISS.load_local(
        config.FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
    return vectorstore

def bm25_search(query, bm25, chunks, k=5):
    tokenized_query = query.split()
    scores = bm25.get_scores(tokenized_query)

    ranked = sorted(
        zip(chunks, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return [doc for doc, _ in ranked[:k]]

def hybrid_retrieval(query, bm25, chunks, k=5):
    vectorstore = load_vectorstore()

    # Dense
    dense_results = vectorstore.similarity_search(query, k=k)

    # Sparse
    sparse_results = bm25_search(query, bm25, chunks, k=k)

    # Merge (simple union)
    combined = list({id(doc): doc for doc in dense_results + sparse_results}.values())

    return combined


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

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
def rerank(query, docs, top_k=5):
    pairs = [(query, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)
    
    ranked = sorted(
        zip(docs, scores),
        key=lambda x: x[1],
        reverse=True
    )
    
    return [doc for doc, _ in ranked[:top_k]]