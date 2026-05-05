from retriever import hybrid_retrieval, rerank
from generator import generate_answer, rewrite_query, compress_context
from ingestion import build_bm25
import config
import pickle

def run_adv_rag(query):

    print("\n Rewrite user query...")
    rewritten_query = rewrite_query(query)

    print(f"\n Rewritten Query: {rewritten_query}")

    with open(config.CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)

    print("\n Building BM25 corpus...")
    bm25, corpus = build_bm25(chunks)

    print("\n Hybrid Retrieving relevant documents...")
    candidates = hybrid_retrieval(rewritten_query, bm25, chunks, k=10)

    print("\n Reranking...")
    top_docs = rerank(rewritten_query, candidates, top_k=5)

    print("\n Reranked Context:")
    for i, doc in enumerate(top_docs):
        print(f"\n --- Chunk {i+1} ---")
        print(doc.page_content)

    print("\n Compress context...")
    compressed = compress_context(rewritten_query, top_docs)

    print("\n Compressed Context: ", compressed)
       
    print("\n Generating answer...")
    answer = generate_answer(compressed, top_docs)
    
    print("\n Formating Sources...")
    sources = []
    for doc in top_docs:
        sources.append({
            "source": doc.metadata.get("source", "unknown"),
            "content": doc.page_content[:500]
        })
    
    # print("\n Confidence Heuristics...")
    # scores = [doc["score"] for doc in docs]

    # avg_score = sum(scores)/len(scores)

    # if avg_score < 0.5:
    #     confidence = "High"
    # elif avg_score < 1.0:
    #     confidence = "Medium"
    # else:
    #     confidence = "low"
    
    return {
        "answer": answer,
        "sources": sources,
        # "confidence": confidence
    }


if __name__ == "__main__":
    query = input("\nEnter your question: ")
    answer = run_adv_rag(query)
    print(answer)