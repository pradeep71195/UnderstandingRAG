from retriever import hybrid_retrieval, rerank
from generator import generate_answer, rewrite_query, compress_context
from ingestion import build_bm25
from metrics import MetricsTracker
import config
import pickle

def run_adv_rag(query):

    tracker = MetricsTracker()

    print("\n Rewrite user query...")
    tracker.start("rewrite")
    rewritten_query = rewrite_query(query)
    tracker.end("rewrite")

    print(f"\n Rewritten Query: {rewritten_query}")

    with open(config.CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)

    print("\n Building BM25 corpus...")
    bm25, corpus = build_bm25(chunks)

    print("\n Hybrid Retrieving relevant documents...")
    tracker.start("retrieval")
    candidates = hybrid_retrieval(rewritten_query, bm25, chunks, k=10)
    tracker.end("retrieval")

    print("\n Reranking...")
    tracker.start("rerank")
    top_docs = rerank(rewritten_query, candidates, top_k=5)
    tracker.end("rerank")

    print("\n Reranked Context:")
    for i, doc in enumerate(top_docs):
        print(f"\n --- Chunk {i+1} ---")
        print(doc.page_content)

    print("\n Compress context...")
    tracker.start("Compress context")
    compressed = compress_context(rewritten_query, top_docs)
    tracker.end("Compress context")

    print("\n Compressed Context: ", compressed)
       
    print("\n Generating answer...")
    tracker.start("Answer Generation")
    answer = generate_answer(query, compressed)
    tracker.end("Answer Generation")

    print("\n Formating Sources...")
    sources = []
    for doc in top_docs:
        sources.append({
            "source": doc.metadata.get("source", "unknown"),
            "content": doc.page_content[:500]
        })
    
    total_latency, breakdown = tracker.get_latency()
    return {
        "answer": answer,
        "sources": sources,
        "latency": total_latency,
        "breakdown": breakdown
    }


if __name__ == "__main__":
    query = input("\nEnter your question: ")
    answer = run_adv_rag(query)
    print(answer)