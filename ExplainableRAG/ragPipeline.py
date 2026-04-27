from retriever import retrieve_with_scores
from generator import generate_answer

def run_rag(query):
    print("\n Retrieving relevant documents...")
    docs = retrieve_with_scores(query)

    # print("\n Retrieved Context:")
    # for i, doc in enumerate(docs):
    #     print(f"\n --- Chunk {i+1} ---")
    #     print(doc.page_content)
    
    print("\n Generating answer...")
    answer = generate_answer(query, docs)
    
    print("\n Formating Sources...")
    sources = []
    for doc in docs:
        sources.append({
            "source": doc["metadata"].get("source", "unknown"),
            "score": doc["score"],
            "content": doc["content"][:500]
        })
    
    print("\n Confidence Heuristics...")
    scores = [doc["score"] for doc in docs]

    avg_score = sum(scores)/len(scores)

    if avg_score < 0.5:
        confidence = "High"
    elif avg_score < 1.0:
        confidence = "Medium"
    else:
        confidence = "low"
    
    return {
        "answer": answer,
        "sources": sources,
        "confidence": confidence
    }


if __name__ == "__main__":
    query = input("\nEnter your question: ")
    answer = run_rag(query)
    print(answer)