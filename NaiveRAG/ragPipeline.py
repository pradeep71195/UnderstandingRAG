from retriever import retrieve
from generator import generate_answer

def run_rag(query):
    print("\n Retrieving relevant documents...")
    docs = retrieve(query)

    print("\n Retrieved Context:")
    for i, doc in enumerate(docs):
        print(f"\n --- Chunk {i+1} ---")
        print(doc.page_content)
    
    print("\n Generating answer...")
    answer = generate_answer(query, docs)
    return answer

if __name__ == "__main__":
    query = input("\nEnter your question: ")
    answer = run_rag(query)
    print(answer)