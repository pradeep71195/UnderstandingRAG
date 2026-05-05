import ollama
import config

def rewrite_query(query):
    prompt = f"""
    Rewrite the query to improve retrieval.
    Make it more specific and detailed without any explanation.

    Original Query:
    {query}

    Rewritten Query:
    """

    response = ollama.chat(
        model = config.LLM_MODEL,
        messages=[{
            "role":"user", 
            "content":prompt
            }]
    )
    return response["message"]["content"]

def compress_context(query, docs):
    compressed_docs = []
    
    for doc in docs:
        prompt = f"""
        Extract only the relevant parts for answering the question.

        Question:
        {query}

        Context:
        {doc.page_content}

        Relevant Extract:
        """

        response = ollama.chat(
            model = config.LLM_MODEL,
            messages=[{
                "role":"user", 
                "content":prompt
                }]
            )
        summary = response["message"]["content"]
        compressed_docs.append(summary.strip())
    
    return compressed_docs

def build_prompt(query, documents):
    context = "\n\n".join([doc.page_content for doc in documents])

    prompt = f"""
    You are a helpful AI assistant.

    Answer the question based ONLY on the context below."

    Context:
    {context}

    Question:
    {query}

    Answer:
    """

    return prompt


def generate_answer(query, documents):
    prompt = build_prompt(query, documents)

    response = ollama.chat(
        model = config.LLM_MODEL,
        messages=[{
            "role":"user", 
            "content":prompt
            }]
    )

    return response["message"]["content"]