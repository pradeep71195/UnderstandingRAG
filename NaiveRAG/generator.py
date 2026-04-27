import ollama
import config

def build_prompt(query, documents):
    context = "\n\n".join([doc.page_content for doc in documents])

    prompt = f"""
    You are a helpful AI assistant.

    Answer the question based ONLY on the context below.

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