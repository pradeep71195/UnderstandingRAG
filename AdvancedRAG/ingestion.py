from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from rank_bm25 import BM25Okapi
import pickle
import os
import config

# Ingestion - happens offline and not during inference time of LLM hence this does not affect the latency. 

def load_documents():
    docs = []
    folder_path = config.DATA_PATH
    for file in os.listdir(folder_path):
        if file.endswith(".txt"):
            loader = TextLoader(os.path.join(folder_path, file), encoding="utf-8")
            
            loaded_docs = loader.load()

            for doc in loaded_docs:
                doc.metadata["source"] = file # Explains - source
            
            docs.extend(loaded_docs)
    return docs

def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = text_splitter.split_documents(documents)
    
    return chunks

def create_embeddings():
    return OllamaEmbeddings(model=config.EMBEDDING_MODEL)

def build_faiss_index(chunks, embeddings):
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(config.FAISS_INDEX_PATH)
    return vectorstore

def build_bm25(chunks):
    corpus = [doc.page_content.split() for doc in chunks]
    bm25 = BM25Okapi(corpus)
    return bm25, corpus

def run_ingestion():
    print("loading documents...")
    docs = load_documents()

    print("Splitting documents...")
    chunks = split_documents(docs)

    with open(config.CHUNKS_PATH, "wb+") as f:
        pickle.dump(chunks, f)
    
    print(f"Total chunks: {len(chunks)}")

    print("Creating embedding...")
    embeddings = create_embeddings()

    print("Building FAISS Index...")
    build_faiss_index(chunks, embeddings)

    print("✅ Indices built successfully!")

if __name__ == "__main__":
    run_ingestion()
