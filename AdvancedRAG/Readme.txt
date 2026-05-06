Structure:

Query
 ↓
Query Transformation (rewrite / expand)
 ↓
Hybrid Retrieval (BM25 + Dense)
 ↓
Candidate Pool (Top 30–100)
 ↓
Re-ranking (Cross-encoder / LLM)
 ↓
Top-K (5–10 high-quality chunks)
 ↓
Context Compression
 ↓
LLM Generation



Pipeline:

[INGESTION]
Load → Chunk → Embed → Store (FAISS)
        ↓
     Build BM25

[QUERY TIME]
Query → Rewrite → Hybrid Retrieval (BM25 + FAISS)
                      ↓
                 Re-rank
                      ↓
                 Context Compression
                      ↓
                 LLM Answer