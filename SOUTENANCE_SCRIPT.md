# 5-Minute Soutenance Script (Academic Policy Advisor RAG)

## 0:00 – 0:30 | Problem + Goal
- Students often ask policy questions (absences, prerequisites, withdrawal, grading rules).
- A normal chatbot may hallucinate.
- Goal: **a chatbot grounded in official university documents** with citations.

## 0:30 – 1:20 | Solution overview (RAG)
I implemented **Retrieval-Augmented Generation (RAG)**:
1) ingest documents
2) split into chunks
3) embed chunks (vectors)
4) store in a vector database
5) retrieve top-k relevant chunks per question
6) generate the answer using **only** retrieved context

Benefit: reduces hallucination because answers come from retrieved evidence.

## 1:20 – 2:10 | Ingestion + chunking
- Input: PDF/DOCX policies.
- Chunk size ~1200 chars with ~200 overlap.
- Store metadata: document name, page number, chunk index.

## 2:10 – 3:00 | Embeddings + retrieval
- Use sentence-transformer embeddings for semantic similarity.
- Similarity search in ChromaDB (cosine space).
- Top-K results shown in the UI as evidence.

## 3:00 – 4:10 | Live demo (what to show)
1) Show docs folder and ingest step created DB.
2) Ask a clear question (present in docs).
3) Show answer with citations like **[DocName p.X]**.
4) Show retrieved evidence panel.
5) Ask a question not present → bot says it can’t find it.

## 4:10 – 4:45 | Evaluation
- Small test set of questions.
- Metric: **Recall@K** (did the retrieved text contain the required terms/section).
- Confirms retrieval works before generation.

## 4:45 – 5:00 | Wrap-up
- Result: grounded academic policy assistant.
- Future improvements: reranking, better page mapping, multilingual support.

---

# Likely Q&A

**What is RAG?**  
Retrieve relevant document context first, then generate an answer grounded in that context.

**Why embeddings?**  
They capture semantics, so retrieval works even with different wording.

**Why overlap in chunking?**  
Prevents losing meaning at chunk boundaries.

**How do you prevent hallucinations?**  
Strict prompt rule: answer only from context; otherwise say not found + show sources.

**Main limitation?**  
If retrieval fails, generation fails—so retrieval evaluation matters.
