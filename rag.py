from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Tuple

import chromadb
from chromadb.utils import embedding_functions

from config import DEFAULT_EMBED_MODEL, DEFAULT_LOCAL_GEN_MODEL, DEFAULT_TOP_K

@dataclass
class EvidenceChunk:
    text: str
    source_file: str
    page: int
    chunk_index: int
    score: float

def get_collection(db_dir: str, collection: str = "policies", embed_model: str = DEFAULT_EMBED_MODEL):
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=embed_model)
    client = chromadb.PersistentClient(path=db_dir)
    return client.get_or_create_collection(
        name=collection,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

def retrieve(db_dir: str, question: str, k: int = DEFAULT_TOP_K, collection: str = "policies") -> List[EvidenceChunk]:
    col = get_collection(db_dir=db_dir, collection=collection)
    res = col.query(query_texts=[question], n_results=k, include=["documents", "metadatas", "distances"])
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]  # cosine distance (lower is better)
    out: List[EvidenceChunk] = []
    for text, md, dist in zip(docs, metas, dists):
        out.append(
            EvidenceChunk(
                text=text,
                source_file=md.get("source_file", "unknown"),
                page=int(md.get("page", 0)),
                chunk_index=int(md.get("chunk_index", 0)),
                score=1.0 - float(dist),
            )
        )
    return out

SYSTEM_RULES = (
    "You are an Academic Policy Advisor.\n"
    "You MUST answer ONLY using the provided CONTEXT.\n"
    "If the answer is not in the context, say: \"I couldn't find this in the provided documents.\"\n"
    "When you answer, include short citations like: [DocName p.X] for each key claim.\n"
    "Be concise, clear, and student-friendly."
)

def build_prompt(question: str, evidence: List[EvidenceChunk]) -> str:
    blocks = []
    for i, ch in enumerate(evidence, start=1):
        blocks.append(f"[{i}] SOURCE: {ch.source_file} | page {ch.page}\n{ch.text}")
    context = "\n\n".join(blocks)
    return f"{SYSTEM_RULES}\n\nCONTEXT:\n{context}\n\nQUESTION:\n{question}\n\nANSWER:\n"

def generate_answer(prompt: str, max_tokens: int = 350) -> str:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if key:
        return _generate_openai(prompt, max_tokens=max_tokens)
    return _generate_local(prompt, max_new_tokens=max_tokens)

def _generate_openai(prompt: str, max_tokens: int = 350) -> str:
    from openai import OpenAI
    client = OpenAI()
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": SYSTEM_RULES}, {"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()

def _generate_local(prompt: str, max_new_tokens: int = 350) -> str:
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
    model_name = os.getenv("LOCAL_GEN_MODEL", DEFAULT_LOCAL_GEN_MODEL).strip()
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    gen = pipeline("text2text-generation", model=model, tokenizer=tok)
    out = gen(prompt, max_new_tokens=max_new_tokens, do_sample=False)[0]["generated_text"]
    return out.strip()

def answer_question(db_dir: str, question: str, k: int = DEFAULT_TOP_K, collection: str = "policies") -> Tuple[str, List[EvidenceChunk], str]:
    evidence = retrieve(db_dir=db_dir, question=question, k=k, collection=collection)
    prompt = build_prompt(question, evidence)
    answer = generate_answer(prompt)
    return answer, evidence, prompt
