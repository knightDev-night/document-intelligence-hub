from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import pdfplumber
from docx import Document
from tqdm import tqdm

import chromadb
from chromadb.utils import embedding_functions

from config import (
    DEFAULT_EMBED_MODEL,
    CHUNK_SIZE_CHARS,
    CHUNK_OVERLAP_CHARS,
)

def read_pdf(path: Path) -> List[Tuple[int, str]]:
    # Returns list of (page_number_1indexed, page_text)
    pages: List[Tuple[int, str]] = []
    with pdfplumber.open(str(path)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            text = text.strip()
            if text:
                pages.append((i, text))
    return pages

def read_docx(path: Path) -> List[Tuple[int, str]]:
    # Treat docx as page=1
    doc = Document(str(path))
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip()).strip()
    return [(1, text)] if text else []

def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    chunks: List[str] = []
    if not text:
        return chunks
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks

def iter_documents(docs_dir: Path) -> List[Path]:
    exts = {".pdf", ".docx"}
    return [p for p in docs_dir.rglob("*") if p.suffix.lower() in exts]

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs_dir", type=str, required=True, help="Folder containing PDFs/DOCX")
    parser.add_argument("--db_dir", type=str, required=True, help="Chroma persistence directory")
    parser.add_argument("--collection", type=str, default="policies", help="Chroma collection name")
    parser.add_argument("--embed_model", type=str, default=DEFAULT_EMBED_MODEL)
    args = parser.parse_args()

    docs_dir = Path(args.docs_dir)
    db_dir = Path(args.db_dir)
    db_dir.mkdir(parents=True, exist_ok=True)

    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=args.embed_model
    )

    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_or_create_collection(
        name=args.collection,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    doc_paths = iter_documents(docs_dir)
    if not doc_paths:
        raise SystemExit(f"No PDF/DOCX found in {docs_dir}")

    ids: List[str] = []
    documents: List[str] = []
    metadatas: List[Dict] = []

    for doc_path in tqdm(doc_paths, desc="Reading docs"):
        if doc_path.suffix.lower() == ".pdf":
            pages = read_pdf(doc_path)
        else:
            pages = read_docx(doc_path)

        for page_num, page_text in pages:
            chunks = chunk_text(page_text, CHUNK_SIZE_CHARS, CHUNK_OVERLAP_CHARS)
            for ci, chunk in enumerate(chunks):
                uid = f"{doc_path.name}::p{page_num}::c{ci}"
                ids.append(uid)
                documents.append(chunk)
                metadatas.append(
                    {
                        "source_file": doc_path.name,
                        "source_path": str(doc_path),
                        "page": int(page_num),
                        "chunk_index": int(ci),
                    }
                )

    B = 500
    for i in tqdm(range(0, len(ids), B), desc="Upserting to Chroma"):
        collection.upsert(
            ids=ids[i : i + B],
            documents=documents[i : i + B],
            metadatas=metadatas[i : i + B],
        )

    print(f"✅ Ingested {len(ids)} chunks into db={db_dir} collection={args.collection}")

if __name__ == "__main__":
    main()
