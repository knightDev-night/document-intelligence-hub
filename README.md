# RAG Document Chatbot

A Streamlit-based Retrieval-Augmented Generation chatbot that allows users to upload documents and ask questions based on their content.

This project was built as a personal AI project to explore document ingestion, vectorization, semantic retrieval, LLM integration, context display, and local/API-based model usage.

## Features

- Upload and process PDF/DOCX documents
- Ingest, chunk, and vectorize document content
- Store embeddings in a local vector database using ChromaDB
- Retrieve the most relevant document chunks using semantic search
- Generate answers grounded only in retrieved context
- Display retrieved context with source snippets
- Evaluate retrieval quality using a simple Recall@k script
- Streamlit interface for interactive usage
- Optional external LLM API integration
- Local model fallback when no API key is provided

## Technologies Used

- Python
- Streamlit
- ChromaDB
- Embeddings
- Semantic Search
- Retrieval-Augmented Generation
- LLM Integration
- Local pretrained models

## How It Works

1. The user adds documents to the project.
2. The documents are parsed, chunked, and embedded.
3. The embeddings are stored in a local ChromaDB vector database.
4. When the user asks a question, the system retrieves the most relevant chunks.
5. The chatbot generates an answer based only on the retrieved context.
6. The retrieved context and source snippets are shown to improve transparency.

## Quickstart

### 1. Create and activate a virtual environment

```bash
python -m venv .venv

On Windows:

.venv\Scripts\activate

On macOS/Linux:

source .venv/bin/activate
2. Install dependencies
pip install -r requirements.txt
3. Add documents

Create a folder:

data/docs/

Then place your PDF or DOCX files inside it.

4. Ingest documents
python ingest.py --docs_dir data/docs --db_dir data/chroma
5. Run the app
streamlit run app.py -- --db_dir data/chroma
API Keys

The project can use external LLM providers when an API key is available.

API keys should never be committed to the repository. They should be provided locally through environment variables or through the app interface, depending on the setup.

When no external API key is provided, the project can run using a local pretrained model fallback.

Evaluation

The project includes a simple retrieval evaluation script using Recall@k.

Create:

data/eval/questions.json

Example format:

[
  {
    "question": "How many absences are allowed?",
    "must_contain": ["absence", "allowed"]
  }
]

Run:

python evaluate.py --db_dir data/chroma --eval_file data/eval/questions.json --k 5
Project Structure
app.py                 Streamlit user interface
config.py              Configuration settings
ingest.py              Document parsing, chunking, embedding, and storage
rag.py                 Retrieval, prompt building, and LLM calls
evaluate.py            Simple retrieval evaluation script
requirements.txt       Python dependencies
SOUTENANCE_SCRIPT.md   Presentation and Q&A preparation notes
Note on Local Data

The data/ folder is not included in this repository because it may contain uploaded documents, generated embeddings, vector stores, or local testing files.

Users can add their own documents locally and generate their own vector database.

Status

Personal learning project built to explore RAG workflows, LLM integration, embeddings, semantic retrieval, and local/API-based AI usage.


