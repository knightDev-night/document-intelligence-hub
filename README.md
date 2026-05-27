# Academic Policy Advisor Chatbot (RAG-Enabled)

This project builds a Retrieval-Augmented Generation (RAG) chatbot that answers questions **grounded in uploaded policy documents** (PDF/DOCX).
It returns an answer + citations (doc + page + snippet).

## Features
- Ingest PDF/DOCX into a local vector database (ChromaDB)
- Semantic search (embeddings) + top-k retrieval
- LLM answer generation **only from retrieved context**
- Streamlit web UI for a clean live demo
- Simple evaluation script for retrieval quality (Recall@k)

## Quickstart

### 1) Create venv + install
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -r requirements.txt
```

### 2) Add documents
Put policy PDFs/DOCX in:
```
data/docs/
```

### 3) Ingest
```bash
python ingest.py --docs_dir data/docs --db_dir data/chroma
```

### 4) Run the chatbot (Streamlit)
```bash
streamlit run app.py -- --db_dir data/chroma
```

## Optional: Use OpenAI (recommended for best answers)
By default, the project uses a local small model for generation (works offline but weaker).
If you want higher-quality answers, set:
```bash
export OPENAI_API_KEY="YOUR_KEY"
```
The app will automatically use OpenAI if the key exists.

## Evaluation (retrieval)
Create `data/eval/questions.json` with items like:
```json
[
  {"question": "How many absences are allowed?", "must_contain": ["absence", "allowed"]},
  {"question": "What is the withdrawal deadline?", "must_contain": ["withdrawal", "deadline"]}
]
```

Run:
```bash
python evaluate.py --db_dir data/chroma --eval_file data/eval/questions.json --k 5
```

## Project structure
- `ingest.py` : parse + chunk + embed + store
- `rag.py` : retrieval + prompt building + LLM calls
- `app.py` : Streamlit UI
- `evaluate.py` : Recall@k evaluation

## Viva / soutenance tips
See `SOUTENANCE_SCRIPT.md` (5-minute script + Q&A prep).
