# Typhoid Publication RAG API

A Retrieval-Augmented Generation (RAG) system for question-answering over typhoid fever research literature. Built with FastAPI and powered by Google Gemini, it retrieves relevant excerpts from indexed PDF publications and generates grounded answers with full source attribution.

---

## Features

- **Dual PDF parsing** — pypdf + pdfplumber in parallel, best result selected automatically
- **Semantic search** — Gemini Embedding 2 with ChromaDB (cosine similarity)
- **Grounded answers** — responses strictly based on indexed literature; declines to speculate
- **Source attribution** — every answer includes title, authors, and year of referenced papers
- **Multi-turn conversation** — per-session chat history (last 10 turns retained)
- **REST API** — FastAPI with CORS enabled, ready for frontend integration

---

## RAG Stack

| Layer | Technology |
|---|---|
| PDF Parsing | `pypdf` + `pdfplumber` (parallel, best-result selection) |
| Chunking | Word-boundary split, 800 chars / 100 char overlap |
| Embedding | `gemini-embedding-2` (10 parallel threads) |
| Vector Store | `ChromaDB` PersistentClient, cosine similarity |
| LLM | `gemini-2.5-flash` |
| API Framework | `FastAPI` + `uvicorn` |

---

## Project Structure

```
typhoid_pub_rag/
├── app/
│   ├── __init__.py       # FastAPI app instance
│   ├── ingest.py         # PDF → chunk → embed → ChromaDB pipeline
│   ├── prompts.py        # System prompt & context formatting
│   ├── rag.py            # RAG core logic & session management
│   └── main.py           # REST API endpoints
├── data/
│   ├── pdfs/             # Source PDF files (not committed)
│   ├── vectordb/         # ChromaDB storage (not committed)
│   └── publications_metadata.csv  # Publication metadata (not committed)
├── requirements.txt
├── .env.example
└── README.md
```

---

## Requirements

- Python 3.10+
- Google AI Studio API key ([aistudio.google.com](https://aistudio.google.com))

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/international-vaccine-institute/typhoid_pub_rag.git
cd typhoid_pub_rag
```

### 2. Create virtual environment

```bash
python -m venv .venv
```

Activate (Windows):
```powershell
.\.venv\Scripts\Activate.ps1
```

Activate (macOS/Linux):
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env`:

```env
GOOGLE_API_KEY=your_google_api_key_here
CHROMA_DB_PATH=./data/vectordb
PDF_DIR=./data/pdfs
METADATA_CSV=./data/publications_metadata.csv
```

### 5. Prepare data

Place PDF files in `data/pdfs/` and the metadata CSV at `data/publications_metadata.csv`.

The metadata CSV must include a `filename_original` column matching PDF filenames, along with fields: `title`, `authors`, `year`, `journal`, `doc_type`, `program`, `countries`, `key_topics`.

### 6. Run ingestion

```bash
python -m app.ingest
```

This parses all PDFs, generates embeddings, and stores them in ChromaDB. Progress is printed per file. Re-running is safe — already-indexed chunks are skipped.

### 7. Start the API server

```bash
uvicorn app.main:app --reload
```

The server starts at `http://localhost:8000`.

---

## API Reference

### `GET /health`

Health check.

**Response:**
```json
{ "status": "ok" }
```

---

### `POST /chat`

Submit a question and receive a RAG-generated answer with sources.

**Request:**
```json
{
  "question": "What is the efficacy of typhoid conjugate vaccines?",
  "session_id": "user-001"
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `question` | string | ✅ | User question |
| `session_id` | string | ❌ | Session identifier (default: `"default"`) |

**Response:**
```json
{
  "answer": "Based on the provided literature, typhoid conjugate vaccines (TCVs)...",
  "sources": [
    {
      "title": "Paper title",
      "authors": "Marks F, Im J, et al.",
      "year": "2024",
      "source_file": "marks_2024.pdf"
    }
  ],
  "session_id": "user-001"
}
```

---

### `POST /reset`

Clear conversation history for a session.

**Request:**
```json
{ "session_id": "user-001" }
```

**Response:**
```json
{
  "session_id": "user-001",
  "message": "Session history cleared."
}
```

---

## Interactive API Docs

Swagger UI is available at `http://localhost:8000/docs` when the server is running.

---

## Frontend Integration

The API is CORS-enabled (all origins). Example with R `httr2`:

```r
library(httr2)

result <- request("http://localhost:8000/chat") |>
  req_headers("Content-Type" = "application/json") |>
  req_body_json(list(
    question = "What are the key typhoid burden findings?",
    session_id = "shiny-user-001"
  )) |>
  req_perform() |>
  resp_body_json()

cat(result$answer)
```

---

## Notes

- Conversation history is stored **in memory** and resets on server restart
- The LLM is instructed to answer **only from indexed literature** and will decline questions outside the document scope
- Google AI Studio API is **free** within rate limits

---

## License

Internal use — International Vaccine Institute (IVI)
