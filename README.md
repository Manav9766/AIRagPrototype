# AI RAG Prototype (Python)

## Overview
This project demonstrates a simple Retrieval-Augmented Generation (RAG) pipeline that combines large language models with vector-based document retrieval.

## Architecture
1. Documents are loaded and chunked.
2. Chunks are converted into vector embeddings.
3. Embeddings are stored in a local FAISS vector database.
4. User queries retrieve the most relevant chunks.
5. The LLM is prompted to generate an answer using only the retrieved context; this is not a guarantee of factual grounding.

## Tech Stack
- Python
- LangChain
- OpenAI API
- FAISS (vector database)
- PyPDF

## Requirements

- Python 3.10+

## Setup

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

Dependencies are currently unpinned, so installations at different times may resolve different package versions. For reproducible troubleshooting, record the installed versions with `python -m pip freeze` in your activated virtual environment.

### 3. Configure the OpenAI API key

Copy the provided environment template to `.env`:

macOS/Linux:

```bash
cp .env.example .env
```

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Then replace the placeholder value in `.env` with your OpenAI API key:

```env
OPENAI_API_KEY=your_openai_api_key
```

The `.env` file is ignored by Git and should never be committed.

## Usage

A sample PDF is included at `data/sample_docs.pdf`.

### Use your own PDF

The command-line workflow ingests `data/sample_docs.pdf` by default. To index your own document without changing the code, replace that file with your PDF and then rerun:

```bash
python ingest.py
```

**Avoid committing private PDFs:** `data/sample_docs.pdf` is tracked by Git, so replacing it with a personal document will show that document as a change ready to commit. Before committing, restore the sample PDF (`git restore data/sample_docs.pdf`) or use the Python function with a separate, untracked PDF path. Do not rely on `.gitignore` to protect a file that is already tracked.

To ingest a separate PDF without replacing the tracked sample, pass its path directly (replace `../my-document.pdf` with your file path):

```bash
python -c "from ingest import ingest_documents; ingest_documents('../my-document.pdf')"
```

This works in PowerShell and macOS/Linux shells. `ingest_documents(...)` accepts a `str` or `Path`; use a file outside the repository for private documents. **Each ingestion replaces the local `vector_store/` index rather than adding to it. Do not run ingestion and querying concurrently: the FAISS index and its metadata are saved as separate files, so a query during a rebuild may load an inconsistent pair. If ingestion is interrupted while saving, rerun ingestion successfully before querying.** After indexing a custom PDF, run `python query.py` directly; running `python ingest.py` again will replace that index with the default sample PDF. To refresh the custom index, repeat the custom ingestion command.

Ingestion creates embeddings through the OpenAI API, and querying also calls the OpenAI API. Depending on your account and model usage, these operations may incur API charges.

**Local index privacy:** The generated `vector_store/index.pkl` contains the document chunks and associated metadata, not just numerical embeddings. Treat the entire `vector_store/` directory as sensitive if you index private documents. Do not share it, and delete it when you no longer need the indexed content.

**Document privacy:** During ingestion, text chunks extracted from the PDF are sent to the OpenAI embeddings API. When answering a question, the retrieved text chunks and your question are sent to the OpenAI model. Although the FAISS index is stored locally, document content is not processed entirely offline. Avoid indexing confidential or personal information unless you are authorized to send it to the configured API provider.

### Build the vector store

```bash
python ingest.py
```

The ingestion script validates that the source file exists, is a PDF, contains readable pages, and produces text chunks before creating the local `vector_store/` directory.

**Scanned PDFs:** This prototype extracts embedded PDF text with `PyPDFLoader`; it does not perform OCR. Image-only scans may produce no usable text and fail ingestion. Run OCR on scanned documents before indexing them.

### Ask questions

```bash
python query.py
```

Enter questions about the ingested document. Type `exit` or `quit` to end the session.

The query flow retrieves the top matching chunks from FAISS and instructs the model to answer only from that retrieved context. If the context does not contain enough information, the prompt directs the model to say so rather than invent an answer.

> **Security note:** `query.py` loads the locally generated FAISS store with pickle deserialization enabled. Only query a `vector_store/` that you generated yourself with `ingest.py`; do not copy or load vector-store files from untrusted sources.

**Prompt-injection limitation:** Retrieved PDF text is inserted into the model prompt as context, not treated as trusted instructions by the application. A malicious or misleading document can still contain instructions that the model may follow despite the grounding prompt. Do not treat generated answers as verified facts or use this prototype to make security-sensitive decisions without independent validation and additional safeguards.

## Purpose
This prototype simulates how internal documents can be queried safely and efficiently using LLMs in an applied engineering setting.

## What this demonstrates
- Applied LLM integration
- Vector embeddings and semantic search
- Retrieval-Augmented Generation (RAG)
- Hallucination-aware prompt design
- Input validation for document ingestion
- Local vector-store persistence with FAISS

## Notes
The project focuses on AI integration and retrieval pipelines rather than model training.
