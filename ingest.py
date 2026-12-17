import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE = BASE_DIR / "data" / "sample_docs.pdf"
VECTOR_STORE_PATH = BASE_DIR / "vector_store"


def ingest_documents(source_path: str | Path = DEFAULT_SOURCE) -> None:
    """Load a PDF, chunk it, embed it, and persist a FAISS vector store."""
    source_path = Path(source_path)

    if not source_path.is_file():
        raise FileNotFoundError(
            f"Source document is missing or is not a file: {source_path}. "
            "Add the PDF before running ingestion."
        )

    if source_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF source document, got: {source_path.name}")

    if source_path.stat().st_size == 0:
        raise ValueError(f"Source PDF is empty: {source_path}")

    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "OPENAI_API_KEY is not configured. Copy .env.example to .env "
            "and add your OpenAI API key before running ingestion."
        )

    loader = PyPDFLoader(str(source_path))
    documents = loader.load()
    if not documents:
        raise ValueError(f"No readable pages were found in {source_path}.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
    )
    chunks = [
        chunk for chunk in splitter.split_documents(documents)
        if chunk.page_content and chunk.page_content.strip()
    ]
    if not chunks:
        raise ValueError(f"No non-empty text chunks could be created from {source_path}.")

    embeddings = OpenAIEmbeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(str(VECTOR_STORE_PATH))

    print(
        f"Ingested {len(documents)} page(s) into {len(chunks)} chunk(s) "
        f"and saved the vector store to '{VECTOR_STORE_PATH}'."
    )


if __name__ == "__main__":
    try:
        ingest_documents()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (FileNotFoundError, ValueError, EnvironmentError) as error:
        raise SystemExit(f"Ingestion setup error: {error}") from error
