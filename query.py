import os
import pickle
from pathlib import Path

from dotenv import load_dotenv

from langchain_openai import OpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
VECTOR_STORE_PATH = BASE_DIR / "vector_store"
REQUIRED_VECTOR_STORE_FILES = ("index.faiss", "index.pkl")
RETRIEVAL_K = 4


def build_prompt(context: str, question: str) -> str:
    """Build a grounded prompt for retrieval-augmented answers."""
    return f"""
You are an assistant answering questions using ONLY the context below.
If the answer is not available in the context, say that the context does not contain enough information.

Context:
{context}

Question:
{question}

Answer:
"""


def ask_question(question: str) -> str:
    """Retrieve relevant document chunks and generate a context-grounded answer."""
    if not isinstance(question, str):
        raise TypeError("Question must be a string.")

    cleaned_question = question.strip()
    if not cleaned_question:
        return "Please enter a question."

    missing_store_files = [
        filename
        for filename in REQUIRED_VECTOR_STORE_FILES
        if not (VECTOR_STORE_PATH / filename).is_file()
    ]
    if not VECTOR_STORE_PATH.is_dir() or missing_store_files:
        raise FileNotFoundError(
            f"Vector store at '{VECTOR_STORE_PATH}' is missing or incomplete. "
            "Run 'python ingest.py' before querying."
        )

    empty_store_files = [
        filename
        for filename in REQUIRED_VECTOR_STORE_FILES
        if (VECTOR_STORE_PATH / filename).stat().st_size == 0
    ]
    if empty_store_files:
        raise ValueError(
            f"Vector store at '{VECTOR_STORE_PATH}' contains empty index files: "
            f"{', '.join(empty_store_files)}. Run 'python ingest.py' to rebuild it."
        )

    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "OPENAI_API_KEY is not configured. Copy .env.example to .env "
            "and add your OpenAI API key before querying."
        )

    embeddings = OpenAIEmbeddings()
    try:
        vector_store = FAISS.load_local(
            str(VECTOR_STORE_PATH),
            embeddings,
            # FAISS metadata uses pickle; load only indexes generated locally
            # from trusted sources. File existence checks do not establish trust.
            allow_dangerous_deserialization=True
        )
    except (OSError, EOFError, RuntimeError, ValueError, pickle.UnpicklingError) as error:
        raise ValueError(
            "Vector store could not be loaded. It may be corrupted or incompatible; "
            "run 'python ingest.py' to rebuild it."
        ) from error

    docs = vector_store.similarity_search(cleaned_question, k=RETRIEVAL_K)
    context_parts = [
        doc.page_content.strip()
        for doc in docs
        if doc.page_content and doc.page_content.strip()
    ]
    if not context_parts:
        return "No relevant document context was found for that question."

    context = "\n\n".join(context_parts)

    llm = OpenAI(temperature=0)
    prompt = build_prompt(context, cleaned_question)

    return llm.invoke(prompt)


if __name__ == "__main__":
    while True:
        try:
            q = input("Ask a question (or 'exit'): ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if q.strip().lower() in {"exit", "quit"}:
            break

        try:
            answer = ask_question(q)
        except KeyboardInterrupt:
            print()
            break
        except (FileNotFoundError, EnvironmentError, ValueError) as error:
            print(f"\nSetup error: {error}\n")
            continue

        print("\nAnswer:", answer, "\n")
