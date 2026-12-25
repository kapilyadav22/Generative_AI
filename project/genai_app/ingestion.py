from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_DOCS_DIR = Path(__file__).resolve().parent.parent.parent / "generativeai" / "documents"


def load_documents_from_dir(docs_dir: Path | str = DEFAULT_DOCS_DIR) -> List[Document]:
    """Load .txt, .md, and optionally .pdf files from a directory with source metadata."""
    directory = Path(docs_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Documents directory not found: {directory}")

    documents: List[Document] = []
    for file_path in sorted(directory.iterdir()):
        if not file_path.is_file():
            continue
        suffix = file_path.suffix.lower()
        if suffix in {".txt", ".md"}:
            text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": str(file_path), "filename": file_path.name},
                    )
                )
        elif suffix == ".pdf":
            try:
                from pypdf import PdfReader  # optional dependency

                reader = PdfReader(str(file_path))
                for page_idx, page in enumerate(reader.pages):
                    page_text = (page.extract_text() or "").strip()
                    if page_text:
                        documents.append(
                            Document(
                                page_content=page_text,
                                metadata={
                                    "source": str(file_path),
                                    "filename": file_path.name,
                                    "page": page_idx + 1,
                                },
                            )
                        )
            except ImportError:
                # pypdf is optional; skip PDFs gracefully in minimal environments
                continue

    return documents


def load_and_split_documents(
    docs_dir: Path | str = DEFAULT_DOCS_DIR,
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 60,
) -> List[Document]:
    """Load documents and split them into overlapping chunks while preserving metadata."""
    raw_docs = load_documents_from_dir(docs_dir)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = idx
    return chunks
