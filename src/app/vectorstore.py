import io

import chromadb

from pypdf import PdfReader

from langchain_core.documents import Document

from langchain_chroma import Chroma
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings


# Wrapping external infrastructure (ChromaDB, embeddings, PDF parsing) behind
# a small class like `SessionVectorStore` is a very standard best practice (often
# called the Repository or Adapter pattern).

# The Repository pattern abstracts data storage so your app treats databases like
# simple in-memory collections, while the Adapter pattern acts as a translator allowing
# two incompatible interfaces or systems to work together


class SessionVectorStore:
    def __init__(self, settings: Settings) -> None:
        self.embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.openai_api_key,
        )
        # self.client = chromadb.EphemeralClient()
        self.client = chromadb.PersistentClient(path=settings.chroma_dir)
        self.store = Chroma(
            client=self.client,
            collection_name="session_docs",
            embedding_function=self.embeddings,
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

    def add_pdf(self, session_id: str, filename: str, pdf_bytes: bytes) -> int:
        reader = PdfReader(io.BytesIO(pdf_bytes))

        page_docs: list[Document] = []

        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            page_docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "session_id": session_id,
                        "filename": filename,
                        "page": page_num,
                    },
                )
            )

        if not page_docs:
            raise ValueError("No extractable text found in PDF.")

        chunks = self.splitter.split_documents(page_docs)
        self.store.add_documents(chunks)

        return len(chunks)

    def has_documents(self, session_id: str) -> bool:
        result = self.store.get(where={"session_id": session_id}, limit=1)
        return len(result["ids"]) > 0

    def search(self, session_id: str, query: str, k: int) -> list[Document]:
        if not self.has_documents(session_id):
            return []
        return self.store.similarity_search(
            query=query, k=k, filter={"session_id": session_id}
        )
