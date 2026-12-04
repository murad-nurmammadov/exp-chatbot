from pathlib import Path

from app.vectorstore import SessionVectorStore
from app.config import settings

store = SessionVectorStore(settings)

pdf_path = Path("data/sample.pdf")  # replace with a real PDF path

chunks_added = store.add_pdf("session-1", pdf_path.name, pdf_path.read_bytes())

print(f"Indexed {chunks_added} chunks into session-1")

# 1. search inside session-1 (should return matching chunks)
results = store.search("session-1", "What is this document about?", k=3)

print(f"\nsession-1 results: {len(results)}")
for doc in results:
    print(doc.metadata, "->", doc.page_content[:120].replace("\n", " "))

# 2. search inside session-2 (should return [] - proves session isolation)
other_results = store.search("session-2", "What is this document about?", k=3)
print(f"\nsession-2 results: {len(other_results)}")
