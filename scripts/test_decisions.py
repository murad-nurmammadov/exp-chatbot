import asyncio

from app.config import settings
from app.decisions import DecisionClient
from app.vectorstore import SessionVectorStore


async def main() -> None:
    decisions = DecisionClient(settings)
    store = SessionVectorStore(settings)

    # 1. Test predicate routing
    for msg in [
        "Hi, how are you?",
        "What is scaled dot-product attention in the paper?",
    ]:
        needs_rag, prob = await decisions.should_use_rag(msg)
        print(f"Query: {msg!r} -> needs_rag={needs_rag} (prob={prob:.3f})")

    # 2. Test score reranking against already-indexed chunks in session-1
    query = "How is scaled dot-product attention computed?"
    docs = store.search("session-1", query, k=5)
    ranked = await decisions.rerank_documents(query, docs, top_k=3)

    print("\nTop reranked chunks:")
    for doc, score in ranked:
        print(
            f"score={score:.3f} | p.{doc.metadata['page']} | {doc.page_content[:100].replace(chr(10), ' ')}"
        )


asyncio.run(main())
