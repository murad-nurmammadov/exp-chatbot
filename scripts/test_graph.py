import asyncio

from langchain_core.messages import HumanMessage

from app.config import settings
from app.decisions import DecisionClient
from app.graph import build_graph
from app.vectorstore import SessionVectorStore


async def main() -> None:
    store = SessionVectorStore(settings)
    decisions = DecisionClient(settings)
    graph = build_graph(settings, store, decisions)

    session_id = "session-1"  # already has sample.pdf indexed in Chroma!
    config = {"configurable": {"thread_id": session_id}}

    turns = [
        "Hi! My name is Murad.",
        "How does scaled dot-product attention work in the paper?",
        "What was my name again?",
    ]

    for msg in turns:
        result = await graph.ainvoke(
            {
                "messages": [HumanMessage(content=msg)],
                "session_id": session_id,
                # Reset per-turn fields so stale RAG data doesn't carry over
                "needs_rag": False,
                "expanded_queries": [],
                "retrieved_docs": [],
                "reranked_docs": [],
            },
            config=config,
        )
        print(f"\nUSER: {msg}")
        print(f"  used_rag={result['needs_rag']} | queries={result['expanded_queries']}")
        print(f"  sources={[(d.metadata['page'], round(s, 2)) for d, s in result['reranked_docs']]}")
        print(f"ASSISTANT: {result['messages'][-1].content[:300]}")


asyncio.run(main())