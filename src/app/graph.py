"""Graph Structure:

1. decide if answer needs RAG
2.
- if so:
    2.1 expand the query;
    2.2 retrieve and deduplicate chunks from ChromaDB;
    2.3 rerank retrieved chunks
    2.4 generate answer
- if not:
    2.1 generate answer

"""

import asyncio

from app.config import Settings
from app.vectorstore import SessionVectorStore
from app.decisions import DecisionClient

from typing import TypedDict, Annotated
from pydantic import BaseModel, Field

from langchain_core.documents import Document
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, AIMessage

from langchain_anthropic import ChatAnthropic

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages


class RagState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    session_id: str
    needs_rag: bool
    expanded_queries: list[str]
    retrieved_docs: list[Document]
    reranked_docs: list[tuple[Document, float]]


class ExpandedQueries(BaseModel):
    queries: list[str] = Field(
        description="2 to 3 concise, standalone search queries derived from the user's question."
    )


def _format_recent_history(messages: list[AnyMessage], limit: int = 4) -> str:
    prior = messages[:-1][-limit:]
    return "\n".join(f"{m.type}: {m.content}" for m in prior)


def build_graph(
    settings: Settings,
    vectorstore: SessionVectorStore,  # repository pattern ?
    decisions: DecisionClient,  # adatper pattern ?
):
    llm = ChatAnthropic(model=settings.chat_model, api_key=settings.anthropic_api_key)

    query_expander_llm = llm.with_structured_output(ExpandedQueries)

    # node-1: decide whether this turn needs RAG
    async def route_query(state: RagState) -> dict:
        if not await asyncio.to_thread(vectorstore.has_documents, state["session_id"]):
            return {"needs_rag": False}

        latest_query = str(state["messages"][-1].content)
        recent_context = _format_recent_history(state["messages"])
        needs_rag, _prob = await decisions.should_use_rag(latest_query, recent_context)

        return {"needs_rag": needs_rag}

    # node-2: rewrite and expand the query for better vector search
    async def expand_query(state: RagState) -> dict:
        latest_query = str(state["messages"][-1].content)
        recent_context = _format_recent_history(state["messages"])
        prompt = (
            "Rewrite the user's latest question into 2 to 3 standalone search queries "
            "for retrieving relevant excerpts from their uploaded PDF documents. "
            "Resolve any pronouns using the recent conversation.\n\n"
            f"Recent conversation:\n{recent_context or '(none)'}\n\n"
            f"Latest question:\n{latest_query}"
        )
        result: ExpandedQueries = await query_expander_llm.ainvoke(
            [HumanMessage(content=prompt)]
        )
        return {"expanded_queries": result.queries}

    # node-3: retrieve & deduplicate chunks from ChromaDB
    async def retrieve(state: RagState) -> dict:
        seen: set[tuple[str, int, str]] = set()
        unique_docs: list[Document] = []
        for q in state["expanded_queries"]:
            docs = await asyncio.to_thread(
                vectorstore.search,
                state["session_id"],
                q,
                settings.top_k_retrieve,
            )
            for doc in docs:
                key = (
                    str(doc.metadata.get("filename", "")),
                    int(doc.metadata.get("page", 0)),
                    doc.page_content,
                )
                if key not in seen:
                    seen.add(key)
                    unique_docs.append(doc)
        return {"retrieved_docs": unique_docs}

    # node-4: rerank retrieved chunks via OpenAI Decisions API
    async def rerank(state: RagState) -> dict:
        if not state["retrieved_docs"]:
            return {"reranked_docs": []}
        latest_query = str(state["messages"][-1].content)
        ranked = await decisions.rerank_documents(
            latest_query,
            state["retrieved_docs"],
            top_k=settings.top_k_rerank,
        )
        return {"reranked_docs": ranked}

    # node-5: generate final answer with Claude
    async def generate(state: RagState) -> dict:
        if state["reranked_docs"]:
            context_blocks = [
                f"[Source: {doc.metadata['filename']}, p. {doc.metadata['page']}]\n{doc.page_content}"
                for doc, _score in state["reranked_docs"]
            ]
            system_prompt = (
                "You are a helpful assistant. Answer the user's question using the "
                "document excerpts below. Cite sources like (filename, p. X). "
                "If the excerpts don't contain the answer, say so honestly.\n\n"
                + "\n\n---\n\n".join(context_blocks)
            )
        else:
            system_prompt = "You are a helpful assistant."
        response = await llm.ainvoke(
            [SystemMessage(content=system_prompt), *state["messages"]]
        )
        return {"messages": [AIMessage(content=response.text)]}

    # routing function for the conditional edge
    def route_after_check(state: RagState) -> str:
        return "expand_query" if state["needs_rag"] else "generate"

    # assembling and compiling the graph
    builder = StateGraph(RagState)
    builder.add_node("route_query", route_query)
    builder.add_node("expand_query", expand_query)
    builder.add_node("retrieve", retrieve)
    builder.add_node("rerank", rerank)
    builder.add_node("generate", generate)
    builder.add_edge(START, "route_query")
    builder.add_conditional_edges(
        "route_query",
        route_after_check,
        {"expand_query": "expand_query", "generate": "generate"},
    )
    builder.add_edge("expand_query", "retrieve")
    builder.add_edge("retrieve", "rerank")
    builder.add_edge("rerank", "generate")
    builder.add_edge("generate", END)

    # InMemorySaver stores graph state in RAM keyed by `thread_id` (= session_id)
    return builder.compile(checkpointer=InMemorySaver())
