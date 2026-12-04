# 05 — LangGraph Workflow & Real-World Debugging Lessons

## 1. Core LangGraph Building Blocks

### State (`TypedDict`) & Reducers (`add_messages`)
Every node in a `StateGraph` receives the current state dictionary and returns a **partial dict** containing only the keys it wants to update:
```python
class RagState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    session_id: str
    needs_rag: bool
    expanded_queries: list[str]
    retrieved_docs: list[Document]
    reranked_docs: list[tuple[Document, float]]
```
- **Ordinary fields** (`needs_rag`, `expanded_queries`, etc.) are **overwritten** when a node returns a new value.
- **`Annotated[list[AnyMessage], add_messages]`** uses a **reducer**: returning `{"messages": [new_msg]}` **appends** to the existing message list instead of replacing it.

### Sessions for Free (`MemorySaver` + `thread_id`)
Compiling with `builder.compile(checkpointer=MemorySaver())` persists the graph's state in RAM, keyed by `config={"configurable": {"thread_id": session_id}}`.
- **Crucial gotcha**: `MemorySaver` persists the *entire* `RagState` across turns—not just `messages`! Always reset per-turn fields (`needs_rag: False`, `expanded_queries: []`, `retrieved_docs: []`, `reranked_docs: []`) in the input dict of `graph.ainvoke(...)` so Turn 1's retrieved chunks don't leak into Turn 2 when RAG is skipped.

### Conditional Edges & Structured Output
- **`add_conditional_edges("route_query", route_after_check, ...)`** branches the graph dynamically: skip straight to `generate` if `needs_rag` is `False`, or run `expand_query -> retrieve -> rerank -> generate` if `True`.
- **`.with_structured_output(ExpandedQueries)`** constrains Claude to return a validated Pydantic object (`queries: list[str]`) instead of unstructured text you'd have to parse with regex.
- **Factory function (`build_graph(settings, vectorstore, decisions)`)**: Injecting dependencies via closure avoids global state and makes FastAPI's `lifespan` initialization clean.

---

## 2. Debugging Lesson #1: Anthropic `thinking` Block Signature Mismatch

### What Happened
On Turn 2 (`used_rag=True`), `claude-haiku-5-5` returned a `thinking` block with a cryptographic `signature` inside `response.content`. On Turn 3 (`used_rag=False`), Anthropic rejected the request with:
```text
400 Invalid `signature` in `thinking` block...
The `system` prompt differs from the one this block was created with.
```

### Root Cause
1. Anthropic cryptographically binds `thinking` block signatures to the exact conversation prefix—**including the `SystemMessage`**.
2. In a RAG chatbot, the `SystemMessage` **changes every turn** depending on which PDF excerpts were retrieved (or whether RAG ran at all).
3. Saving the raw `AIMessage` (with its `thinking` block) into `MemorySaver` caused Turn 3 to replay Turn 2's signature under a different `SystemMessage`.
4. Additionally, `response.content` was a `list[dict]` (thinking + text blocks) instead of a plain `str`.

### The Fix
Strip thinking blocks before saving to conversation history by storing `AIMessage(content=response.text)`:
```python
response = await llm.ainvoke([SystemMessage(content=system_prompt), *state["messages"]])
return {"messages": [AIMessage(content=response.text)]}
```
This guarantees:
1. No stale `thinking` signatures are ever sent across turns with changing system prompts.
2. `result["messages"][-1].content` is always a clean `str` for FastAPI and Gradio.

---

## 3. Debugging Lesson #2: Reading Python & LangGraph Tracebacks

When we saw:
```text
langgraph.errors.InvalidUpdateError: Expected dict, got {False, 'needs_rag'}
During task with name 'route_query'
```
Reading the **last two lines first** immediately pinpoints the bug:
1. `During task with name 'route_query'` → exact node where it happened.
2. `{False, 'needs_rag'}` → curly braces with a **comma** instead of a **colon** is a Python `set`, not a `dict` (`{"needs_rag", needs_rag}` instead of `{"needs_rag": needs_rag}`).
