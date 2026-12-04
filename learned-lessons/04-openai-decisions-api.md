# 04 — OpenAI Decisions API (`gpt-6-luna`)

## 1. Why Use the Decisions API Instead of a Chat LLM?

Traditional chat endpoints generate free-form tokens one by one—even when you only need a `True`/`False` routing decision or a relevance score.

OpenAI's **Decisions API** (`gpt-6-luna`) is purpose-built for fast, structured classification, routing, and scoring:
- Evaluates input against developer-defined questions and returns **typed probabilities/scores** rather than generated prose (`output_tokens = 0`).
- Much lower latency (~10× faster than generation models), making it ideal for hot-path middleware like RAG routing and chunk reranking.

### The Three Question Primitives
1. **`Predicate`**: Evaluates whether a condition is true or false, returning a probability in `[0.0, 1.0]`.
   - *Our use case*: `should_use_rag()` — does the user's question require looking up uploaded PDFs?
2. **`Score`**: Rates an input against an ordered list of `Level` rubrics (indexed `0, 1, 2, ...`) and returns a continuous probability-weighted average float.
   - *Our use case*: `rerank_documents()` — score each retrieved PDF chunk from `0` (*Irrelevant*) to `3` (*Directly Answers*) and sort descending.
3. **`Choice`**: Picks one option from a fixed, unordered set of labeled categories (great for intent classification or multi-way routing).

---

## 2. Official `openai` SDK vs. `langchain-openai`

Both support the Decisions API:
- **Official `openai` SDK (`AsyncOpenAI`)**: Calls `client.decisions.create(...)` directly. Best when you want zero framework abstraction or day-0 access to brand-new API features.
- **`langchain_openai.decisions.OpenAIDecisions`** (`langchain-openai >= 1.7.0`): Wraps the Decisions API as a native LangChain **`Runnable`**.

### Why We Chose `OpenAIDecisions`
1. **Native `.ainvoke()` and `.abatch()`**: For reranking 10 retrieved chunks, `await self.decisions.abatch(requests)` runs all 10 scoring requests **concurrently** without writing `asyncio.gather` boilerplate manually.
2. **Typed Pydantic inputs & outputs**: `Predicate(...)`, `Score(levels=[Level(...)])`, `response.predicates["needs_rag"].probability`, and `response.scores["relevance"].score`.
3. **Ecosystem integration**: Works seamlessly with LangGraph and LangSmith tracing, and keeps our dependencies consistent (`langchain-openai` is already installed for embeddings).

---

## 3. Tuning Tips
- **Thresholding (`rag_threshold`)**: Returning `(prob >= threshold, prob)` lets you inspect raw probabilities during testing and adjust `rag_threshold` in `config.py` without changing code.
- **Rubric clarity**: For `Score` questions, giving each `Level` both a `label` and a concise `description` produces much more consistent reranking scores than bare labels alone.
