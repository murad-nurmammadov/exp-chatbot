from langchain_core.documents import Document

from langchain_openai.decisions import OpenAIDecisions, Level, Score, Predicate

from app.config import Settings

RELEVANCE_SCORE_QUESTION = Score(
    instructions=(
        "Rate how relevant and useful this document excerpt is "
        "for answering the user's question."
    ),
    levels=[
        Level(label="Irrelevant", description="Unrelated to the question."),
        Level(
            label="Slightly Relevant",
            description="Mentions related terms but does not help answer.",
        ),
        Level(
            label="Relevant",
            description="Provides useful context or partial information.",
        ),
        Level(
            label="Directly Answers",
            description="Contains the exact facts needed to answer the question.",
        ),
    ],
)


class DecisionClient:
    def __init__(self, settings: Settings) -> None:
        self.decisions = OpenAIDecisions(
            model=settings.decision_model, api_key=settings.openai_api_key
        )
        self.rag_threshold = settings.rag_threshold

    async def should_use_rag(
        self, query: str, recent_context: str = ""
    ) -> tuple[bool, float]:
        prompt_input = (
            f"Recent conversation:\n{recent_context}\n\nLatest user message:\n{query}"
            if recent_context
            else f"Latest user message:\n{query}"
        )

        response = await self.decisions.ainvoke(
            {
                "input": prompt_input,
                "questions": {
                    "needs_rag": Predicate(
                        instructions=(
                            "Does the user's latest message ask for information that "
                            "likely requires looking up their uploaded PDF documents "
                            "(as opposed to greetings, chit-chat, or general questions "
                            "unrelated to uploaded files)? Return True if document "
                            "lookup is needed."
                        )
                    )
                },
            }
        )

        prob = response.predicates["needs_rag"].probability

        return prob >= self.rag_threshold, prob

    async def rerank_documents(
        self, query: str, docs: list[Document], top_k: int
    ) -> list[tuple[Document, float]]:
        if not docs:
            return []

        requests = [
            {
                "input": f"User question:\n{query}\n\nDocument excerpt:\n{doc.page_content}",
                "questions": {"relevance": RELEVANCE_SCORE_QUESTION},
            }
            for doc in docs
        ]

        responses = await self.decisions.abatch(requests)

        scored = [
            (doc, resp.scores["relevance"].score) for doc, resp in zip(docs, responses)
        ]

        ranked = sorted(scored, key=lambda item: item[1], reverse=True)

        return ranked[:top_k]
