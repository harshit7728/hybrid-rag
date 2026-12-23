import asyncio

from sentence_transformers import CrossEncoder


class DocumentReranker:

    def __init__(self):

        self.model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

    def _predict(
        self,
        query: str,
        documents: list[dict]
    ) -> list[dict]:

        pairs = [
            (query, document["content"])
            for document in documents
        ]

        scores = self.model.predict(pairs)

        ranked = []

        for document, score in zip(
            documents,
            scores
        ):

            ranked.append({
                **document,
                "rerank_score": float(score)
            })

        return sorted(
            ranked,
            key=lambda item: item["rerank_score"],
            reverse=True
        )

    async def rerank(
        self,
        query: str,
        documents: list[dict]
    ) -> list[dict]:

        return await asyncio.to_thread(
            self._predict,
            query,
            documents
        )


reranker = DocumentReranker()