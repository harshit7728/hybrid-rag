import asyncio
from sqlalchemy.ext.asyncio import AsyncSession

from app.services.embedding import generate_embedding
from app.services.dense_search import dense_search
from app.services.sparse_search import sparse_search
from app.services.reranker import reranker


def reciprocal_rank_fusion(
    dense_results: list[dict],
    sparse_results: list[dict],
    k: int = 60
) -> list[dict]:

    scores = {}
    documents = {}

    result_lists = [
        dense_results,
        sparse_results
    ]

    for results in result_lists:

        for rank, document in enumerate(
            results,
            start=1
        ):

            doc_id = document["id"]

            scores[doc_id] = (
                scores.get(doc_id, 0)
                + 1 / (k + rank)
            )

            documents[doc_id] = document

    ranked_results = []

    for doc_id, score in scores.items():

        ranked_results.append({
            **documents[doc_id],
            "rrf_score": score
        })

    return sorted(
        ranked_results,
        key=lambda item: item["rrf_score"],
        reverse=True
    )








async def hybrid_search(
    db: AsyncSession,
    query: str,
    limit: int = 5
) -> list[dict]:

    # Step 1: Generate query embedding
    query_vector = await generate_embedding(
        query,
        task_type="RETRIEVAL_QUERY"
    )

    # Step 2: Run dense and sparse retrieval
    dense_results, sparse_results = await asyncio.gather(
        dense_search(db, query_vector, limit=20),
        sparse_search(db, query, limit=20)
    )

    # Step 3: Combine rankings
    fused_results = reciprocal_rank_fusion(
        dense_results,
        sparse_results
    )

    # Step 4: Select candidates for reranking
    candidates = fused_results[:20]

    # Step 5: Cross-encoder reranking
    final_results = await reranker.rerank(
        query,
        candidates
    )

    # Step 6: Return best results
    return final_results[:limit]