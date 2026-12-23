import asyncio

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import (
    get_db,
    AsyncSessionLocal
)

from app.schemas.search import (
    SearchRequest,
    SearchResponse,
    SearchResult
)

from app.services.embedding import generate_embedding
from app.services.dense_search import dense_search
from app.services.sparse_search import sparse_search
from app.services.hybrid_search import reciprocal_rank_fusion
from app.services.reranker import reranker


router = APIRouter(
    prefix="/search",
    tags=["Hybrid Search"]
)


@router.post("/", response_model=SearchResponse)
async def search_documents(
    payload: SearchRequest,
    db: AsyncSession = Depends(get_db)
):

    query = payload.query

    # 1. Generate query embedding
    query_vector = await generate_embedding(
        query,
        task_type="RETRIEVAL_QUERY"
    )

    # 2. Search with separate database sessions
    async def run_dense():
        async with AsyncSessionLocal() as session:
            return await dense_search(
                session,
                query_vector,
                limit=20
            )

    async def run_sparse():
        async with AsyncSessionLocal() as session:
            return await sparse_search(
                session,
                query,
                limit=20
            )

    dense_results, sparse_results = await asyncio.gather(
        run_dense(),
        run_sparse()
    )

    # 3. RRF
    fused_results = reciprocal_rank_fusion(
        dense_results,
        sparse_results
    )

    # 4. Rerank candidates
    candidates = fused_results[:20]

    ranked_results = await reranker.rerank(
        query,
        candidates
    )

    # 5. Return final results
    final_results = [
        SearchResult(
            id=item["id"],
            document_id=item["document_id"],
            content=item["content"],
            rrf_score=item["rrf_score"],
            rerank_score=item["rerank_score"]
        )
        for item in ranked_results[:payload.limit]
    ]

    return SearchResponse(
        query=query,
        total=len(final_results),
        results=final_results
    )