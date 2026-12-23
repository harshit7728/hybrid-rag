import asyncio

from fastapi import APIRouter, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import AsyncSessionLocal

from app.schemas.answer import (
    AskRequest,
    AskResponse,
    SourceReference
)

from app.services.embedding import generate_embedding
from app.services.dense_search import dense_search
from app.services.sparse_search import sparse_search

from app.services.hybrid_search import reciprocal_rank_fusion

from app.services.reranker import reranker
from app.services.context_builder import build_context
from app.services.generation import generate_rag_answer


router = APIRouter(
    prefix="/rag",
    tags=["RAG"]
)


@router.post("/ask", response_model=AskResponse)
async def ask_question(
    payload: AskRequest
):

    question = payload.question

    try:

        # Step 1: Generate query embedding
        query_vector = await generate_embedding(
            question,
            task_type="RETRIEVAL_QUERY"
        )

        # Step 2: Dense and sparse retrieval
        async def run_dense():
            async with AsyncSessionLocal() as db:
                return await dense_search(
                    db,
                    query_vector,
                    limit=20
                )

        async def run_sparse():
            async with AsyncSessionLocal() as db:
                return await sparse_search(
                    db,
                    question,
                    limit=20
                )

        dense_results, sparse_results = await asyncio.gather(
            run_dense(),
            run_sparse()
        )

        # Step 3: Combine results using RRF
        fused_results = reciprocal_rank_fusion(
            dense_results,
            sparse_results
        )

        # Step 4: Handle empty retrieval
        if not fused_results:

            return AskResponse(
                question=question,
                answer=(
                    "I could not find relevant information "
                    "in the uploaded documents."
                ),
                sources=[]
            )

        # Step 5: Rerank candidates
        candidates = fused_results[:20]

        ranked_results = await reranker.rerank(
            question,
            candidates
        )

        selected_results = ranked_results[:payload.limit]

        # Step 6: Build context
        context = build_context(
            selected_results
        )

        # Step 7: Generate answer
        answer = await generate_rag_answer(
            question=question,
            context=context
        )

        # Step 8: Prepare source references
        sources = []
        seen = set()

        for item in selected_results:

            key = (
                item["document_id"],
                # item["page_number"]
            )

            if key in seen:
                continue

            seen.add(key)

            sources.append(
                SourceReference(
                    document_id=item["document_id"],
                    filename=item["filename"],
                    # page_number=item["page_number"]
                )
            )

        return AskResponse(
            question=question,
            answer=answer,
            sources=sources
        )

    except Exception as exc:

        # Log the exception in production rather than
        # exposing internal error details to the client.
        raise HTTPException(
            status_code=500,
            detail="Unable to process your question."
        ) from exc