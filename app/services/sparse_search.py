from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document_chunk import DocumentChunk


async def sparse_search(
    db: AsyncSession,
    query: str,
    limit: int = 20
) -> list[dict]:

    search_query = func.websearch_to_tsquery(
        "english",
        query
    )

    rank = func.ts_rank_cd(
        DocumentChunk.content_tsv,
        search_query
    )

    statement = (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            DocumentChunk.content,
            rank.label("score")
        )
        .where(
            DocumentChunk.content_tsv.op("@@")(
                search_query
            )
        )
        .order_by(rank.desc())
        .limit(limit)
    )

    result = await db.execute(statement)

    rows = result.all()

    return [
        {
            "id": row.id,
            "document_id": row.document_id,
            "content": row.content,
            "score": float(row.score)
        }
        for row in rows
    ]