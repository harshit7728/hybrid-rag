from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document_chunk import DocumentChunk


async def dense_search(
    db: AsyncSession,
    query_vector: list[float],
    limit: int = 20
) -> list[dict]:

    distance = DocumentChunk.embedding.cosine_distance(
        query_vector
    )

    statement = (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            DocumentChunk.content,
            distance.label("distance")
        )
        .order_by(distance.asc())
        .limit(limit)
    )

    result = await db.execute(statement)

    rows = result.all()

    return [
        {
            "id": row.id,
            "document_id": row.document_id,
            "content": row.content,
            "score": float(row.distance)
        }
        for row in rows
    ]
