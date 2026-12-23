from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document_chunk import DocumentChunk
from app.services.document_parser import extract_pdf_text
from app.services.chunking import DocumentChunker
from app.services.embedding import generate_embedding


chunker = DocumentChunker(
    chunk_size=1000,
    chunk_overlap=150
)


async def ingest_pdf(
    db: AsyncSession,
    file_bytes: bytes
) -> dict:

    # Step 1: Extract PDF text
    text = extract_pdf_text(file_bytes)

    if not text.strip():
        raise ValueError(
            "No extractable text found in PDF."
        )

    # Step 2: Split text into chunks
    chunks = chunker.split_document(text)

    if not chunks:
        raise ValueError("No document chunks generated.")

    # Step 3: Generate document ID
    document_id = str(uuid4())

    # Step 4: Generate embeddings
    embeddings = []

    for chunk in chunks:

        vector = await generate_embedding(
            chunk,
            task_type="RETRIEVAL_DOCUMENT"
        )

        embeddings.append(vector)

    # Step 5: Prepare database records
    records = []

    for chunk, embedding in zip(chunks, embeddings):

        records.append(
            DocumentChunk(
                document_id=document_id,
                content=chunk,
                embedding=embedding
            )
        )

    # Step 6: Insert records
    try:
        db.add_all(records)
        await db.commit()

    except Exception:
        await db.rollback()
        raise

    return {
        "document_id": document_id,
        "total_chunks": len(chunks),
        "status": "success"
    }