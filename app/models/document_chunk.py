from sqlalchemy import (
    Integer,String,Text,Computed,Index
)

from sqlalchemy.orm import (Mapped,mapped_column)

from sqlalchemy.dialects.postgresql import TSVECTOR

from pgvector.sqlalchemy import Vector

from app.db.base import Base

class DocumentChunk(Base):
    __tablename__="document_chunks"

    id:Mapped[int]=mapped_column(Integer,primary_key=True)

    document_id:Mapped[str]=mapped_column(String(255),nullable=False,index=True)

    content:Mapped[str]=mapped_column(Text,nullable=False)

    embedding=mapped_column(Vector(3072),nullable=False)

    content_tsv:Mapped[str]=mapped_column(TSVECTOR,Computed("to_tsvector('english',coalesce(content,''))",persisted=True ) )

    __table_args__=(
        Index(
            "ix_document_chunks_content_tsv","content_tsv",postgres_using="gin"
        ),
    )



