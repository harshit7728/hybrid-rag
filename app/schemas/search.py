from pydantic import BaseModel, Field


class SearchRequest(BaseModel):

    query: str = Field(
        min_length=2,
        max_length=2000
    )

    limit: int = Field(
        default=5,
        ge=1,
        le=20
    )


class SearchResult(BaseModel):

    id: int

    document_id: str

    content: str

    rrf_score: float

    rerank_score: float


class SearchResponse(BaseModel):

    query: str

    total: int

    results: list[SearchResult]