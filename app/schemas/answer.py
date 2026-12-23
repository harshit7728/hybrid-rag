from pydantic import BaseModel, Field


class AskRequest(BaseModel):

    question: str = Field(
        min_length=2,
        max_length=2000
    )

    limit: int = Field(
        default=5,
        ge=1,
        le=10
    )


class SourceReference(BaseModel):

    document_id: str

    filename: str

    # page_number: int


class AskResponse(BaseModel):

    question: str

    answer: str

    sources: list[SourceReference]