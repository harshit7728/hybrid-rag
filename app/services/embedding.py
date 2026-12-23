from google import genai

from app.core.config import settings


client = genai.Client(
    api_key=settings.GEMINI_API_KEY
)


async def generate_embedding(
    text: str,
    task_type: str = "RETRIEVAL_QUERY"
) -> list[float]:

    response = await client.aio.models.embed_content(
        model=settings.GEMINI_EMBEDDING_MODEL,
        contents=text,
        config={
            "task_type": task_type,
            "output_dimensionality": 3072
        }
    )

    return response.embeddings[0].values
