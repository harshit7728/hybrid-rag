from google import genai

from app.core.config import settings
from app.services.prompts import (
    RAG_SYSTEM_PROMPT,
    build_rag_prompt
)


client = genai.Client(
    api_key=settings.GEMINI_API_KEY
)


async def generate_rag_answer(
    question: str,
    context: str
) -> str:

    prompt = build_rag_prompt(
        question=question,
        context=context
    )

    response = await client.aio.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=prompt,
        config={
            "system_instruction": RAG_SYSTEM_PROMPT,
            "temperature": 0.2
        }
    )

    return response.text or ""