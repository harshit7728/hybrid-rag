from fastapi import FastAPI

from app.api.routes.documents import router as documents_router
from app.api.routes.search import router as search_router
from app.api.routes.ask import router as ask_router


app = FastAPI(
    title="Production RAG API",
    version="1.0.0"
)

app.include_router(documents_router)
app.include_router(search_router)
app.include_router(ask_router)


@app.get("/")
async def root():

    return {
        "message": "Production RAG API is running"
    }