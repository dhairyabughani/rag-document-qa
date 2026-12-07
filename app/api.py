"""FastAPI service: upload documents and ask questions."""
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from .pipeline import RAGPipeline

app = FastAPI(title="RAG Document Q&A", version="1.0")
pipeline = RAGPipeline()


class Query(BaseModel):
    question: str
    top_k: int = 5
    mode: str = "hybrid_rerank"  # bm25 | dense | hybrid | hybrid_rerank


@app.get("/health")
def health():
    return {"status": "ok", "documents": pipeline.documents}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".pdf", ".txt", ".md"}:
        raise HTTPException(400, "Only .pdf, .txt and .md files are supported")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(file.filename).name
        with path.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        n = pipeline.ingest(path)
    return {"file": file.filename, "chunks_indexed": n}


@app.post("/ask")
def ask(q: Query):
    if q.mode not in {"bm25", "dense", "hybrid", "hybrid_rerank"}:
        raise HTTPException(400, "Invalid mode")
    return pipeline.ask(q.question, top_k=q.top_k, mode=q.mode)
