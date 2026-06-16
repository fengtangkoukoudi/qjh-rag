"""FastAPI application for BigDoc RAG system."""

import asyncio
import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Any, Optional

from fastapi import FastAPI, HTTPException, Request, status, UploadFile, File, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import Config
from pipeline.offline_pipeline import OfflinePipeline
from pipeline.online_pipeline import OnlinePipeline
from models import QueryRequest, AnswerResponse


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('bigdoc_rag.log', encoding='utf-8')
    ]
)

logger = logging.getLogger(__name__)


UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


config = Config()

offline_pipeline: OfflinePipeline = None
online_pipeline: OnlinePipeline = None

# In-memory task status store for async ingestion
_ingest_tasks: Dict[str, Dict[str, Any]] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan for pipeline initialization."""
    global offline_pipeline, online_pipeline

    logger.info("Starting BigDoc RAG API server...")

    try:
        offline_pipeline = OfflinePipeline(config)
        logger.info("Offline pipeline initialized")
    except Exception as e:
        logger.error(f"Failed to initialize offline pipeline: {e}")

    try:
        online_pipeline = OnlinePipeline(config)
        logger.info("Online pipeline initialized")
    except Exception as e:
        logger.error(f"Failed to initialize online pipeline: {e}")

    yield

    logger.info("Shutting down BigDoc RAG API server...")


app = FastAPI(
    title="BigDoc RAG API",
    description="RAG system for processing and querying large PDF documents",
    version="1.0.0",
    lifespan=lifespan,
)


class IngestRequest(BaseModel):
    pdf_path: str = Field(..., description="Path to the PDF file to ingest")


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler for unhandled exceptions."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": "Internal server error",
            "error": str(exc),
            "path": str(request.url.path)
        }
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handler for HTTP exceptions."""
    logger.warning(f"HTTP exception: {exc.status_code} - {exc.detail}")

    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "path": str(request.url.path)}
    )


@app.get("/")
async def root():
    """Root endpoint - serve the frontend."""
    from fastapi.responses import FileResponse
    return FileResponse("frontend/index.html")


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Upload a PDF file to the server.

    Args:
        file: Uploaded PDF file

    Returns:
        Dictionary with file path information
    """
    if not file.filename.endswith('.pdf'):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are supported"
        )

    file_id = str(uuid.uuid4())
    file_path = UPLOAD_DIR / f"{file_id}_{file.filename}"

    try:
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)

        logger.info(f"File uploaded: {file_path}")

        return {
            "file_path": str(file_path.absolute()),
            "filename": file.filename,
            "file_id": file_id
        }
    except Exception as e:
        logger.error(f"Failed to upload file: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to upload file: {e}"
        )


@app.get("/health")
async def health_check():
    """Health check endpoint to verify pipeline status."""
    if not online_pipeline:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Online pipeline not initialized"
        )

    health_status = await online_pipeline.health_check()
    return health_status


async def _run_ingest(task_id: str, pdf_path: str):
    """Run ingestion in background and update task status."""
    global _ingest_tasks

    if not offline_pipeline:
        _ingest_tasks[task_id] = {
            "status": "failed",
            "error": "Offline pipeline not initialized",
        }
        return

    try:
        result = offline_pipeline.run(pdf_path)
        _ingest_tasks[task_id] = {
            "status": result.get("status", "completed"),
            "result": result,
        }
    except FileNotFoundError as e:
        _ingest_tasks[task_id] = {"status": "failed", "error": f"File not found: {e}"}
    except ValueError as e:
        _ingest_tasks[task_id] = {"status": "failed", "error": f"Invalid document: {e}"}
    except Exception as e:
        logger.error(f"Ingestion failed: {e}", exc_info=True)
        _ingest_tasks[task_id] = {"status": "failed", "error": str(e)}


@app.post("/ingest")
async def ingest_document(request: IngestRequest, background_tasks: BackgroundTasks) -> Dict[str, Any]:
    """
    Ingest a PDF document into the RAG system (async).

    Returns immediately with a task_id; the actual processing runs in the background.
    Poll /ingest/status/{task_id} for completion.
    """
    if not offline_pipeline:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Offline pipeline not initialized"
        )

    pdf_path = request.pdf_path
    if not os.path.exists(pdf_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"PDF file not found: {pdf_path}"
        )

    logger.info(f"Queuing ingestion for: {pdf_path}")

    task_id = str(uuid.uuid4())
    _ingest_tasks[task_id] = {"status": "queued"}

    background_tasks.add_task(_run_ingest, task_id, pdf_path)

    return {
        "task_id": task_id,
        "status": "queued",
        "message": "Ingestion queued. Poll /ingest/status/{task_id} for status.",
    }


@app.get("/ingest/status/{task_id}")
async def ingest_status(task_id: str) -> Dict[str, Any]:
    """Get the status of an async ingestion task."""
    task = _ingest_tasks.get(task_id)
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task {task_id} not found",
        )
    return task


@app.post("/query")
async def query_document(request: QueryRequest) -> AnswerResponse:
    """
    Query the document collection with a question.

    This endpoint processes the query through the online pipeline:
    1. Rewrites the query for better retrieval
    2. Performs hybrid retrieval (vector + BM25 + summary)
    3. Reranks retrieved chunks
    4. Generates an answer using LLM

    Args:
        request: QueryRequest with question, optional chapter_filter, and max_tokens

    Returns:
        AnswerResponse with generated answer and source chunks
    """
    if not online_pipeline:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Online pipeline not initialized"
        )

    logger.info(f"Query received: {request.question[:100]}")

    try:
        response = await online_pipeline.query(request)
        logger.info(f"Query completed with {len(response.sources)} sources")
        return response
    except Exception as e:
        logger.error(f"Failed to process query: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process query: {e}"
        )


@app.get("/stats")
async def get_statistics():
    """Get statistics about indexed documents."""
    if not offline_pipeline:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Offline pipeline not initialized"
        )

    indexed_docs = offline_pipeline.get_indexed_documents()

    return {
        "total_indexed_documents": len(indexed_docs),
        "indexed_document_ids": list(indexed_docs)
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
