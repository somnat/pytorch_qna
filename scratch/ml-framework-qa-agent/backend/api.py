"""FastAPI application for ML Framework Q&A Agent."""

import sys
try:
    __import__('pysqlite3')
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
except ImportError:
    pass

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict
from pathlib import Path

from config import settings
from backend.agent import agent
from backend.vector_store import vector_store

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Request/Response Models
class AskRequest(BaseModel):
    """Request model for asking questions."""
    question: str = Field(..., min_length=1, description="The question to ask")
    framework: Optional[str] = Field(
        None,
        description="Filter by framework: pytorch, numpy, scipy, or jax"
    )


class Source(BaseModel):
    """Source information model."""
    title: str
    url: str
    framework: str
    type: str


class AskResponse(BaseModel):
    """Response model for questions."""
    answer: str
    sources: List[Source]


class StatsResponse(BaseModel):
    """Response model for statistics."""
    total_documents: int
    available_frameworks: List[str]
    model: str
    status: str


# Lifespan context manager
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup resources."""
    logger.info("Starting ML Framework Q&A Agent API")
    logger.info(f"Vector store has {vector_store.get_count()} documents")
    yield
    logger.info("Shutting down API")


# Create FastAPI app
app = FastAPI(
    title="ML Framework Q&A Agent",
    description="Intelligent agent for answering PyTorch, NumPy, SciPy, and JAX questions",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# API Endpoints
@app.get("/")
async def root():
    """Root endpoint - serve frontend."""
    frontend_path = Path(__file__).parent.parent / "frontend" / "index.html"
    if frontend_path.exists():
        return FileResponse(frontend_path)
    return {"message": "ML Framework Q&A Agent API", "docs": "/docs"}


@app.post("/api/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    """
    Ask a question about ML frameworks.
    
    Args:
        request: Question and optional framework filter
    
    Returns:
        Answer with sources
    """
    try:
        logger.info(f"Question: {request.question[:100]}... Framework: {request.framework}")
        
        # Validate framework if provided
        if request.framework:
            valid_frameworks = ["pytorch", "numpy", "scipy", "jax"]
            if request.framework.lower() not in valid_frameworks:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid framework. Must be one of: {', '.join(valid_frameworks)}"
                )
        
        # Get answer from agent
        result = agent.ask(
            query=request.question,
            framework_filter=request.framework.lower() if request.framework else None
        )
        
        return AskResponse(
            answer=result["answer"],
            sources=[Source(**source) for source in result["sources"]]
        )
    except Exception as e:
        logger.error(f"Error processing question: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats", response_model=StatsResponse)
def get_stats():
    """
    Get system statistics.
    
    Returns:
        Statistics about the system
    """
    return StatsResponse(
        total_documents=vector_store.get_count(),
        available_frameworks=["pytorch", "numpy", "scipy", "jax"],
        model=settings.ollama_model,
        status="operational"
    )


@app.post("/api/clear-history")
def clear_history():
    """Clear conversation history."""
    agent.clear_history()
    return {"message": "Conversation history cleared"}


@app.get("/api/health")
def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "vector_store_documents": vector_store.get_count()
    }


# Mount static files (frontend)
frontend_dir = Path(__file__).parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.api:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=True,
        log_level=settings.log_level
    )
