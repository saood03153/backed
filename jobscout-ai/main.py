"""
JobScout AI — FastAPI application entry point.

Starts the MongoDB connection on startup, registers all API routers,
and configures CORS so any frontend origin can communicate with the API.

Run with:
  uvicorn main:app --reload --host 0.0.0.0 --port 8000

Interactive API docs available at:
  http://localhost:8000/docs
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.database import close_mongo_connection, connect_to_mongo
from app.logger import logger
from app.vector_store import close_qdrant, connect_to_qdrant
from routers.chat_router import router as chat_router
from routers.cv_router import router as cv_router
from routers.dashboard_router import router as dashboard_router
from routers.recommendations_router import router as recommendations_router


# ---------------------------------------------------------------------------
# Lifespan — startup / shutdown
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application lifecycle: open MongoDB and Qdrant on startup, close on shutdown.

    Yields control to FastAPI after successful connections so that all
    API routes become available only once both databases are ready.
    """
    await connect_to_mongo()
    await connect_to_qdrant()
    logger.info("JobScout AI backend started. MongoDB and Qdrant connected.")
    yield
    await close_qdrant()
    await close_mongo_connection()


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------


app = FastAPI(
    title="JobScout AI",
    description="Autonomous AI Career Assistant — SMIT Hackathon",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow all origins for hackathon / development use.
# Restrict allow_origins to specific domains in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------

app.include_router(cv_router, prefix="/api", tags=["CV Upload"])
app.include_router(dashboard_router, prefix="/api", tags=["Dashboard"])
app.include_router(recommendations_router, prefix="/api", tags=["Recommendations"])
app.include_router(chat_router, prefix="/api", tags=["Chat"])


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------


@app.get("/", tags=["Health"])
async def root():
    """
    Health-check endpoint.

    Returns:
        A welcome message confirming the API is running, with a link to docs.
    """
    return {"message": "JobScout AI is running", "docs": "/docs"}
