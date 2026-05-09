"""
CV upload router — handles CV ingestion and background pipeline triggering.

Endpoints:
  POST /api/upload-cv   — Upload a PDF or DOCX CV for AI analysis.
  GET  /api/status/{cv_id} — Poll the processing status of an uploaded CV.
"""

import asyncio
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile

from agents.graph import run_agent
from app.database import get_cv, get_jobs_by_cv, save_cv
from utils.cv_parser import parse_cv

router = APIRouter()


@router.post("/upload-cv")
async def upload_cv(file: UploadFile = File(...)):
    """
    Upload a CV file (PDF or DOCX) for autonomous AI analysis.

    The file is parsed and a skeleton document is saved to MongoDB
    immediately. The full five-node LangGraph pipeline is triggered as a
    background asyncio task so this endpoint always returns within ~1 second.

    Args:
        file: Multipart-encoded PDF or DOCX file upload.

    Returns:
        JSON with cv_id, status='processing', and a descriptive message.

    Raises:
        HTTPException(400): If no file is provided, the file type is unsupported,
                            or no text could be extracted from the document.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")

    # 1. Read raw bytes
    file_bytes = await file.read()

    # 2. Parse and validate extractable text
    raw_text = parse_cv(file_bytes, file.filename)
    if not raw_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Could not extract any text from the uploaded file. "
            "Please ensure the document is not scanned or image-only.",
        )

    # 3. Generate a unique CV identifier
    cv_id = str(uuid4())

    # 4. Persist the initial CV document with raw text and 'processing' status
    cv_doc = {
        "cv_id": cv_id,
        "filename": file.filename,
        "full_text": raw_text,
        "skills": [],
        "experience_years": 0,
        "experience_details": [],
        "education": [],
        "location": "",
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "status": "processing",
    }
    await save_cv(cv_doc)

    # 5. Kick off the AI pipeline as a non-blocking background task
    asyncio.create_task(run_agent(cv_id))

    # 6. Return immediately
    return {
        "cv_id": cv_id,
        "status": "processing",
        "message": "CV uploaded. Analysis running in background.",
    }


@router.get("/status/{cv_id}")
async def get_cv_status(cv_id: str):
    """
    Poll the processing status of an uploaded CV.

    The frontend can call this endpoint repeatedly until status='complete'.
    Returns the number of job results found once analysis finishes.

    Args:
        cv_id: UUID string of the CV to check.

    Returns:
        JSON with cv_id, status ('processing' or 'complete'), and jobs_found count.

    Raises:
        HTTPException(404): If no CV with the given cv_id exists.
    """
    cv_doc = await get_cv(cv_id)
    if not cv_doc:
        raise HTTPException(
            status_code=404, detail=f"CV with id '{cv_id}' not found."
        )

    raw_status = cv_doc.get("status", "processing")
    # Normalise any intermediate status values (e.g. 'analyzed') to 'processing'
    status = "complete" if raw_status == "complete" else "processing"

    jobs_found = 0
    if status == "complete":
        jobs = await get_jobs_by_cv(cv_id)
        jobs_found = len(jobs)

    return {
        "cv_id": cv_id,
        "status": status,
        "jobs_found": jobs_found,
    }
