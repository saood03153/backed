"""
Dashboard router — returns all job results grouped and sorted by category.

Endpoint:
  GET /api/dashboard/{cv_id}
"""

from fastapi import APIRouter, HTTPException

from app.database import get_cv, get_jobs_by_cv

router = APIRouter()


@router.get("/dashboard/{cv_id}")
async def get_dashboard(cv_id: str):
    """
    Retrieve all job results for a CV, grouped by category with summary counts.

    Works at any point after CV upload — returns whatever job results exist in
    MongoDB at the moment of the call (may be an empty list while the pipeline
    is still running).

    Within each category, jobs are ordered:
      1. Pakistan-based jobs first.
      2. Then descending by match_score.

    Categories returned:
      Remote_Pakistan | Remote_International |
      Physical_Pakistan | Physical_International

    Args:
        cv_id: UUID string identifying the CV.

    Returns:
        JSON containing a summary dict (counts per category + total + perfect
        matches) and a jobs dict with each category's sorted job list.

    Raises:
        HTTPException(404): If the cv_id does not exist in MongoDB.
    """
    cv_doc = await get_cv(cv_id)
    if not cv_doc:
        raise HTTPException(
            status_code=404, detail=f"CV with id '{cv_id}' not found."
        )

    all_jobs = await get_jobs_by_cv(cv_id)

    categories: dict = {
        "Remote_Pakistan": [],
        "Remote_International": [],
        "Physical_Pakistan": [],
        "Physical_International": [],
    }

    for job in all_jobs:
        category = job.get("category", "Physical_International")
        if category in categories:
            categories[category].append(job)
        else:
            categories["Physical_International"].append(job)

    # Sort each category: Pakistan-based first → match_score descending
    for cat_name in categories:
        categories[cat_name] = sorted(
            categories[cat_name],
            key=lambda j: (not j.get("is_pakistan_based", False), -j.get("match_score", 0)),
        )

    total_jobs = len(all_jobs)
    perfect_matches = sum(1 for j in all_jobs if j.get("is_perfect_match", False))

    return {
        "cv_id": cv_id,
        "summary": {
            "total_jobs": total_jobs,
            "Remote_Pakistan": len(categories["Remote_Pakistan"]),
            "Remote_International": len(categories["Remote_International"]),
            "Physical_Pakistan": len(categories["Physical_Pakistan"]),
            "Physical_International": len(categories["Physical_International"]),
            "perfect_matches": perfect_matches,
        },
        "jobs": categories,
    }
