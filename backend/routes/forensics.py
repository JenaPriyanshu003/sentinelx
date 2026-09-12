"""
SentinelX Forensics & History Routes
Handles case dossier lookups and scan history queries.
"""

from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from backend.core.security import get_current_user_email
import backend.db.mongodb as db

router = APIRouter(prefix="", tags=["Forensics & History"])


@router.get("/history")
async def scan_history(
    user_email: Optional[str] = None,
    auth_user: Optional[str] = Depends(get_current_user_email),
):
    """
    Retrieve past forensic scans for a user.
    Uses authenticated user token if present, falling back to query param.
    """
    if db.scans_col is None:
        return []

    email = auth_user or user_email
    if not email:
        return []

    cursor = db.scans_col.find({"user_email": email.lower()}).sort("timestamp", -1)
    raw_docs = await cursor.to_list(length=100)
    return db.serialize_docs(raw_docs)


@router.get("/forensics/{case_id}")
async def get_case_forensics(case_id: str):
    """
    Lookup a specific forensic dossier by its Case ID.
    """
    if db.scans_col is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Forensic database offline."
        )

    scan = await db.scans_col.find_one({"case_id": case_id.strip().upper()})
    if not scan:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Case ID '{case_id}' not found in SentinelX forensic database."
        )

    return db.serialize_doc(scan)
