"""
SentinelX Authentication Routes
Handles user registration, authentication, and token issuance.
"""

from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
import backend.db.mongodb as db
from backend.core.security import (
    create_access_token,
    get_current_user_email,
    hash_password,
    verify_password,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])


class RegisterSchema(BaseModel):
    name: str
    email: str
    password: str


class LoginSchema(BaseModel):
    email: str
    password: str


@router.post("/register", status_code=status.HTTP_201_CREATED)
async def register(body: RegisterSchema):
    if db.users_col is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connection not initialized."
        )

    existing = await db.users_col.find_one({"email": body.email.lower()})
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="An account with this email already exists."
        )

    user = {
        "name": body.name.strip(),
        "email": body.email.lower(),
        "password": hash_password(body.password),
        "created_at": datetime.now(timezone.utc),
    }
    await db.users_col.insert_one(user)
    token = create_access_token({"sub": user["email"], "name": user["name"]})

    return {"token": token, "name": user["name"], "email": user["email"]}


@router.post("/login")
async def login(body: LoginSchema):
    if db.users_col is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connection not initialized."
        )

    user = await db.users_col.find_one({"email": body.email.lower()})
    if not user or not verify_password(body.password, user["password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or access crypt-key."
        )

    token = create_access_token({"sub": user["email"], "name": user["name"]})
    return {"token": token, "name": user["name"], "email": user["email"]}


@router.get("/me")
async def get_me(current_user: str = Depends(get_current_user_email)):
    if not current_user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated."
        )
    user = await db.users_col.find_one({"email": current_user})
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")
    return {"name": user["name"], "email": user["email"]}
