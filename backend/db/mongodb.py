"""
SentinelX MongoDB Database Client
Handles asynchronous database operations, collections, and serialization.
"""

from typing import Any, Dict, List, Optional
from motor.motor_asyncio import AsyncIOMotorClient
from backend.core.config import settings

client: Optional[AsyncIOMotorClient] = None
db = None
users_col = None
scans_col = None


def init_db():
    """Initialize MongoDB Async Client and collections with graceful fallback."""
    global client, db, users_col, scans_col
    try:
        client = AsyncIOMotorClient(
            settings.MONGO_URI,
            serverSelectionTimeoutMS=2000,
            connectTimeoutMS=2000,
        )
        db = client["sentinelx"]
        users_col = db["users"]
        scans_col = db["scans"]
        print("[SentinelX DB] MongoDB client initialized.")
    except Exception as exc:
        client = None
        db = None
        users_col = None
        scans_col = None
        print(f"[SentinelX DB] Warning: Could not connect to MongoDB ({exc}). Running in stateless mode.")


def close_db():
    """Close MongoDB connection pool."""
    global client
    if client:
        client.close()


def serialize_doc(doc: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Safely serialize a MongoDB document for JSON responses.
    Converts ObjectId instances to strings.
    """
    if not doc:
        return None
    serialized = dict(doc)
    if "_id" in serialized:
        serialized["_id"] = str(serialized["_id"])
    return serialized


def serialize_docs(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Serialize a list of MongoDB documents."""
    return [serialize_doc(d) for d in docs if d]
