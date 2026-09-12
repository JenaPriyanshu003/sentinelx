"""
SentinelX Core Configuration
Centralizes environment variables and application paths.
"""

import os


class Settings:
    MONGO_URI: str = os.getenv(
        "MONGO_URI",
        "mongodb+srv://rajkumarpadhy2006_db_user:vHuvCUuVbheo3vF5@cluster0.eeltwtb.mongodb.net/sentinelx?retryWrites=true&w=majority&appName=Cluster0"
    )
    SECRET_KEY: str = os.getenv("SECRET_KEY", "sentinelx-super-secret-key-change-in-prod")
    ALGORITHM: str = "HS256"
    TOKEN_EXPIRE_HOURS: int = 72

    # Paths
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ROOT_DIR: str = os.path.dirname(BASE_DIR)
    FINETUNED_MODEL_PATH: str = os.path.join(ROOT_DIR, "models", "xception_finetuned.pth")
    PRETRAINED_MODEL_PATH: str = os.path.join(ROOT_DIR, "models", "xception_pretrained.pth")


settings = Settings()
