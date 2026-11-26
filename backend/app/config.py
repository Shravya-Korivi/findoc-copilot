import os

from dotenv import load_dotenv

load_dotenv()


class Settings:
    gemini_api_key = os.getenv("GEMINI_API_KEY", "")
    api_key = os.getenv("API_KEY", "")
    chroma_path = os.getenv("CHROMA_PATH", "./chroma")
    max_upload_bytes = int(os.getenv("MAX_UPLOAD_BYTES", str(20 * 1024 * 1024)))
    allowed_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",")


settings = Settings()
