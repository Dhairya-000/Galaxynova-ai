import os
import re
import json
import asyncio
import random
import logging
import base64
import binascii
import tempfile
import threading
from pathlib import Path
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

# ==================================================
# 1. CONFIGURATION
# ==================================================
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

# OpenRouter fallback provider (OpenAI-compatible API)
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
OPENROUTER_VISION_MODEL = os.getenv(
    "OPENROUTER_VISION_MODEL",
    OPENROUTER_MODEL
)
OPENROUTER_SITE_URL = os.getenv("OPENROUTER_SITE_URL", "")
OPENROUTER_APP_NAME = os.getenv("OPENROUTER_APP_NAME", "Galaxy Nova AI")
DATABASE_FILE = BASE_DIR / "training_data.json"
MAX_RETRIES_PER_KEY = 2
REQUEST_TIMEOUT = 90
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(2 * 1024 * 1024)))
MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 30
MAX_PDF_TEXT_CHARS = int(os.getenv("MAX_PDF_TEXT_CHARS", "8000"))
MAX_CHAT_HISTORY_CHARS = int(os.getenv("MAX_CHAT_HISTORY_CHARS", "14000"))
MAX_CHAT_MESSAGES = int(os.getenv("MAX_CHAT_MESSAGES", "12"))
MAX_RESPONSE_TOKENS = int(os.getenv("MAX_RESPONSE_TOKENS", "32768"))
MAX_AUDIO_BYTES = 20 * 1024 * 1024  # 20 MB, matching the frontend limit
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "base")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
_whisper_model = None
_whisper_model_lock = threading.Lock()
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("GalaxyNovaAI")

# ==================================================
# 2. LOAD MULTIPLE GROQ API KEYS
# ==================================================
API_KEYS = []
for number in range(1, 21):
    key = os.getenv(f"GROQ_API_KEY_{number}")
    if key and key.strip():
        API_KEYS.append(key.strip())

if not API_KEYS:
    key = os.getenv("GROQ_API_KEY")
    if key and key.strip():
        API_KEYS.append(key.strip())

logger.info("Galaxy Nova AI starting")
logger.info("Groq API keys loaded: %s", len(API_KEYS))

# Load up to 20 OpenRouter keys. These are used only if Groq is unavailable.
OPENROUTER_API_KEYS = []
for number in range(1, 21):
    key = os.getenv(f"OPENROUTER_API_KEY_{number}")
    if key and key.strip():
        OPENROUTER_API_KEYS.append(key.strip())

if not OPENROUTER_API_KEYS:
    key = os.getenv("OPENROUTER_API_KEY")
    if key and key.strip():
        OPENROUTER_API_KEYS.append(key.strip())

logger.info("OpenRouter fallback keys loaded: %s", len(OPENROUTER_API_KEYS))
logger.info("Text model: %s | Vision model: %s", MODEL, VISION_MODEL)

# ==================================================
# 3. FASTAPI APPLICATION
# ==================================================
