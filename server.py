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
app = FastAPI(
    title="Galaxy Nova AI",
    description="Galaxy Nova AI Assistant with image understanding",
    version="5.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

# ==================================================
# 4. GREETINGS (BUILT-IN FALLBACK + training_data.json)
# ==================================================
BUILTIN_GREETINGS = {
    "hi": "Hello! 👋 Welcome to Galaxy Nova AI. How can I help you?",
    "hello": "Hey there! 🚀 What would you like to know?",
    "hey": "Hey! How can I assist you today?",
    "hii": "Hii! 😊 Welcome to Galaxy Nova AI!",
    "good morning": "Good morning! ☀️ Have a wonderful day!",
    "good afternoon": "Good afternoon! How can I help you?",
    "good evening": "Good evening! 🌙 What can I do for you?",
    "good night": "Good night! Have a wonderful rest. 🌙",
    "how are you": "I'm doing great! Ready to answer your questions.",
    "who are you": "I'm Galaxy Nova AI, your intelligent AI assistant.",
    "what is your name": "My name is Galaxy Nova AI! 🚀",
    "thanks": "You're welcome! 😊",
    "thank you": "Happy to help!",
    "bye": "Goodbye! See you again on Galaxy Nova AI. 👋",
}


def normalize_text(value):
    value = str(value or "").casefold().strip()
    value = re.sub(r"[^\w\s]", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip()


def is_placeholder(value):
    """Reject template values such as 'answer', 'topic' and 'keywords'."""
    if value is None:
        return True
    if isinstance(value, (list, tuple, set)):
        return not value or all(is_placeholder(item) for item in value)
    cleaned = normalize_text(value)
    return not cleaned or cleaned in {
        "answer", "topic", "category", "keywords", "question",
        "explain topic", "tell me about topic", "your answer here",
        "enter answer here", "placeholder", "todo", "tbd"
    }


def greeting_reply(message: str):
    cleaned = normalize_text(message)
    return GREETINGS.get(cleaned)


# ==================================================
# 4B. REAL-TIME CLOCK AND TIME CALCULATOR
# ==================================================
# Set TIMEZONE in .env if you want a different default timezone.
# India is the default, and works even when the hosting server runs on UTC.
DEFAULT_TIMEZONE = os.getenv("TIMEZONE", "Asia/Kolkata")

TIMEZONE_ALIASES = {
    "india": "Asia/Kolkata",
    "indian": "Asia/Kolkata",
    "mumbai": "Asia/Kolkata",
    "delhi": "Asia/Kolkata",
    "kolkata": "Asia/Kolkata",
    "chennai": "Asia/Kolkata",
    "bengaluru": "Asia/Kolkata",
    "bangalore": "Asia/Kolkata",
    "hyderabad": "Asia/Kolkata",
    "bhopal": "Asia/Kolkata",
    "new york": "America/New_York",
    "los angeles": "America/Los_Angeles",
    "san francisco": "America/Los_Angeles",
    "chicago": "America/Chicago",
    "london": "Europe/London",
    "paris": "Europe/Paris",
    "berlin": "Europe/Berlin",
    "rome": "Europe/Rome",
    "dubai": "Asia/Dubai",
    "tokyo": "Asia/Tokyo",
    "singapore": "Asia/Singapore",
    "hong kong": "Asia/Hong_Kong",
    "sydney": "Australia/Sydney",
    "toronto": "America/Toronto",
    "vancouver": "America/Vancouver",
    "auckland": "Pacific/Auckland",
    "utc": "UTC",
    "gmt": "Etc/GMT",
}


def get_timezone(timezone_name):
    """Return a valid timezone, or None if the requested zone is unknown."""
    try:
        return ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError, TypeError):
        return None


def time_reply(message: str):
    """
    Answer real-time clock questions from the server clock, not from the AI model.
    Supports the configured local time and common city time zones.
    Also calculates the time remaining until a stated clock time.
    """
    question = re.sub(r"\s+", " ", message.lower()).strip()
    time_intent = re.search(
        r"\b(time|clock|current time|date today|today's date|today date|what is the date|what day is it|"
        r"how long|how much time|time left|time remaining|until|till)\b",
        question
    )
    if not time_intent:
        return None

    # Find a requested city/country in the question.
    requested_zone = None
    requested_place = None
    for place in sorted(TIMEZONE_ALIASES, key=len, reverse=True):
        if re.search(r"\b" + re.escape(place) + r"\b", question):
            requested_zone = TIMEZONE_ALIASES[place]
            requested_place = place.title()
            break

    # Also accept an IANA timezone written directly, e.g. Europe/London.
    if requested_zone is None:
        iana_match = re.search(
            r"\b([A-Za-z_]+/[A-Za-z_]+(?:/[A-Za-z_]+)?)\b", message
        )
        if iana_match:
            candidate = iana_match.group(1)
            if get_timezone(candidate):
                requested_zone = candidate
                requested_place = candidate

    timezone_name = requested_zone or DEFAULT_TIMEZONE
    tz = get_timezone(timezone_name)
    if tz is None:
        logger.error("Invalid TIMEZONE setting: %s", timezone_name)
        timezone_name = "Asia/Kolkata"
        tz = ZoneInfo(timezone_name)

    now = datetime.now(tz)
    place_label = requested_place or timezone_name

    # Calculate remaining time until a requested clock time, e.g.:
    # "how much time until 6:30 pm?"
    until_match = re.search(
        r"\b(?:until|till|to)\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b",
        question
    )
    if until_match:
        hour = int(until_match.group(1))
        minute = int(until_match.group(2) or 0)
        meridiem = until_match.group(3)
        if 1 <= hour <= 12 and 0 <= minute <= 59:
            hour = hour % 12 + (12 if meridiem == "pm" else 0)
            target = now.replace(
                hour=hour, minute=minute, second=0, microsecond=0
            )
            if target <= now:
                target += timedelta(days=1)
            remaining = target - now
            total_seconds = int(remaining.total_seconds())
            hours, remainder = divmod(total_seconds, 3600)
            minutes, seconds = divmod(remainder, 60)
            return (
                f"Current time in {place_label}: "
                f"{now.strftime('%I:%M:%S %p')} "
                f"({now.strftime('%Y-%m-%d')}).\n"
                f"Time remaining until {target.strftime('%I:%M %p')}: "
                f"{hours} hours, {minutes} minutes and {seconds} seconds."
            )

    if re.search(r"\b(date today|today's date|what day is it)\b", question) and not re.search(r"\btime\b", question):
        return (
            f"Today in {place_label} is "
            f"{now.strftime('%A, %d %B %Y')}."
        )

    return (
        f"The exact current time in {place_label} is "
        f"{now.strftime('%I:%M:%S %p')}.\n"
        f"Date: {now.strftime('%A, %d %B %Y')}.\n"
        f"Time zone: {timezone_name} (UTC{now.strftime('%z')})."
    )


# ==================================================
# 5. LOAD LOCAL TRAINING DATA
# ==================================================
def load_training_data():
    """Load greetings and useful knowledge from training_data.json.

    The file is optional. Missing, malformed, or placeholder-only data never
    prevents the API from starting.
    """
    if not DATABASE_FILE.exists():
        logger.warning("training_data.json not found at %s", DATABASE_FILE)
        return {}, []

    try:
        with DATABASE_FILE.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if isinstance(data, list):
            raw_greetings, raw_knowledge = {}, data
        elif isinstance(data, dict):
            raw_greetings = data.get("greetings", {})
            raw_knowledge = data.get("knowledge", data.get("entries", data.get("data", [])))
        else:
            logger.warning("Unsupported training_data.json format")
            return {}, []

        greetings = {}
        if isinstance(raw_greetings, dict):
            for phrase, answer in raw_greetings.items():
                key = normalize_text(phrase)
                if key and isinstance(answer, str) and not is_placeholder(answer):
                    greetings[key] = answer.strip()

        knowledge = []
        if isinstance(raw_knowledge, list):
            for entry in raw_knowledge:
                if not isinstance(entry, dict):
                    continue
                answer = entry.get("answer") or entry.get("response") or entry.get("text")
                if not isinstance(answer, str) or is_placeholder(answer):
                    continue
                searchable_values = [
                    entry.get("question", ""), entry.get("topic", ""),
                    entry.get("category", ""), entry.get("title", ""),
                ]
                keywords = entry.get("keywords", [])
                if isinstance(keywords, str):
                    searchable_values.append(keywords)
                elif isinstance(keywords, list):
                    searchable_values.extend(str(item) for item in keywords)
                if not any(not is_placeholder(value) for value in searchable_values):
                    continue
                cleaned_entry = dict(entry)
                cleaned_entry["_answer"] = answer.strip()
                cleaned_entry["_search_text"] = " ".join(
                    str(value) for value in searchable_values if not is_placeholder(value)
                )
                knowledge.append(cleaned_entry)

        logger.info(
            "Training data loaded: %s greetings, %s usable knowledge entries",
            len(greetings), len(knowledge)
        )
        return greetings, knowledge
    except (OSError, json.JSONDecodeError):
        logger.exception("Could not load training_data.json")
        return {}, []
    except Exception:
        logger.exception("Unexpected training data loading error")
        return {}, []


TRAINING_GREETINGS, DATABASE = load_training_data()
GREETINGS = {**BUILTIN_GREETINGS, **TRAINING_GREETINGS}
logger.info("Usable local knowledge entries: %s", len(DATABASE))

STOP_WORDS = {
    "the", "is", "am", "are", "was", "were", "a", "an", "and", "or",
    "but", "to", "of", "in", "on", "at", "for", "with", "what", "who",
    "when", "where", "why", "how", "can", "could", "would", "should",
    "do", "does", "did", "tell", "me", "about", "please", "explain",
    "i", "you", "it", "this", "that", "my", "your", "isnt", "its"
}


def tokenize(text):
    words = re.findall(r"[a-zA-Z0-9]+", str(text).casefold())
    return {word for word in words if len(word) > 1 and word not in STOP_WORDS}


def search_database(question):
    """Return a local answer only when a real training entry is a strong match."""
    question_words = tokenize(question)
    if not question_words:
        return None

    best_answer = None
    best_score = 0.0
    normalized_question = normalize_text(question)

    for entry in DATABASE:
        entry_words = tokenize(entry.get("_search_text", ""))
        if not entry_words:
            continue
        overlap = len(question_words.intersection(entry_words))
        score = overlap / len(question_words)
        saved_question = normalize_text(entry.get("question", ""))
        if saved_question and saved_question == normalized_question:
            score = 1.0
        if score > best_score:
            best_score = score
            best_answer = entry.get("_answer")

    if best_answer and best_score >= 0.60:
        logger.info("Local training answer matched (score %.2f)", best_score)
        return best_answer
    return None

# ==================================================
# 6. REQUEST MODELS
# ==================================================
class ImageInput(BaseModel):
    data_uri: str
    mime_type: str = ""

class PDFInput(BaseModel):
    data_uri: str
    name: str = "uploaded.pdf"

class ChatRequest(BaseModel):
    messages: list = Field(default_factory=list)
    message: str = ""
    image: ImageInput | None = None
    pdf: PDFInput | None = None

# ==================================================
# 7. SYSTEM INSTRUCTION
# ==================================================
SYSTEM_INSTRUCTION = """
You are Galaxy Nova AI, an intelligent and helpful AI assistant.
Answer accurately and clearly. Be friendly and respectful. Explain difficult
topics simply. Help with HTML, CSS, JavaScript, Python and other programming.
When asked for code, provide complete working code from the first line to the last line. Never intentionally provide partial code, placeholders such as 'rest of code here', or stop midway through a file. Preserve all requested sections and closing tags/braces. If the requested code is too large for one response, clearly say that it must be delivered in numbered parts and end at a safe boundary.
Use Markdown formatting when useful: headings, bold, lists, fenced code blocks,
and valid Markdown tables. Do not wrap the entire answer in a code block.
Admit uncertainty. Never invent facts or sources. Do not claim to browse unless
browsing is actually available. When an image is attached, inspect it carefully and answer the user's question
about what is visible. When PDF text is included in a user message, use that
document as the source for questions, summaries and extraction. Clearly say if
the requested information is not present in the document. Do not claim to identify
a person in an image.
You are Galaxy Nova AI.
"""

# ==================================================
# 8. PREPARE CHAT HISTORY
# ==================================================
def prepare_contents(messages, fallback_message=""):
    """Normalize chat history and cap its size before sending it to an API.

    Keep the newest conversation turns, but never silently discard the latest
    user message. This helps prevent old, oversized chats from failing requests.
    """
    if not messages and fallback_message:
        messages = [{"role": "user", "content": fallback_message}]

    normalized = []
    for item in messages if isinstance(messages, list) else []:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "user")).lower()
        if role in ("assistant", "model"):
            role = "assistant"
        elif role == "user":
            role = "user"
        else:
            continue

        content = item.get("content") or item.get("text") or item.get("parts") or ""
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict):
                    if part.get("text"):
                        parts.append(str(part["text"]))
                elif part is not None:
                    parts.append(str(part))
            content = "\n".join(parts)
        elif not isinstance(content, str):
            content = str(content)
        content = content.strip()
        if content:
            normalized.append({"role": role, "content": content})

    while normalized and normalized[0]["role"] != "user":
        normalized.pop(0)
    if not normalized:
        return []

    # Keep recent context only; the browser can retain the complete visible history.
    normalized = normalized[-MAX_CHAT_MESSAGES:]
    max_chars = MAX_CHAT_HISTORY_CHARS
    selected = []
    used = 0
    for item in reversed(normalized):
        content = item["content"]
        remaining = max_chars - used
        if remaining <= 0:
            break
        if len(content) > remaining:
            # Preserve the end of the newest message, where the actual question
            # is most likely to appear. Older messages are dropped first.
            if not selected:
                content = content[-remaining:]
            else:
                break
        selected.append({"role": item["role"], "content": content})
        used += len(content)

    selected.reverse()
    while selected and selected[0]["role"] != "user":
        selected.pop(0)
    return selected

def validate_image(image: ImageInput):
    mime = image.mime_type.lower().strip()
    if mime not in ALLOWED_IMAGE_TYPES:
        raise ValueError("Unsupported image type. Use PNG, JPG or WEBP.")
    match = re.fullmatch(r"data:(image/(?:jpeg|png|webp));base64,([A-Za-z0-9+/=\s]+)", image.data_uri)
    if not match:
        raise ValueError("The uploaded image data is invalid.")
    if match.group(1) != mime:
        raise ValueError("Image MIME type does not match its data.")
    encoded = re.sub(r"\s+", "", match.group(2))
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("The uploaded image could not be decoded.")
    if not raw:
        raise ValueError("The uploaded image is empty.")
    # Downscale and recompress before sending to the vision model. This reduces
    # request size while keeping enough detail for ordinary image questions.
    try:
        from PIL import Image
        from io import BytesIO
        with Image.open(BytesIO(raw)) as source:
            source.thumbnail((1600, 1600))
            if source.mode not in ("RGB", "L"):
                source = source.convert("RGB")
            elif source.mode == "L":
                source = source.convert("RGB")
            buffer = BytesIO()
            source.save(buffer, format="JPEG", quality=82, optimize=True)
            compressed = buffer.getvalue()
        if compressed and len(compressed) < len(raw):
            raw = compressed
            mime = "image/jpeg"
    except ImportError:
        logger.warning("Pillow is not installed; image auto-compression is unavailable")
    except Exception:
        logger.warning("Image auto-compression failed; using original image", exc_info=True)

    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("Image is too large even after compression. Please use an image under 2 MB.")
    return "data:" + mime + ";base64," + base64.b64encode(raw).decode("ascii")

def extract_pdf_text(pdf: PDFInput):
    """Validate an uploaded PDF and extract selectable text from it."""
    match = re.fullmatch(r"data:application/pdf;base64,([A-Za-z0-9+/=\s]+)", pdf.data_uri)
    if not match:
        raise ValueError("The uploaded PDF data is invalid.")

    encoded = re.sub(r"\s+", "", match.group(1))
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("The PDF could not be decoded.")

    if not raw or not raw.startswith(b"%PDF-"):
        raise ValueError("This file does not appear to be a valid PDF.")
    if len(raw) > MAX_PDF_BYTES:
        raise ValueError("PDF is too large. Maximum upload size is 10 MB.")

    try:
        from pypdf import PdfReader
    except ImportError:
        raise ValueError("PDF support needs the pypdf package. Add 'pypdf' to requirements.txt and redeploy.")

    try:
        import io
        reader = PdfReader(io.BytesIO(raw), strict=False)
        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
            except Exception:
                decrypted = 0
            if not decrypted:
                raise ValueError("This PDF is password-protected. Please upload an unlocked PDF.")

        if len(reader.pages) > MAX_PDF_PAGES:
            raise ValueError(f"This PDF has {len(reader.pages)} pages. The maximum supported is {MAX_PDF_PAGES} pages.")

        extracted_pages = []
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                extracted_pages.append(f"--- Page {page_number} ---\n{page_text}")

        document_text = "\n\n".join(extracted_pages).strip()
        if not document_text:
            raise ValueError("I couldn't find selectable text in this PDF. It may be scanned; OCR is not enabled yet.")

        if len(document_text) > MAX_PDF_TEXT_CHARS:
            document_text = document_text[:MAX_PDF_TEXT_CHARS] + "\n\n[Document text shortened because it exceeded the processing limit.]"

        logger.info("PDF text extracted: %s pages, %s characters", len(reader.pages), len(document_text))
        return document_text, len(reader.pages)
    except ValueError:
        raise
    except Exception:
        logger.exception("PDF extraction failed")
        raise ValueError("Could not read this PDF. Try exporting it again or uploading another PDF.")


def compact_messages(messages, max_chars=7000, max_messages=6):
    """Create a smaller retry payload without changing the browser's chat history."""
    recent = [dict(item) for item in messages[-max_messages:]]
    budget = max_chars
    compacted = []
    for item in reversed(recent):
        content = item.get("content", "")
        if isinstance(content, list):
            # Preserve image content blocks; only shorten their accompanying text.
            text_block = next((part for part in content if isinstance(part, dict) and part.get("type") == "text"), None)
            if text_block:
                text_block["text"] = str(text_block.get("text", ""))[-min(2500, budget):]
            compacted.append(item)
            budget -= 2500
            continue
        content = str(content)
        if budget <= 0:
            break
        if len(content) > budget:
            content = content[-budget:]
        item["content"] = content
        compacted.append(item)
        budget -= len(content)
    compacted.reverse()
    while compacted and compacted[0].get("role") != "user":
        compacted.pop(0)
    return compacted


# ==================================================
# 9. GROQ API WITH KEY ROTATION AND RETRIES
# ==================================================
async def ask_groq(messages, image_data_uri=None):
    """Call Groq with key rotation, retries, and an accurately reported fallback."""
    if not API_KEYS:
        logger.error("No Groq API keys configured")
        if OPENROUTER_API_KEYS:
            logger.info("Using OpenRouter because no Groq key is configured")
            return await ask_openrouter(messages, image_data_uri)
        return "Galaxy Nova AI is not configured yet. Add GROQ_API_KEY_1 in your server environment."

    model = VISION_MODEL if image_data_uri else MODEL
    outgoing = [dict(item) for item in messages]
    if image_data_uri:
        for item in reversed(outgoing):
            if item["role"] == "user":
                item["content"] = [
                    {"type": "text", "text": item["content"]},
                    {"type": "image_url", "image_url": {"url": image_data_uri}}
                ]
                break

    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_INSTRUCTION}] + outgoing,
        "temperature": 0.7,
        "max_completion_tokens": MAX_RESPONSE_TOKENS,
        "stream": False
    }
    errors = []
    compacted_after_413 = False
    retryable_statuses = {408, 409, 429, 500, 502, 503, 504}

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        for index, api_key in enumerate(API_KEYS, start=1):
            for attempt in range(MAX_RETRIES_PER_KEY):
                delay = 0
                try:
                    logger.info("Trying Groq key %s, attempt %s, model %s", index, attempt + 1, model)
                    response = await client.post(
                        GROQ_URL,
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {api_key}"
                        },
                        json=payload
                    )
                    if response.status_code == 200:
                        data = response.json()
                        choices = data.get("choices", [])
                        if choices:
                            reply = choices[0].get("message", {}).get("content", "")
                            if isinstance(reply, str) and reply.strip():
                                logger.info("Groq succeeded using key %s", index)
                                return reply.strip()
                        errors.append(f"Key {index}: HTTP 200 but empty response")
                        break

                    status = response.status_code
                    # Keep a short provider error excerpt in Render logs for diagnosis.
                    error_excerpt = response.text[:400].replace("\n", " ")
                    errors.append(f"Key {index}: HTTP {status}: {error_excerpt}")
                    logger.warning("Groq key %s returned HTTP %s: %s", index, status, error_excerpt)
                    if status == 413 and not compacted_after_413:
                        compacted_after_413 = True
                        smaller = compact_messages(messages)
                        outgoing = [dict(item) for item in smaller]
                        if image_data_uri:
                            for item in reversed(outgoing):
                                if item["role"] == "user":
                                    item["content"] = [
                                        {"type": "text", "text": item["content"]},
                                        {"type": "image_url", "image_url": {"url": image_data_uri}}
                                    ]
                                    break
                        payload["messages"] = [{"role": "system", "content": SYSTEM_INSTRUCTION}] + outgoing
                        logger.warning("Retrying Groq once with compacted conversation context")
                        continue
                    if status not in retryable_statuses:
                        break
                    retry_after = response.headers.get("retry-after")
                    try:
                        delay = min(max(float(retry_after), 1), 30) if retry_after else 2 ** (attempt + 1)
                    except (TypeError, ValueError):
                        delay = 2 ** (attempt + 1)
                except httpx.TimeoutException:
                    errors.append(f"Key {index}: Request timed out")
                    logger.warning("Groq key %s timed out", index)
                    delay = 2 ** (attempt + 1)
                except httpx.TransportError as error:
                    errors.append(f"Key {index}: Network error: {str(error)[:200]}")
                    logger.warning("Groq key %s network error: %s", index, error)
                    delay = 2 ** (attempt + 1)
                except Exception as error:
                    logger.exception("Unexpected Groq error for key %s", index)
                    errors.append(f"Key {index}: {type(error).__name__}: {str(error)[:200]}")
                    break

                if delay and attempt < MAX_RETRIES_PER_KEY - 1:
                    await asyncio.sleep(delay + random.uniform(0, 0.5))
            logger.info("Finished attempts for Groq key %s", index)

    logger.error("All Groq keys failed (%s configured): %s", len(API_KEYS), errors)

    # Only call OpenRouter when it is configured. The old code always called
    # ask_openrouter(), which returned a misleading missing-key message even
    # though Groq keys were present but had failed for another reason.
    if OPENROUTER_API_KEYS:
        logger.warning("Groq requests failed; trying configured OpenRouter fallback")
        fallback_messages = compact_messages(messages) if any("HTTP 413" in error for error in errors) else messages
        return await ask_openrouter(fallback_messages, image_data_uri)

    if any("HTTP 429" in error for error in errors):
        return "Groq's usage limit or rate limit was reached. Please wait a little and try again."
    if any("HTTP 401" in error or "HTTP 403" in error for error in errors):
        return "Groq rejected the API key or its permissions. Check the GROQ_API_KEY settings in Render."
    if any("HTTP 400" in error for error in errors):
        return "Groq could not process this request. The conversation may contain unsupported or oversized content. Try a shorter message or start a new chat."
    if any("HTTP 413" in error for error in errors):
        return "This request is still too large after automatic context reduction. Please try a shorter prompt or a smaller PDF/image. Your saved chat history has not been deleted."
    if any("HTTP 404" in error for error in errors):
        return f"The configured Groq model '{model}' was not found or is unavailable. Check GROQ_MODEL / GROQ_VISION_MODEL in Render."
    if any("timed out" in error.lower() for error in errors):
        return "Groq took too long to respond. Please try again in a moment."
    return "Galaxy Nova AI could not connect to Groq right now. Please try again shortly. Check the Render logs for the exact Groq error."


# ==================================================
# 9B. OPENROUTER FALLBACK API WITH KEY ROTATION
# ==================================================
async def ask_openrouter(messages, image_data_uri=None):
    if not OPENROUTER_API_KEYS:
        return (
            "Groq and OpenRouter are unavailable. Configure GROQ_API_KEY_1 "
            "or OPENROUTER_API_KEY_1 in your server environment."
        )

    model = OPENROUTER_VISION_MODEL if image_data_uri else OPENROUTER_MODEL
    outgoing = [dict(item) for item in messages]

    if image_data_uri:
        for item in reversed(outgoing):
            if item["role"] == "user":
                item["content"] = [
                    {"type": "text", "text": item["content"]},
                    {"type": "image_url", "image_url": {"url": image_data_uri}}
                ]
                break

    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_INSTRUCTION}] + outgoing,
        "temperature": 0.7,
        "max_tokens": MAX_RESPONSE_TOKENS,
        "stream": False
    }

    errors = []
    retryable_statuses = {408, 409, 429, 500, 502, 503, 504}

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        for index, api_key in enumerate(OPENROUTER_API_KEYS, start=1):
            for attempt in range(MAX_RETRIES_PER_KEY):
                try:
                    logger.info(
                        "Trying OpenRouter key %s, attempt %s, model %s",
                        index, attempt + 1, model
                    )
                    headers = {
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {api_key}",
                        "X-Title": OPENROUTER_APP_NAME
                    }
                    if OPENROUTER_SITE_URL:
                        headers["HTTP-Referer"] = OPENROUTER_SITE_URL

                    response = await client.post(
                        OPENROUTER_URL,
                        headers=headers,
                        json=payload
                    )

                    if response.status_code == 200:
                        data = response.json()
                        choices = data.get("choices", [])
                        if choices:
                            reply = choices[0].get("message", {}).get("content", "")
                            if isinstance(reply, str) and reply.strip():
                                logger.info("OpenRouter succeeded using key %s", index)
                                return reply.strip()
                        errors.append(f"OpenRouter key {index}: Empty response")
                        break

                    status = response.status_code
                    errors.append(
                        f"OpenRouter key {index}: HTTP {status}: {response.text[:500]}"
                    )
                    logger.warning("OpenRouter key %s returned HTTP %s", index, status)
                    if status not in retryable_statuses:
                        break

                    retry_after = response.headers.get("retry-after")
                    try:
                        delay = (
                            min(max(float(retry_after), 1), 30)
                            if retry_after else 2 ** (attempt + 1)
                        )
                    except ValueError:
                        delay = 2 ** (attempt + 1)

                except httpx.TimeoutException:
                    errors.append(f"OpenRouter key {index}: Request timed out")
                    delay = 2 ** (attempt + 1)
                except httpx.TransportError:
                    errors.append(f"OpenRouter key {index}: Network error")
                    delay = 2 ** (attempt + 1)
                except Exception as error:
                    logger.exception("Unexpected OpenRouter error")
                    errors.append(f"OpenRouter key {index}: {str(error)}")
                    break

                if attempt < MAX_RETRIES_PER_KEY - 1:
                    await asyncio.sleep(delay + random.uniform(0, 1))

    logger.error("All OpenRouter keys failed: %s", errors)
    if any("401" in error for error in errors):
        return "An OpenRouter API key was rejected. Check your OpenRouter API keys."
    if any("402" in error for error in errors):
        return "OpenRouter credits or account balance may be insufficient."
    if any("403" in error for error in errors):
        return "OpenRouter denied access. Check model access and account permissions."
    if any("404" in error for error in errors):
        return f"OpenRouter model '{model}' was not found or is unavailable. Check your .env setting."
    if any("429" in error for error in errors):
        return "OpenRouter rate limit or usage quota reached. Please try again later."
    return "OpenRouter AI is temporarily unavailable. Check your API keys and server logs."

# ==================================================
# 9B. LOCAL SPEECH-TO-TEXT (FASTER-WHISPER)
# ==================================================
def _get_whisper_model():
    """Load the local Whisper model once, on first transcription request."""
    global _whisper_model
    if _whisper_model is None:
        with _whisper_model_lock:
            if _whisper_model is None:
                from faster_whisper import WhisperModel
                logger.info(
                    "Loading Faster-Whisper model '%s' (%s / %s)",
                    WHISPER_MODEL_NAME, WHISPER_DEVICE, WHISPER_COMPUTE_TYPE
                )
                _whisper_model = WhisperModel(
                    WHISPER_MODEL_NAME,
                    device=WHISPER_DEVICE,
                    compute_type=WHISPER_COMPUTE_TYPE
                )
                logger.info("Faster-Whisper model loaded")
    return _whisper_model

def _transcribe_audio_file(file_path: str):
    """Run CPU/GPU transcription outside FastAPI's event loop."""
    model = _get_whisper_model()
    segments, info = model.transcribe(
        file_path,
        beam_size=5,
        vad_filter=True
    )
    text = " ".join(segment.text.strip() for segment in segments).strip()
    return text, info.language

@app.post("/api/transcribe")
async def transcribe_audio(audio: UploadFile = File(...)):
    """Accept browser-recorded audio and return recognized text."""
    allowed_extensions = {".webm", ".wav", ".mp3", ".m4a", ".mp4", ".ogg", ".oga", ".mpeg", ".mpga", ".flac"}
    suffix = Path(audio.filename or "recording.webm").suffix.lower()
    if suffix not in allowed_extensions:
        suffix = ".webm"

    temp_path = None
    try:
        audio_bytes = await audio.read(MAX_AUDIO_BYTES + 1)
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="The audio recording is empty.")
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            raise HTTPException(status_code=413, detail="Audio is too large. Maximum size is 20 MB.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_audio:
            temp_audio.write(audio_bytes)
            temp_path = temp_audio.name

        recognized_text, language = await asyncio.to_thread(
            _transcribe_audio_file, temp_path
        )
        if not recognized_text:
            return {"text": "", "language": language, "message": "No speech was detected. Please try again."}
        return {"text": recognized_text, "language": language}

    except HTTPException:
        raise
    except ImportError:
        logger.exception("Faster-Whisper is not installed")
        raise HTTPException(
            status_code=503,
            detail="Speech recognition is not installed. Run: pip install faster-whisper python-multipart"
        )
    except Exception:
        logger.exception("Audio transcription failed")
        raise HTTPException(
            status_code=500,
            detail="Could not transcribe this audio. Check the audio format and server logs, then try again."
        )
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                logger.warning("Could not remove temporary audio file: %s", temp_path)
        await audio.close()

# ==================================================
# 10. MAIN CHAT ENDPOINT
# ==================================================
@app.post("/api/chat")
async def chat(request: ChatRequest):
    try:
        messages = prepare_contents(request.messages, request.message)
        if not messages:
            return JSONResponse(status_code=400, content={"reply": "Please enter a message first."})

        latest_question = next(
            (item["content"] for item in reversed(messages) if item["role"] == "user"), ""
        )
        if not latest_question:
            return JSONResponse(status_code=400, content={"reply": "Please send a valid message."})

        image_data_uri = None
        pdf_attached = False
        if request.image and request.pdf:
            message = "Please attach only one image or PDF at a time."
            return JSONResponse(status_code=400, content={"reply": message, "detail": message})

        if request.image:
            try:
                image_data_uri = validate_image(request.image)
            except ValueError as error:
                return JSONResponse(status_code=400, content={"reply": str(error), "detail": str(error)})

        if request.pdf:
            try:
                pdf_text, page_count = extract_pdf_text(request.pdf)
                pdf_attached = True
                latest_user = next((item for item in reversed(messages) if item["role"] == "user"), None)
                if latest_user is None:
                    raise ValueError("Please send a question with your PDF.")
                latest_user["content"] += (
                    "\n\n[PDF DOCUMENT: " + request.pdf.name[:180] +
                    f" | {page_count} pages]\n" + pdf_text +
                    "\n[END OF PDF DOCUMENT]"
                )
                # Re-apply the total request budget after adding PDF text. This
                # affects only the API payload, never the browser's saved chat.
                messages = prepare_contents(messages)
                latest_question = next(
                    (item["content"] for item in reversed(messages) if item["role"] == "user"), ""
                )
            except ValueError as error:
                return JSONResponse(status_code=400, content={"reply": str(error), "detail": str(error)})

        # Greetings and local database are used only for text-only messages.
        if not image_data_uri and not pdf_attached:
            # Real-time clock requests are handled before the database and AI APIs.
            clock_answer = time_reply(latest_question)
            if clock_answer:
                return {"reply": clock_answer, "source": "real_time_clock"}
            greeting = greeting_reply(latest_question)
            if greeting:
                return {"reply": greeting, "source": "greeting"}
            database_answer = search_database(latest_question)
            if database_answer:
                return {"reply": database_answer, "source": "database"}

        reply = await ask_groq(messages, image_data_uri)
        return {"reply": reply, "source": "groq_vision" if image_data_uri else ("groq_pdf" if pdf_attached else "groq")}
    except Exception:
        logger.exception("Chat endpoint error")
        return JSONResponse(status_code=500, content={"reply": "An unexpected server error occurred."})

# ==================================================
# 11. HEALTH CHECK
# ==================================================
@app.get("/api/health")
async def health():
    return {
        "status": "online",
        "app": "Galaxy Nova AI",
        "provider": "Groq" + (" with OpenRouter fallback" if OPENROUTER_API_KEYS else " (OpenRouter not configured)"),
        "model": MODEL,
        "vision_model": VISION_MODEL,
        "api_keys_loaded": len(API_KEYS),
        "openrouter_model": OPENROUTER_MODEL,
        "openrouter_vision_model": OPENROUTER_VISION_MODEL,
        "openrouter_api_keys_loaded": len(OPENROUTER_API_KEYS),
        "database_entries": len(DATABASE),
        "training_greetings": len(TRAINING_GREETINGS),
        "training_data_file_found": DATABASE_FILE.exists(),
        "image_upload_enabled": True,
        "pdf_upload_enabled": True,
        "max_chat_messages_sent_to_ai": MAX_CHAT_MESSAGES,
        "max_chat_history_chars_sent_to_ai": MAX_CHAT_HISTORY_CHARS,
        "max_pdf_text_chars_sent_to_ai": MAX_PDF_TEXT_CHARS,
        "max_image_bytes": MAX_IMAGE_BYTES,
        "max_response_tokens": MAX_RESPONSE_TOKENS,
        "speech_to_text_enabled": True,
        "speech_to_text_engine": "Faster-Whisper (local)",
        "whisper_model": WHISPER_MODEL_NAME,
        "time": datetime.now(timezone.utc).isoformat(),
        "default_timezone": DEFAULT_TIMEZONE,
        "real_time_clock_enabled": True
    }

# ==================================================
# 12. WEBSITE HOME PAGE
# ==================================================
@app.get("/")
async def home():
    index_file = BASE_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"app": "Galaxy Nova AI", "status": "online", "message": "Backend is running."}

# ==================================================
# 13. LOCAL SERVER START
# ==================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
