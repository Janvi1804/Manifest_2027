"""
Hero Voice Agent: Full Studio Application
Serves the Manifest 2027 Mirror Chamber UI with:
- Sentiment & Emotion Context Awareness
- Emotionally Attuned 7-Stage Brain
- Dynamic SSML Voice Modulation (rate & pitch) via Edge-TTS
- Zero-latency Barge-in (<10ms)
"""
import os
import re
import sys
import io
import time
import json
import asyncio
import tempfile
import webbrowser
from collections import deque, defaultdict
from typing import Optional, Dict, Any, List, Tuple

from contextlib import asynccontextmanager, nullcontext
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, StreamingResponse, Response
from pydantic import BaseModel
import uvicorn
import edge_tts
import aiohttp

from brain import GROUNDING_INVITATION, SCENE_INVITATION, HeroBrain
from memory_engine import detect_language_style
from config import (
    DEFAULT_VOICE, HINDI_VOICE, FEMALE_VOICE, CEREMONIAL_CLOSE_STATEMENT,
    USE_VPS_CLAUDE, VPS_CLAUDE_URL, VPS_CLAUDE_TOKEN, GEMINI_API_KEY,
    GROQ_API_KEY, GROQ_LLM_MODEL, GROQ_WHISPER_MODEL, MIRO_ACCESS_TOKEN,
    KOKORO_API_URL, KOKORO_API_KEY, KOKORO_DEFAULT_VOICE,
)
from miro_service import create_miro_manifestation_board
from dashboard_capture import (
    authorized_session, capture, capture_enabled, publish_miro_view,
    session_id as dashboard_session_id, sign_session, valid_email,
)
from ceremony_priming import offer_tier, roar_text

# Error tracking: fully opt-in via SENTRY_DSN. Without it this is a no-op, so an app with no
# DSN configured (local dev, or before the team sets one up) behaves exactly as before --
# this must never become a hard dependency for serving requests.
SENTRY_DSN = os.environ.get("SENTRY_DSN", "")
_sentry_enabled = False
if SENTRY_DSN:
    try:
        import sentry_sdk
        sentry_sdk.init(
            dsn=SENTRY_DSN,
            traces_sample_rate=0.1,
            environment=os.environ.get("VERCEL_ENV", "production"),
        )
        _sentry_enabled = True
    except Exception as e:
        print(f"[Sentry init failed, continuing without error tracking] {e}")


def _report_error(error_type: str, exc: Exception, extra: Optional[Dict[str, Any]] = None) -> None:
    """Record an error both locally (APP_METRICS, already polled by /api/metrics) and, if
    SENTRY_DSN is set, send it to Sentry so it alerts instead of only sitting in a
    maxlen=10 deque that nobody is watching."""
    APP_METRICS["recent_errors"].append({"type": error_type, "error": str(exc)[:120], "ts": int(time.time())})
    if _sentry_enabled:
        try:
            sentry_sdk.set_tag("error_type", error_type)
            if extra:
                sentry_sdk.set_context("error_extra", extra)
            sentry_sdk.capture_exception(exc)
        except Exception:
            pass

_HTTP_SESSION: Optional[aiohttp.ClientSession] = None
_HTTP_SESSION_LOOP: Optional[asyncio.AbstractEventLoop] = None
_LIFESPAN_ACTIVE = False


async def _prewarm_tts_cache():
    """Pre-warm common Stage 1 & Stage 7 TTS phrases in background without blocking startup."""
    phrases = [
        (
            "Hey, welcome! Let's take a few easy minutes to dream a little about your 2027 — no pressure at all. Before we start, what name should I call you?",
            "-3%",
            "+0Hz",
        ),
        (CEREMONIAL_CLOSE_STATEMENT, "-3%", "+0Hz"),
    ]
    for text, rate_val, pitch_val in phrases:
        try:
            await synthesize_tts_bytes(text, DEFAULT_VOICE, rate_val, pitch_val)
        except Exception:
            pass


@asynccontextmanager
async def _app_lifespan(_app: FastAPI):
    global _HTTP_SESSION, _HTTP_SESSION_LOOP, _LIFESPAN_ACTIVE
    _LIFESPAN_ACTIVE = True
    loop = asyncio.get_running_loop()
    connector = aiohttp.TCPConnector(limit=30, ttl_dns_cache=300)
    _HTTP_SESSION = aiohttp.ClientSession(connector=connector)
    _HTTP_SESSION_LOOP = loop
    prewarm_task = asyncio.create_task(_prewarm_tts_cache())
    try:
        yield
    finally:
        prewarm_task.cancel()
        try:
            await prewarm_task
        except asyncio.CancelledError:
            pass
        _LIFESPAN_ACTIVE = False
        if _HTTP_SESSION is not None and not _HTTP_SESSION.closed:
            await _HTTP_SESSION.close()
        _HTTP_SESSION = None
        _HTTP_SESSION_LOOP = None


app = FastAPI(title="Manifest 2027 Voice Agent", lifespan=_app_lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

APP_START_TIME = time.time()
APP_METRICS: Dict[str, Any] = {
    "total_turns": 0,
    "source_counts": {"ceremonial": 0, "gemini": 0, "claude": 0, "groq": 0, "fallback": 0},
    "tts_errors": 0,
    "total_latency_ms": 0.0,
    "recent_errors": deque(maxlen=10),
}


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response

# Per-IP rate limiter for the costly LLM/TTS endpoints. Backed by Upstash Redis (REST API,
# no SDK needed) when UPSTASH_REDIS_REST_URL/TOKEN are set, so the counter is shared across
# serverless instances and survives cold starts. Falls back to the original in-memory
# sliding window -- per-process only, resets on cold start -- whenever Redis isn't
# configured or a call to it fails, so this never becomes a hard dependency for the app
# to serve requests.
RATE_LIMIT_WINDOW_SEC = 60
RATE_LIMIT_MAX_REQUESTS = 20
RATE_LIMITED_PATHS = ("/api/chat", "/api/chat-stream", "/api/voice-turn", "/api/tts")
_rate_limit_hits: Dict[str, deque] = defaultdict(deque)

UPSTASH_REDIS_REST_URL = (os.environ.get("UPSTASH_REDIS_REST_URL") or "").rstrip("/")
UPSTASH_REDIS_REST_TOKEN = os.environ.get("UPSTASH_REDIS_REST_TOKEN") or ""
REDIS_RATE_LIMIT_ENABLED = bool(UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN)


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _rate_limit_in_memory(key: str) -> bool:
    """Returns True if the request is allowed. Pure per-process fallback."""
    now = time.time()
    hits = _rate_limit_hits[key]
    while hits and now - hits[0] > RATE_LIMIT_WINDOW_SEC:
        hits.popleft()
    if len(hits) >= RATE_LIMIT_MAX_REQUESTS:
        return False
    hits.append(now)
    return True


async def _rate_limit_redis(key: str) -> Optional[bool]:
    """Returns True/False (allowed/blocked) via Upstash's REST pipeline, or None if Redis is
    unreachable/misconfigured so the caller falls back to the in-memory limiter. Uses a fixed
    60s window keyed by the window's start second rather than a true sliding window -- INCR +
    EXPIRE in one pipelined call keeps this to a single round trip."""
    if not REDIS_RATE_LIMIT_ENABLED:
        return None
    window_key = f"ratelimit:{key}:{int(time.time() // RATE_LIMIT_WINDOW_SEC)}"
    try:
        session = await _get_http_session()
        owns_session = session is None
        if owns_session:
            session = aiohttp.ClientSession()
        try:
            async with session.post(
                f"{UPSTASH_REDIS_REST_URL}/pipeline",
                json=[["INCR", window_key], ["EXPIRE", window_key, str(RATE_LIMIT_WINDOW_SEC + 10)]],
                headers={"Authorization": f"Bearer {UPSTASH_REDIS_REST_TOKEN}"},
                timeout=aiohttp.ClientTimeout(total=1.5),
            ) as resp:
                if resp.status != 200:
                    return None
                results = await resp.json()
                count = results[0].get("result")
                if not isinstance(count, int):
                    return None
                return count <= RATE_LIMIT_MAX_REQUESTS
        finally:
            if owns_session:
                await session.close()
    except Exception:
        return None


@app.middleware("http")
async def rate_limit_costly_endpoints(request: Request, call_next):
    if request.url.path in RATE_LIMITED_PATHS:
        key = f"{_client_ip(request)}:{request.url.path}"
        allowed = await _rate_limit_redis(key)
        if allowed is None:
            allowed = _rate_limit_in_memory(key)
        if not allowed:
            return JSONResponse(
                {"success": False, "error": "Too many requests. Please slow down and try again shortly."},
                status_code=429,
            )
    return await call_next(request)

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
if not os.path.exists(STATIC_DIR):
    try:
        os.makedirs(STATIC_DIR, exist_ok=True)
    except OSError:
        pass

SESSION_STORE: Dict[str, HeroBrain] = {}
TTS_CACHE: Dict[str, bytes] = {}


async def _get_http_session() -> Optional[aiohttp.ClientSession]:
    """Return the lifespan-managed persistent aiohttp ClientSession when running in ASGI lifespan."""
    if not _LIFESPAN_ACTIVE:
        return None
    loop = asyncio.get_running_loop()
    if _HTTP_SESSION is not None and not _HTTP_SESSION.closed and _HTTP_SESSION_LOOP is loop:
        return _HTTP_SESSION
    return None

DASHBOARD_AGENT = "stt-tts"


class DashboardStartRequest(BaseModel):
    session_id: str
    email: str
    answers: Dict[str, Any]


@app.post("/api/dashboard/start")
async def start_dashboard_session(req: DashboardStartRequest):
    session = dashboard_session_id(req.session_id)
    email = req.email.strip().lower()
    if not session or not valid_email(email):
        return JSONResponse({"error": "A valid session and email are required."}, status_code=400)
    if not capture_enabled():
        return {"token": None}
    answers = dict(req.answers)
    roar = roar_text(answers)
    if roar:
        answers["offer_tier"] = offer_tier(roar)
    if not await capture(DASHBOARD_AGENT, session, "start", email=email, answers=answers):
        return JSONResponse({"error": "Could not save the session. Please retry."}, status_code=503)
    return {"token": sign_session(session)}


class DashboardStatusRequest(BaseModel):
    session_id: str
    dashboard_token: str
    status: str


@app.post("/api/dashboard/status")
async def update_dashboard_status(req: DashboardStatusRequest):
    session = authorized_session(req.session_id, req.dashboard_token)
    if not session:
        return JSONResponse({"error": "Unknown session."}, status_code=403)
    if req.status not in ("active", "interrupted"):
        return JSONResponse({"error": "Invalid status."}, status_code=400)
    if not await capture(DASHBOARD_AGENT, session, "status", status=req.status):
        return JSONResponse({"error": "Could not update session."}, status_code=503)
    return {"ok": True}


async def save_dashboard_turn(session_id, token, turn_id, user_text, result):
    session = authorized_session(session_id, token)
    if not session:
        return
    from uuid import uuid4
    base = turn_id[:75] if turn_id else uuid4().hex
    messages = [
        {"id": f"{base}:{role}", "speaker": role, "text": text[:20000]}
        for role, text in (("user", user_text), ("agent", result.get("hero_response")))
        if text and text.strip()
    ]
    if messages:
        await capture(DASHBOARD_AGENT, session, "messages", messages=messages)
    if result.get("is_finished"):
        await capture(DASHBOARD_AGENT, session, "status", status="completed")


class ChatRequest(BaseModel):
    user_message: str = ""
    was_interrupted: bool = False
    interrupted_heard_text: Optional[str] = ""
    turn_id: Optional[str] = None
    dashboard_token: Optional[str] = None
    current_stage: int = 1
    voice: Optional[str] = DEFAULT_VOICE
    context: Optional[Dict[str, Any]] = None
    audio_duration_sec: Optional[float] = 0.0
    session_id: Optional[str] = None


class MiroCreateRequest(BaseModel):
    session_id: Optional[str] = None
    board_data: Optional[Dict[str, Any]] = None
    miro_token: Optional[str] = None
    dashboard_token: Optional[str] = None


def _board_revision(board: Dict[str, Any]) -> int:
    value = board.get("revision")
    return value if type(value) is int and value >= 0 else 0


@app.get("/api/miro/status")
async def miro_status():
    return JSONResponse({"miro_configured": bool(MIRO_ACCESS_TOKEN)})


async def save_dashboard_board(session, result, token):
    if result.get("public_view_only") is True:
        status = "public"
    else:
        status = await asyncio.to_thread(publish_miro_view, result["board_id"], token)
    result["sharing_status"] = status
    result["public_view_only"] = status == "public"
    await capture(DASHBOARD_AGENT, session, "board", boardId=result["board_id"],
                  url=result["view_link"], status=status)


@app.post("/api/miro/create")
async def create_miro_board(req: MiroCreateRequest):
    dashboard_session = authorized_session(req.session_id, req.dashboard_token)
    token = (req.miro_token or "").strip() or MIRO_ACCESS_TOKEN
    if not token:
        if dashboard_session:
            await capture(DASHBOARD_AGENT, dashboard_session, "board", status="failed")
        return JSONResponse(
            {"success": False, "error": "MIRO_ACCESS_TOKEN is not configured."},
            status_code=400,
        )

    brain = SESSION_STORE.get(req.session_id) if req.session_id else None
    try:
        async with (brain.miro_board_lock if brain else nullcontext()):
            merged_board: Dict[str, Any] = dict(req.board_data or {})
            if brain:
                if brain.miro_board_result:
                    result = brain.miro_board_result
                    if dashboard_session:
                        await save_dashboard_board(dashboard_session, result, token)
                    return JSONResponse({"success": True, **result})
                await brain.flush_pending_extractions()
                submitted_goals = merged_board.get("goals") or {}
                submitted_is_final = isinstance(submitted_goals, dict) and submitted_goals.get("close") == "covered"
                if (not submitted_is_final or
                        (brain.is_finished and brain.board_revision >= _board_revision(merged_board))):
                    snapshot = brain.manifestation_data
                    merged_board.update({
                        key: value for key, value in snapshot.items()
                        if value or (brain.is_finished and key in brain.memory.manifestation)
                    })
            result = await create_miro_manifestation_board(merged_board, token)
            if dashboard_session:
                await save_dashboard_board(dashboard_session, result, token)
            if brain:
                brain.miro_board_result = result
            return JSONResponse({"success": True, **result})
    except Exception as e:
        if dashboard_session:
            await capture(DASHBOARD_AGENT, dashboard_session, "board", status="failed")
        _report_error("miro", e)
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

@app.get("/", response_class=HTMLResponse)
async def serve_agent_ui():
    """Serve the Manifest 2027 Mirror Chamber UI."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>Voice Agent UI file not found</h1>", status_code=404)

@app.get("/api/health")
async def health_check():
    """Health & readiness check for uptime monitors."""
    turns = APP_METRICS["total_turns"]
    avg_ms = round(APP_METRICS["total_latency_ms"] / turns, 1) if turns > 0 else 0.0
    return JSONResponse({
        "status": "ok",
        "service": "manifest-2027",
        "uptime_sec": round(time.time() - APP_START_TIME, 1),
        "checks": {
            "vps_claude_enabled": USE_VPS_CLAUDE,
            "vps_claude_configured": bool(USE_VPS_CLAUDE and VPS_CLAUDE_URL and VPS_CLAUDE_TOKEN),
            "gemini_configured": bool(GEMINI_API_KEY),
            "groq_configured": bool(GROQ_API_KEY),
            "groq_chat_model": GROQ_LLM_MODEL if GROQ_API_KEY else None,
            "tts_provider": "kokoro" if KOKORO_API_URL else ("groq-orpheus" if GROQ_API_KEY else "edge-tts"),
            "kokoro_configured": bool(KOKORO_API_URL),
            "active_sessions": len(SESSION_STORE),
            "tts_cache_size": len(TTS_CACHE),
        },
        "metrics": {
            "total_turns": turns,
            "avg_turn_latency_ms": avg_ms,
            "source_counts": APP_METRICS["source_counts"],
            "tts_errors": APP_METRICS["tts_errors"],
        },
    })


@app.get("/api/metrics")
async def get_metrics():
    """Structured telemetry & recent non-sensitive errors."""
    turns = APP_METRICS["total_turns"]
    return JSONResponse({
        "total_turns": turns,
        "avg_turn_latency_ms": round(APP_METRICS["total_latency_ms"] / turns, 1) if turns > 0 else 0.0,
        "source_counts": APP_METRICS["source_counts"],
        "tts_errors": APP_METRICS["tts_errors"],
        "recent_errors": list(APP_METRICS["recent_errors"]),
    })


@app.post("/api/reset")
async def reset_session(request: Request):
    """Explicitly wipe session memory for fresh user ceremony."""
    try:
        body = await request.json()
        sess_id = body.get("session_id")
        if sess_id and sess_id in SESSION_STORE:
            del SESSION_STORE[sess_id]
    except Exception:
        pass
    return JSONResponse({"success": True, "message": "Session reset cleanly"})

@app.get("/api/stt/status")
async def stt_status():
    """Report whether server-side Groq Whisper STT is configured."""
    return JSONResponse({
        "whisper_enabled": bool(GROQ_API_KEY),
        "provider": "groq-whisper" if GROQ_API_KEY else "web-speech-en-IN",
        "model": GROQ_WHISPER_MODEL if GROQ_API_KEY else None
    })

_WHISPER_HALLUCINATIONS = {
    "thank you", "thank you.", "thank you very much", "thanks", "thanks for watching",
    "thank you for watching", "you're welcome", "i am a very happy person",
    "i don't know if i'm not there", "i don't know if i'm not there.",
    "bye", "goodbye", "see you next time", "please subscribe", "subscribe",
    "subtitles by", "amara.org", "speaker name"
}


_VALID_SHORT_WORDS = {
    "yes", "yeah", "yep", "yup", "no", "nope", "skip", "pass", "next",
    "haan", "ha", "nahi", "na", "ok", "okay", "sure", "ready", "calm",
    "bold", "steady", "done", "stop", "wait", "hi", "hey", "hello", "home",
}


def _clean_whisper_response(data: Dict[str, Any]) -> str:
    """Filter out Whisper silence/noise hallucinations using segment no_speech_prob & logprob."""
    segments = data.get("segments")
    if isinstance(segments, list) and segments:
        kept: List[str] = []
        for idx, seg in enumerate(segments):
            seg_text = (seg.get("text") or "").strip()
            if not seg_text:
                continue
            no_speech = float(seg.get("no_speech_prob", 0.0) or 0.0)
            avg_logprob = float(seg.get("avg_logprob", 0.0) or 0.0)
            comp_ratio = float(seg.get("compression_ratio", 0.0) or 0.0)
            norm = re.sub(r"[^\w\s']", "", seg_text.lower()).strip()

            # Drop high no-speech, low-confidence noise, or repetitive Whisper loops.
            if no_speech >= 0.45 or avg_logprob <= -0.95 or comp_ratio >= 2.4:
                continue
            # Drop classic Whisper silence hallucinations ("Thank you.", "I am a very happy person.")
            if norm in _WHISPER_HALLUCINATIONS and (no_speech >= 0.15 or avg_logprob <= -0.45 or idx == len(segments) - 1):
                continue
            # Drop random 1-word mic bleed/noise, EXCEPT valid 1-word answers/commands ("yes", "skip", "haan").
            word_count = len(norm.split())
            if word_count <= 1 and norm not in _VALID_SHORT_WORDS and (no_speech >= 0.25 or avg_logprob <= -0.6):
                continue
            kept.append(seg_text)
        return " ".join(kept).strip()

    raw_text = (data.get("text") or "").strip()
    norm_raw = re.sub(r"[^\w\s']", "", raw_text.lower()).strip()
    if norm_raw in _WHISPER_HALLUCINATIONS:
        return ""
    return raw_text


async def _transcribe_whisper_bytes(audio_bytes: bytes, content_type: str = "audio/webm", user_name: str = "") -> str:
    """Transcribe raw audio bytes via Groq whisper-large-v3-turbo with persistent keep-alive pooling."""
    if not GROQ_API_KEY or not audio_bytes or len(audio_bytes) < 300:
        return ""
    ext = "mp4" if "mp4" in content_type else ("ogg" if "ogg" in content_type else "webm")
    form = aiohttp.FormData()
    form.add_field("file", audio_bytes, filename=f"speech.{ext}", content_type=content_type)
    form.add_field("model", GROQ_WHISPER_MODEL)
    # Lock output script to Roman/English letters so Hinglish stays verbatim in Roman script (never Devanagari, never translated).
    form.add_field("language", "en")
    form.add_field("prompt", "Verbatim Roman-script Hinglish and English, do not translate Hindi words: 2026 bahut exhausting raha, yaar main thak gayi, calm rehna hai, job aur ghar.")
    form.add_field("temperature", "0")
    form.add_field("response_format", "verbose_json")

    session = await _get_http_session()
    owns_session = session is None
    if owns_session:
        session = aiohttp.ClientSession()
    try:
        async with session.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            data=form,
            timeout=aiohttp.ClientTimeout(total=6.0)
        ) as resp:
            if resp.status != 200:
                err_txt = await resp.text()
                raise RuntimeError(f"Groq Whisper HTTP {resp.status}: {err_txt[:150]}")
            data = await resp.json()
            return _clean_whisper_response(data)
    finally:
        if owns_session:
            await session.close()


@app.post("/api/stt")
async def transcribe_whisper(request: Request, user_name: Optional[str] = ""):
    """Transcribe recorded browser audio via Groq Whisper API (supports Indian English & Hinglish)."""
    if not GROQ_API_KEY:
        return JSONResponse({"success": False, "error": "GROQ_API_KEY not configured"}, status_code=503)

    audio_bytes = await request.body()
    if not audio_bytes or len(audio_bytes) < 800:
        return JSONResponse({"success": True, "text": ""})

    content_type = request.headers.get("content-type", "audio/webm")
    try:
        text = await _transcribe_whisper_bytes(audio_bytes, content_type, user_name=user_name or "")
        return JSONResponse({"success": True, "text": text})
    except Exception as e:
        print(f"[Whisper STT Error] {e}")
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

def _naturalize_prosody(rate_val: str, pitch_val: str) -> Tuple[str, str]:
    """Keep Edge-TTS rate & pitch expressive so Hero's voice actually reflects the detected emotion.
    Bounds match the full range designed in emotion_engine.py's PROFILES (e.g. grief = -12%), since
    clamping tighter than that was silently flattening the emotional voice modulation to near-zero."""
    try:
        r = int(round(float(str(rate_val).replace("%", "").replace("+", "").strip())))
        r = max(-12, min(6, r))
        rate_clean = f"{r:+d}%"
    except Exception:
        rate_clean = "+0%"
    try:
        p = int(round(float(str(pitch_val).lower().replace("hz", "").replace("+", "").strip())))
        p = max(-2, min(2, p))
        pitch_clean = f"{p:+d}Hz"
    except Exception:
        pitch_clean = "+0Hz"
    return rate_clean, pitch_clean


async def synthesize_tts_bytes(text: str, voice_name: str, rate_val: str, pitch_val: str) -> Optional[bytes]:
    """Synthesize MP3 bytes with in-memory cache and natural emotional prosody."""
    if not text or not text.strip():
        return None
    is_multilingual = "Multilingual" in (voice_name or "")
    rate_clean, pitch_clean = ("+0%", "+0Hz") if is_multilingual else _naturalize_prosody(rate_val, pitch_val)
    cache_key = f"{voice_name}_{rate_clean}_{pitch_clean}_{text.strip()}"
    if cache_key in TTS_CACHE:
        return TTS_CACHE[cache_key]
    try:
        communicate = (
            edge_tts.Communicate(text, voice_name)
            if is_multilingual
            else edge_tts.Communicate(text, voice_name, rate=rate_clean, pitch=pitch_clean)
        )
        chunks = []
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                chunks.append(chunk["data"])
        audio_bytes = b"".join(chunks)
        if audio_bytes and len(TTS_CACHE) < 200:
            TTS_CACHE[cache_key] = audio_bytes
        return audio_bytes or None
    except Exception as e:
        APP_METRICS["tts_errors"] += 1
        _report_error("tts_inline", e)
        print(f"[TTS Inline Error] {e}")
        try:
            fallback = edge_tts.Communicate(text, DEFAULT_VOICE)
            chunks = [c["data"] async for c in fallback.stream() if c["type"] == "audio"]
            fb_bytes = b"".join(chunks)
            return fb_bytes or None
        except Exception:
            return None

def _get_or_restore_brain(
    session_id: Optional[str],
    context: Optional[Dict[str, Any]],
    current_stage: int,
) -> Tuple[str, HeroBrain]:
    import uuid
    sess_id = session_id
    if not sess_id or sess_id.strip() in ["", "default"]:
        sess_id = f"sess_{uuid.uuid4().hex[:12]}"

    board = (context or {}).get("manifestation_board")
    submitted_revision = _board_revision(board) if isinstance(board, dict) else 0
    cached_brain = SESSION_STORE.get(sess_id)
    if cached_brain is None or submitted_revision > cached_brain.board_revision:
        brain = HeroBrain(context=context or {})
        brain.board_revision = submitted_revision
        if isinstance(board, dict):
            for k, v in board.items():
                if k in brain.memory.manifestation and isinstance(v, str) and v:
                    if k == "grounding_story" and not brain._has_grounding_evidence(v):
                        continue
                    brain.memory.set_manifestation_insight(
                        k, str(v), turn_idx=0, snippet="session restore", explicit=True, confidence=0.9
                    )
            brain._sync_user_name_from_memory()
        if context and isinstance(context.get("skipped_fields"), list):
            brain.skipped_fields.update(str(f) for f in context["skipped_fields"] if f)
            for f in context["skipped_fields"]:
                if f:
                    brain.memory.reject_topic(str(f))
        if context and isinstance(context.get("recent_history"), list):
            for t in context["recent_history"][-12:]:
                if isinstance(t, dict) and t.get("text"):
                    spk = str(t.get("speaker", "user"))
                    txt = str(t.get("text", ""))
                    brain.history.append({"speaker": spk, "text": txt})
                    brain.memory.record_turn(spk, txt)
                    if spk == "hero" and txt.rstrip().endswith("?"):
                        brain._last_substantive_question = txt.strip()
                        if txt.endswith((GROUNDING_INVITATION, SCENE_INVITATION)) and txt.startswith("We can wrap up."):
                            brain.asked_for_finish_evidence = True
                            brain.close_requested = True
                        if txt.endswith(GROUNDING_INVITATION) and txt.startswith("We can wrap up soon."):
                            brain.asked_for_finish_evidence = True
                            brain.close_requested = True
            if any(turn["speaker"] == "hero" for turn in brain.history):
                if current_stage == 6:
                    brain.phase = "MIRROR"
                    brain.mirror_text_sent = True
                    brain.mirror_snapshot = brain.memory.export_manifestation_dict()
                elif current_stage == 7:
                    brain.phase = "DONE"
                    brain.mirror_text_sent = True
                    brain.is_finished = True
                    brain.mirror_snapshot = brain.memory.export_manifestation_dict()
        brain.turn_count = max(submitted_revision - 1, sum(turn["speaker"] == "user" for turn in brain.history))
        SESSION_STORE[sess_id] = brain
    else:
        brain = cached_brain
        if context:
            brain.context.update(context)

    brain.current_stage = current_stage
    return sess_id, brain


async def _execute_chat_turn(
    user_message: str,
    was_interrupted: bool,
    current_stage: int,
    voice: Optional[str],
    context: Optional[Dict[str, Any]],
    audio_duration_sec: float,
    session_id: Optional[str],
    extra_fields: Optional[Dict[str, Any]] = None,
    interrupted_heard_text: str = "",
    dashboard_token: Optional[str] = None,
    turn_id: Optional[str] = None,
) -> JSONResponse:
    """Shared turn execution + metrics logging for /api/chat and /api/voice-turn."""
    t0 = time.perf_counter()
    sess_id, brain = _get_or_restore_brain(session_id, context, current_stage)
    safe_user_message = (user_message or "")[:2000]

    t_llm = time.perf_counter()
    http_session = await _get_http_session()
    turn_result = await brain.process_turn_async(
        user_message=safe_user_message,
        was_interrupted=was_interrupted,
        audio_duration_sec=audio_duration_sec or 0.0,
        http_session=http_session,
        interrupted_heard_text=interrupted_heard_text,
    )
    llm_ms = round((time.perf_counter() - t_llm) * 1000, 1)

    # TTS is deliberately NOT synthesized here. Synthesizing it inline used to make
    # every /api/chat and /api/voice-turn call pay llm_ms + tts_ms sequentially, which
    # was the main cause of 9-13s turn latency. The frontend already knows how to fetch
    # audio for a hero_response asynchronously via GET /api/tts (see playSpeech's
    # directAudioUrl/audioBase64 fallback in MirrorChamber.tsx), so leaving audio_base64
    # unset here lets the text response return as soon as the LLM is done, while audio
    # loads in parallel instead of blocking it.
    emotion = turn_result.get("emotion", {})

    src = turn_result.get("source", "fallback")
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    APP_METRICS["total_turns"] += 1
    APP_METRICS["total_latency_ms"] += latency_ms
    APP_METRICS["source_counts"][src] = APP_METRICS["source_counts"].get(src, 0) + 1
    print(json.dumps({
        "event": "chat_turn",
        "stage": turn_result["current_stage"],
        "stage_name": turn_result["stage_name"],
        "source": src,
        "llm_ms": llm_ms,
        "latency_ms": latency_ms,
    }))

    payload = {
        "success": True,
        "session_id": sess_id,
        "source": src,
        "hero_response": turn_result["hero_response"],
        "audio_base64": None,
        "current_stage": turn_result["current_stage"],
        "stage_name": turn_result["stage_name"],
        "is_finished": turn_result["is_finished"],
        "was_interrupted": turn_result["was_interrupted"],
        "user_name": turn_result.get("manifestation_board", {}).get("user_name") or brain.user_name,
        "emotion": emotion,
        "prosody": turn_result.get("prosody", {}),
        "trajectory": turn_result.get("trajectory", []),
        "manifestation_board": turn_result.get("manifestation_board", {}),
        "skipped_fields": turn_result.get("skipped_fields", []),
    }
    if extra_fields:
        payload.update(extra_fields)
    await save_dashboard_turn(sess_id, dashboard_token, turn_id, safe_user_message, payload)
    return JSONResponse(payload)


@app.post("/api/chat")
async def process_chat_turn(req: ChatRequest):
    """Process text conversation turn with full isolated per-user session memory."""
    return await _execute_chat_turn(
        user_message=req.user_message,
        was_interrupted=req.was_interrupted,
        current_stage=req.current_stage,
        voice=req.voice,
        context=req.context,
        audio_duration_sec=req.audio_duration_sec or 0.0,
        session_id=req.session_id,
        interrupted_heard_text=req.interrupted_heard_text or "",
        dashboard_token=req.dashboard_token,
        turn_id=req.turn_id,
    )


@app.post("/api/chat-stream")
async def process_chat_turn_stream(req: ChatRequest, request: Request):
    """Stream LLM speech segments via SSE as tokens arrive so TTS starts on the first sentence."""
    import uuid
    sess_id, brain = _get_or_restore_brain(req.session_id, req.context, req.current_stage)
    turn_id = req.turn_id or f"turn_{uuid.uuid4().hex[:10]}"
    safe_user_message = (req.user_message or "")[:2000]
    http_session = await _get_http_session()
    dashboard_session = authorized_session(sess_id, req.dashboard_token)

    async def event_generator():
        t0 = time.perf_counter()
        delivered_segments = []
        finished = False
        try:
            if dashboard_session and safe_user_message.strip():
                await capture(DASHBOARD_AGENT, dashboard_session, "messages", messages=[
                    {"id": f"{turn_id[:75]}:user", "speaker": "user", "text": safe_user_message},
                ])
            async for ev in brain.stream_turn_async(
                user_message=safe_user_message,
                was_interrupted=req.was_interrupted,
                audio_duration_sec=req.audio_duration_sec or 0.0,
                http_session=http_session,
                interrupted_heard_text=req.interrupted_heard_text or "",
            ):
                if ev.get("event") == "segment":
                    if dashboard_session:
                        delivered_segments.append(ev["text"])
                    yield f"data: {json.dumps({'event': 'segment', 'turn_id': turn_id, 'session_id': sess_id, 'index': ev['index'], 'text': ev['text'], 'ttft_ms': ev.get('ttft_ms'), 'pause_before_ms': ev.get('pause_before_ms', 0)})}\n\n"
                elif ev.get("event") == "done":
                    tr = ev["payload"]
                    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                    APP_METRICS["total_turns"] += 1
                    APP_METRICS["total_latency_ms"] += latency_ms
                    src = tr.get("source", "fallback")
                    APP_METRICS["source_counts"][src] = APP_METRICS["source_counts"].get(src, 0) + 1
                    done_payload = {
                        "event": "done",
                        "turn_id": turn_id,
                        "success": True,
                        "session_id": sess_id,
                        "source": src,
                        "hero_response": tr["hero_response"],
                        "audio_base64": None,
                        "current_stage": tr["current_stage"],
                        "stage_name": tr["stage_name"],
                        "is_finished": tr["is_finished"],
                        "was_interrupted": tr["was_interrupted"],
                        "user_name": tr.get("manifestation_board", {}).get("user_name") or brain.user_name,
                        "emotion": tr.get("emotion", {}),
                        "prosody": tr.get("prosody", {}),
                        "trajectory": tr.get("trajectory", []),
                        "manifestation_board": tr.get("manifestation_board", {}),
                        "skipped_fields": tr.get("skipped_fields", []),
                        "ttft_ms": ev.get("ttft_ms"),
                        "latency_ms": latency_ms,
                    }
                    await save_dashboard_turn(sess_id, req.dashboard_token, turn_id, safe_user_message, done_payload)
                    finished = True
                    yield f"data: {json.dumps(done_payload)}\n\n"
        except asyncio.CancelledError:
            pass
        except Exception as e:
            _report_error("chat_stream", e)
            yield f"data: {json.dumps({'event': 'error', 'turn_id': turn_id, 'error': str(e)})}\n\n"
        finally:
            if dashboard_session and not finished and delivered_segments:
                await asyncio.shield(capture(DASHBOARD_AGENT, dashboard_session, "messages", messages=[
                    {"id": f"{turn_id[:75]}:partial", "speaker": "agent", "text": " ".join(delivered_segments)[:20000]},
                ]))

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/voice-turn")
async def process_voice_turn(
    request: Request,
    session_id: Optional[str] = None,
    current_stage: int = 1,
    voice: Optional[str] = DEFAULT_VOICE,
    audio_duration_sec: float = 0.0,
    user_name: Optional[str] = "",
):
    """Single-hop voice turn: Groq Whisper STT -> Brain -> Inline Edge-TTS."""
    if not GROQ_API_KEY:
        return JSONResponse({"success": False, "error": "GROQ_API_KEY not configured"}, status_code=503)

    audio_bytes = await request.body()
    content_type = request.headers.get("content-type", "audio/webm")
    t_stt = time.perf_counter()
    try:
        transcript = await _transcribe_whisper_bytes(audio_bytes, content_type)
    except Exception as e:
        _report_error("whisper_voice_turn", e)
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

    stt_ms = round((time.perf_counter() - t_stt) * 1000, 1)
    from brain import strip_speech_fillers
    cleaned_transcript = strip_speech_fillers(transcript) if transcript else ""
    # Ignore empty, non-word background noise, or pure vocal hesitation fillers ("hmm", "uhhh", "umm")
    if not cleaned_transcript or len(cleaned_transcript) < 2 or not any(c.isalpha() for c in cleaned_transcript):
        return JSONResponse({"success": True, "empty_speech": True, "ignored_filler": bool(transcript and transcript.strip()), "stt_ms": stt_ms})

    ctx = {"user_name": user_name} if user_name else {}
    return await _execute_chat_turn(
        user_message=cleaned_transcript,
        was_interrupted=False,
        current_stage=current_stage,
        voice=voice,
        context=ctx,
        audio_duration_sec=audio_duration_sec,
        session_id=session_id,
        extra_fields={"empty_speech": False, "user_transcript": cleaned_transcript, "stt_ms": stt_ms},
        dashboard_token=request.headers.get("x-manifest-session"),
        turn_id=request.headers.get("x-manifest-turn"),
    )

def _map_to_kokoro_voice(voice_name: str) -> str:
    """Map UI/Edge-TTS voice identifiers to Kokoro-82M voice IDs."""
    v = (voice_name or "").lower()
    if re.fullmatch(r"(?:af|am|bf|bm)_[a-z]+", v):
        return v
    if any(k in v for k in ("ava", "neerja", "aria", "jenny", "female")):
        return "af_heart"
    if any(k in v for k in ("prabhat", "andrew", "brian", "male")):
        return "am_michael"
    return KOKORO_DEFAULT_VOICE


def _rate_to_kokoro_speed(rate_val: str) -> float:
    """Convert Edge-TTS percentage rate (e.g. '-6%', '+4%') into Kokoro playback speed."""
    try:
        pct = float(str(rate_val).replace("%", "").replace("+", "").strip())
        return max(0.85, min(1.15, round(1.0 + pct / 100.0, 2)))
    except Exception:
        return 1.0


def _map_to_groq_orpheus_voice(voice_name: str) -> str:
    """Map UI voice identifiers to Groq Orpheus TTS voices (troy, autumn, diana, hannah, austin, daniel)."""
    v = (voice_name or "").lower()
    if "ava" in v or "aria" in v:
        return "diana"
    if "emma" in v or "neerja" in v:
        return "hannah"
    if any(k in v for k in ("jenny", "female", "af_", "bf_")):
        return "autumn"
    return "troy"


_ORPHEUS_COOLDOWN_UNTIL = 0.0
USE_GROQ_ORPHEUS = os.getenv("USE_GROQ_ORPHEUS", "false").lower() in ("true", "1", "yes")


async def _synthesize_groq_orpheus_wav(text: str, voice_name: str) -> Optional[bytes]:
    """Synthesize expressive WAV audio via Groq Orpheus TTS (canopylabs/orpheus-v1-english)."""
    global _ORPHEUS_COOLDOWN_UNTIL
    if not USE_GROQ_ORPHEUS or not GROQ_API_KEY or time.time() < _ORPHEUS_COOLDOWN_UNTIL:
        return None
    orpheus_voice = _map_to_groq_orpheus_voice(voice_name)
    session = await _get_http_session()
    owns_session = session is None
    if owns_session:
        session = aiohttp.ClientSession()
    try:
        async with session.post(
            "https://api.groq.com/openai/v1/audio/speech",
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": "canopylabs/orpheus-v1-english",
                "input": text.strip()[:1000],
                "voice": orpheus_voice,
                "response_format": "wav",
            },
            timeout=aiohttp.ClientTimeout(total=6.0, connect=2.5),
        ) as resp:
            if resp.status == 200:
                data = await resp.read()
                return data if data and len(data) > 200 else None
            err_txt = await resp.text()
            print(f"[Groq Orpheus TTS HTTP {resp.status}] {err_txt[:150]}")
            return None
    except Exception as ge:
        print(f"[Groq Orpheus TTS Error] {ge}")
        return None
    finally:
        if owns_session:
            await session.close()


@app.get("/api/tts")
async def generate_tts(
    text: str, 
    voice: Optional[str] = DEFAULT_VOICE,
    rate: Optional[str] = "+0%",
    pitch: Optional[str] = "+0Hz"
):
    """Synthesize speech via Groq Orpheus TTS (or KOKORO_API_URL) with Edge-TTS fallback."""
    global _ORPHEUS_COOLDOWN_UNTIL
    if not text or not text.strip():
        return JSONResponse({"error": "Empty text"}, status_code=400)
    
    voice_name = voice or DEFAULT_VOICE
    has_devanagari = bool(re.search(r"[\u0900-\u097F]", text))
    detected_lang = detect_language_style(text)
    is_hindi_or_hinglish = has_devanagari or detected_lang in ("hi", "hinglish")
    # Route Hindi & Roman-script Hinglish to Indian neural voices for natural pronunciation of Hindi words & Indian names.
    if is_hindi_or_hinglish:
        edge_voice_name = "hi-IN-SwaraNeural" if ("ava" in voice_name.lower() or "female" in voice_name.lower()) else "hi-IN-MadhurNeural"
    else:
        edge_voice_name = "en-US-JennyNeural" if (
            "ava" in voice_name.lower() or re.fullmatch(r"(?:af|am|bf|bm)_[a-z]+", voice_name.lower())
        ) else voice_name
    rate_val = rate if (rate and rate != "+0%") else "+6%"
    pitch_val = pitch if (pitch and pitch != "+0Hz") else "+3Hz"
    use_orpheus = (not is_hindi_or_hinglish) and (not KOKORO_API_URL) and USE_GROQ_ORPHEUS and GROQ_API_KEY and time.time() >= _ORPHEUS_COOLDOWN_UNTIL
    provider_tag = "kokoro" if KOKORO_API_URL else ("groq-orpheus" if use_orpheus else "edge")
    
    cache_voice = _map_to_kokoro_voice(voice_name) if provider_tag == "kokoro" else edge_voice_name
    cache_key = f"{provider_tag}_{cache_voice}_{rate_val}_{pitch_val}_{text.strip()}"
    if cache_key in TTS_CACHE:
        cached_bytes = TTS_CACHE[cache_key]
        cached_mime = "audio/wav" if cached_bytes[:4] == b"RIFF" else "audio/mpeg"
        return Response(
            content=cached_bytes,
            media_type=cached_mime,
            headers={
                "Content-Length": str(len(cached_bytes)),
                "Accept-Ranges": "bytes",
                "Cache-Control": "public, max-age=86400",
                "X-TTS-Cache": "HIT",
                "X-TTS-Provider": provider_tag,
            }
        )

    if use_orpheus:
        orpheus_voice = _map_to_groq_orpheus_voice(voice_name)
        session = await _get_http_session()
        owns_session = session is None
        if owns_session:
            session = aiohttp.ClientSession()
        try:
            resp = await session.post(
                "https://api.groq.com/openai/v1/audio/speech",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "canopylabs/orpheus-v1-english",
                    "input": text.strip()[:1000],
                    "voice": orpheus_voice,
                    "response_format": "wav",
                },
                timeout=aiohttp.ClientTimeout(total=1.8, connect=1.0, sock_read=1.5),
            )
            if resp.status == 200:
                async def _stream_orpheus_and_cache():
                    chunks = []
                    try:
                        async for data in resp.content.iter_chunked(4096):
                            if data:
                                chunks.append(data)
                                yield data
                    finally:
                        resp.release()
                        if owns_session:
                            await session.close()
                        wav_bytes = b"".join(chunks)
                        if wav_bytes and len(wav_bytes) > 200 and len(TTS_CACHE) < 200:
                            TTS_CACHE[cache_key] = wav_bytes

                return StreamingResponse(
                    _stream_orpheus_and_cache(),
                    media_type="audio/wav",
                    headers={
                        "Cache-Control": "no-cache",
                        "Content-Disposition": "inline; filename=speech.wav",
                        "X-TTS-Cache": "MISS",
                        "X-TTS-Provider": "groq-orpheus",
                    },
                )
            else:
                err_txt = await resp.text()
                print(f"[Groq Orpheus TTS HTTP {resp.status}] {err_txt[:150]}")
                if resp.status in (400, 401, 403, 429):
                    _ORPHEUS_COOLDOWN_UNTIL = time.time() + 600.0
                resp.release()
                if owns_session:
                    await session.close()
        except Exception as ge:
            print(f"[Groq Orpheus TTS Error] {ge}")
            if owns_session:
                await session.close()
    
    async def _stream_kokoro():
        kokoro_voice = _map_to_kokoro_voice(voice_name)
        kokoro_speed = _rate_to_kokoro_speed(rate_val)
        req_headers = {"Content-Type": "application/json"}
        if KOKORO_API_KEY:
            req_headers["Authorization"] = f"Bearer {KOKORO_API_KEY}"
        session = await _get_http_session()
        owns_session = session is None
        if owns_session:
            session = aiohttp.ClientSession()
        kokoro_endpoint = (
            KOKORO_API_URL
            if KOKORO_API_URL.endswith("/audio/speech")
            else (
                f"{KOKORO_API_URL}/audio/speech"
                if KOKORO_API_URL.endswith("/v1/openai") or KOKORO_API_URL.endswith("/v1")
                else f"{KOKORO_API_URL}/v1/audio/speech"
            )
        )
        kokoro_model = "hexgrad/Kokoro-82M" if "deepinfra.com" in KOKORO_API_URL.lower() else "kokoro"
        try:
            async with session.post(
                kokoro_endpoint,
                headers=req_headers,
                json={
                    "model": kokoro_model,
                    "input": text.strip(),
                    "voice": kokoro_voice,
                    "response_format": "mp3",
                    "speed": kokoro_speed,
                },
                timeout=aiohttp.ClientTimeout(total=8.0, connect=3.0),
            ) as resp:
                if resp.status == 200:
                    async for data in resp.content.iter_chunked(4096):
                        if data:
                            yield data
                else:
                    print(f"[Kokoro TTS HTTP {resp.status}] falling back to Edge-TTS")
        except Exception as ke:
            print(f"[Kokoro TTS Error] {ke} — falling back to Edge-TTS")
        finally:
            if owns_session:
                await session.close()


    if KOKORO_API_URL:
        stream = _stream_kokoro()
        first_chunk = await anext(stream, None)
        if first_chunk:
            async def _kokoro_response():
                chunks = [first_chunk]
                try:
                    yield first_chunk
                    async for data in stream:
                        chunks.append(data)
                        yield data
                finally:
                    await stream.aclose()
                if len(TTS_CACHE) < 200:
                    TTS_CACHE[cache_key] = b"".join(chunks)

            return StreamingResponse(
                _kokoro_response(), media_type="audio/mpeg",
                headers={"Cache-Control": "no-cache", "X-TTS-Provider": "kokoro", "X-TTS-Cache": "MISS"},
            )
        provider_tag = "edge"
        cache_key = f"edge_{edge_voice_name}_{rate_val}_{pitch_val}_{text.strip()}"

    async def _stream_and_cache():
        chunks = []
        if not chunks:
            try:
                is_multilingual = "Multilingual" in (edge_voice_name or "")
                communicate = (
                    edge_tts.Communicate(text, edge_voice_name)
                    if is_multilingual
                    else edge_tts.Communicate(text, edge_voice_name, rate=rate_val, pitch=pitch_val)
                )
                stream_iter = communicate.stream().__aiter__()
                while True:
                    try:
                        chunk_timeout = 5.0 if not chunks else 10.0
                        chunk = await asyncio.wait_for(stream_iter.__anext__(), timeout=chunk_timeout)
                    except StopAsyncIteration:
                        break
                    if chunk["type"] == "audio":
                        chunks.append(chunk["data"])
                        yield chunk["data"]
            except Exception as e:
                print(f"[TTS Stream Error] {e}")
                if not chunks:
                    try:
                        fallback = edge_tts.Communicate(text, edge_voice_name)
                        fb_iter = fallback.stream().__aiter__()
                        while True:
                            try:
                                chunk = await asyncio.wait_for(fb_iter.__anext__(), timeout=4.0)
                            except StopAsyncIteration:
                                break
                            if chunk["type"] == "audio":
                                chunks.append(chunk["data"])
                                yield chunk["data"]
                    except Exception as e2:
                        print(f"[TTS Fallback Error] {e2}")

        audio_bytes = b"".join(chunks)
        if audio_bytes and len(TTS_CACHE) < 200:
            TTS_CACHE[cache_key] = audio_bytes

    return StreamingResponse(
        _stream_and_cache(),
        media_type="audio/mpeg",
        headers={
            "Cache-Control": "no-cache",
            "Content-Disposition": "inline; filename=speech.mp3",
            "X-TTS-Cache": "MISS",
            "X-TTS-Provider": provider_tag,
        }
    )

def run_app(port: int = 8000, open_browser: bool = False):
    print("=" * 65)
    print("🕯️  HERO: MANIFEST 2027 VOICE AGENT STUDIO")
    print(f"🌐  Server running at: http://localhost:{port}")
    print("🧠  Features: Sentiment & Emotion Engine | 7-Stage Brain | Edge-TTS")
    print("=" * 65)
    
    if open_browser:
        try:
            webbrowser.open(f"http://localhost:{port}")
        except Exception:
            pass
            
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")

if __name__ == "__main__":
    port = 8000
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        port = int(sys.argv[1])
    run_app(port=port)
