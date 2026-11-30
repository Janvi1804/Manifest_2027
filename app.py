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
from typing import Optional, Dict, Any, List

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, StreamingResponse, Response
from pydantic import BaseModel
import uvicorn
import edge_tts
import aiohttp

from brain import HeroBrain
from config import (
    DEFAULT_VOICE, HINDI_VOICE, FEMALE_VOICE, CEREMONIAL_CLOSE_STATEMENT,
    USE_VPS_CLAUDE, GROQ_API_KEY, GROQ_WHISPER_MODEL, MIRO_ACCESS_TOKEN,
    KOKORO_API_URL, KOKORO_API_KEY, KOKORO_DEFAULT_VOICE,
)
from miro_service import create_miro_manifestation_board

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
_PIPER_VOICES: Dict[str, Any] = {}
_PIPER_LOCK: Optional[asyncio.Lock] = None
_PIPER_DISABLED = False

_PIPER_VOICE_URLS = {
    "ryan": (
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/ryan/medium/en_US-ryan-medium.onnx",
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/ryan/medium/en_US-ryan-medium.onnx.json",
    ),
    "amy": (
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx",
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx.json",
    ),
}


def _map_to_piper_voice_key(voice_name: str) -> str:
    v = (voice_name or "").lower()
    if any(k in v for k in ("ava", "neerja", "aria", "jenny", "female", "amy", "af_", "bf_")):
        return "amy"
    return "ryan"


async def _download_file(url: str, dest_path: str) -> None:
    tmp_path = f"{dest_path}.part"
    session = await _get_http_session()
    owns_session = session is None
    if owns_session:
        session = aiohttp.ClientSession()
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=45.0, connect=8.0), allow_redirects=True) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Download failed HTTP {resp.status} for {url}")
            with open(tmp_path, "wb") as f:
                async for chunk in resp.content.iter_chunked(65536):
                    if chunk:
                        f.write(chunk)
        os.replace(tmp_path, dest_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        if owns_session:
            await session.close()


async def _get_piper_voice(voice_key: str = "ryan"):
    """Lazy-load Piper TTS ONNX voice in /tmp/piper (fast CPU synthesis, 0 rate limits)."""
    global _PIPER_LOCK, _PIPER_DISABLED
    if voice_key in _PIPER_VOICES:
        return _PIPER_VOICES[voice_key]
    if _PIPER_DISABLED:
        return None
    if _PIPER_LOCK is None:
        _PIPER_LOCK = asyncio.Lock()
    async with _PIPER_LOCK:
        if voice_key in _PIPER_VOICES:
            return _PIPER_VOICES[voice_key]
        if _PIPER_DISABLED:
            return None
        try:
            from piper import PiperVoice
            onnx_url, json_url = _PIPER_VOICE_URLS.get(voice_key, _PIPER_VOICE_URLS["ryan"])
            cache_dir = os.path.join(tempfile.gettempdir(), "piper_voices")
            os.makedirs(cache_dir, exist_ok=True)
            onnx_path = os.path.join(cache_dir, f"{voice_key}.onnx")
            json_path = os.path.join(cache_dir, f"{voice_key}.onnx.json")
            if not os.path.exists(onnx_path):
                await _download_file(onnx_url, onnx_path)
            if not os.path.exists(json_path):
                await _download_file(json_url, json_path)
            voice_obj = await asyncio.to_thread(PiperVoice.load, onnx_path)
            _PIPER_VOICES[voice_key] = voice_obj
            return voice_obj
        except Exception as e:
            print(f"[Piper TTS Init Fallback] {e}")
            _PIPER_DISABLED = True
            return None


async def _synthesize_piper_wav(text: str, voice_name: str) -> Optional[bytes]:
    """Synthesize WAV bytes via Piper TTS in a worker thread."""
    import wave
    key = _map_to_piper_voice_key(voice_name)
    voice_obj = await _get_piper_voice(key)
    if voice_obj is None:
        return None

    def _run():
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            voice_obj.synthesize(text.strip(), wf)
        return buf.getvalue()

    return await asyncio.to_thread(_run)


async def _prewarm_tts_cache():
    """Pre-warm Piper default voice & common phrases in background without blocking startup."""
    try:
        await _get_piper_voice("ryan")
    except Exception:
        pass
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
RATE_LIMITED_PATHS = ("/api/chat", "/api/voice-turn", "/api/tts")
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

class ChatRequest(BaseModel):
    user_message: str = ""
    was_interrupted: bool = False
    current_stage: int = 1
    voice: Optional[str] = DEFAULT_VOICE
    context: Optional[Dict[str, Any]] = None
    audio_duration_sec: Optional[float] = 0.0
    session_id: Optional[str] = None


class MiroCreateRequest(BaseModel):
    session_id: Optional[str] = None
    board_data: Optional[Dict[str, Any]] = None
    miro_token: Optional[str] = None


@app.get("/api/miro/status")
async def miro_status():
    return JSONResponse({"miro_configured": bool(MIRO_ACCESS_TOKEN)})


@app.post("/api/miro/create")
async def create_miro_board(req: MiroCreateRequest):
    token = (req.miro_token or "").strip() or MIRO_ACCESS_TOKEN
    if not token:
        return JSONResponse(
            {"success": False, "error": "MIRO_ACCESS_TOKEN is not configured."},
            status_code=400,
        )

    merged_board: Dict[str, Any] = dict(req.board_data or {})
    if req.session_id and req.session_id in SESSION_STORE:
        session_board = SESSION_STORE[req.session_id].manifestation_data or {}
        for k, v in session_board.items():
            if v and not merged_board.get(k):
                merged_board[k] = v

    try:
        result = await create_miro_manifestation_board(merged_board, token)
        return JSONResponse({"success": True, **result})
    except Exception as e:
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
            "groq_configured": bool(GROQ_API_KEY),
            "tts_provider": "piper",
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
    "bye", "goodbye", "see you next time", "please subscribe", "subscribe",
    "subtitles by", "amara.org"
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
            norm = re.sub(r"[^\w\s']", "", seg_text.lower()).strip()

            # Drop high no-speech or very low-confidence noise segments. Tightened from
            # 0.55/-1.2 since background chatter/distant talk was slipping through as
            # low-but-nonzero confidence "speech".
            if no_speech >= 0.42 or avg_logprob <= -0.85:
                continue
            # Drop classic Whisper silence hallucinations ("Thank you.", "I am a very happy person.")
            if norm in _WHISPER_HALLUCINATIONS and (no_speech >= 0.15 or avg_logprob <= -0.45 or idx == len(segments) - 1):
                continue
            # Ultra-short one-word fragments ("so", "the", "um") with anything less than
            # strong confidence are almost always mic bleed/noise, not a real utterance.
            word_count = len(norm.split())
            if word_count <= 1 and (no_speech >= 0.25 or avg_logprob <= -0.6):
                continue
            kept.append(seg_text)
        return " ".join(kept).strip()

    raw_text = (data.get("text") or "").strip()
    norm_raw = re.sub(r"[^\w\s']", "", raw_text.lower()).strip()
    if norm_raw in _WHISPER_HALLUCINATIONS:
        return ""
    return raw_text


async def _transcribe_whisper_bytes(audio_bytes: bytes, content_type: str = "audio/webm") -> str:
    """Transcribe raw audio bytes via Groq whisper-large-v3-turbo with persistent keep-alive pooling."""
    if not GROQ_API_KEY or not audio_bytes or len(audio_bytes) < 800:
        return ""
    ext = "mp4" if "mp4" in content_type else ("ogg" if "ogg" in content_type else "webm")
    form = aiohttp.FormData()
    form.add_field("file", audio_bytes, filename=f"speech.{ext}", content_type=content_type)
    form.add_field("model", GROQ_WHISPER_MODEL)
    form.add_field("language", "en")
    form.add_field("temperature", "0")
    form.add_field("response_format", "verbose_json")
    # Generic domain-context hint only — do NOT bias toward any specific person's name here,
    # since that skews Whisper's transcription of other users' names.
    form.add_field("prompt", "Manifest 2027, a calm conversation about personal goals and milestones.")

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
async def transcribe_whisper(request: Request):
    """Transcribe recorded browser audio via Groq Whisper API (supports Indian English & Hinglish)."""
    if not GROQ_API_KEY:
        return JSONResponse({"success": False, "error": "GROQ_API_KEY not configured"}, status_code=503)

    audio_bytes = await request.body()
    if not audio_bytes or len(audio_bytes) < 800:
        return JSONResponse({"success": True, "text": ""})

    content_type = request.headers.get("content-type", "audio/webm")
    try:
        text = await _transcribe_whisper_bytes(audio_bytes, content_type)
        return JSONResponse({"success": True, "text": text})
    except Exception as e:
        print(f"[Whisper STT Error] {e}")
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

def _naturalize_prosody(rate_val: str, pitch_val: str) -> tuple[str, str]:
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

async def _execute_chat_turn(
    user_message: str,
    was_interrupted: bool,
    current_stage: int,
    voice: Optional[str],
    context: Optional[Dict[str, Any]],
    audio_duration_sec: float,
    session_id: Optional[str],
    extra_fields: Optional[Dict[str, Any]] = None,
) -> JSONResponse:
    """Shared turn execution + inline TTS + metrics logging for /api/chat and /api/voice-turn."""
    t0 = time.perf_counter()
    import uuid
    sess_id = session_id
    if not sess_id or sess_id.strip() in ["", "default"]:
        sess_id = f"sess_{uuid.uuid4().hex[:12]}"

    safe_user_message = (user_message or "")[:2000]

    if sess_id not in SESSION_STORE:
        brain = HeroBrain(context=context or {})
        # Stateless fallback restore (e.g. serverless cold-start) if client passes backup state
        if context and isinstance(context.get("manifestation_board"), dict):
            for k, v in context["manifestation_board"].items():
                if k in brain.manifestation_data and v:
                    brain.manifestation_data[k] = v
            if brain.manifestation_data.get("user_name") and not brain.user_name:
                brain.user_name = str(brain.manifestation_data["user_name"]).strip()
        if context and isinstance(context.get("recent_history"), list):
            brain.history = [
                {"speaker": str(t.get("speaker", "user")), "text": str(t.get("text", ""))}
                for t in context["recent_history"][-8:]
                if isinstance(t, dict) and t.get("text")
            ]
        SESSION_STORE[sess_id] = brain
    else:
        brain = SESSION_STORE[sess_id]
        if context:
            brain.context.update(context)

    brain.current_stage = current_stage

    t_llm = time.perf_counter()
    http_session = await _get_http_session()
    turn_result = await brain.process_turn_async(
        user_message=safe_user_message,
        was_interrupted=was_interrupted,
        audio_duration_sec=audio_duration_sec or 0.0,
        http_session=http_session,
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
        "manifestation_board": turn_result.get("manifestation_board", {})
    }
    if extra_fields:
        payload.update(extra_fields)
    return JSONResponse(payload)


@app.post("/api/chat")
async def process_chat_turn(req: ChatRequest):
    """Process text conversation turn with full isolated per-user session memory and inline TTS."""
    return await _execute_chat_turn(
        user_message=req.user_message,
        was_interrupted=req.was_interrupted,
        current_stage=req.current_stage,
        voice=req.voice,
        context=req.context,
        audio_duration_sec=req.audio_duration_sec or 0.0,
        session_id=req.session_id,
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
    )

def _map_to_kokoro_voice(voice_name: str) -> str:
    """Map UI/Edge-TTS voice identifiers to Kokoro-82M voice IDs."""
    v = (voice_name or "").lower()
    if any(k in v for k in ("ava", "neerja", "aria", "jenny", "female", "af_", "bf_")):
        return "af_heart"
    if "prabhat" in v or "andrew" in v or "brian" in v or "male" in v:
        return "am_michael"
    if any(v.startswith(p) for p in ("af_", "am_", "bf_", "bm_")):
        return voice_name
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
    if any(k in v for k in ("ava", "neerja", "aria", "jenny", "female", "af_", "bf_")):
        return "autumn"
    return "troy"


async def _synthesize_groq_orpheus_wav(text: str, voice_name: str) -> Optional[bytes]:
    """Synthesize expressive WAV audio via Groq Orpheus TTS (canopylabs/orpheus-v1-english)."""
    if not GROQ_API_KEY:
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
    if not text or not text.strip():
        return JSONResponse({"error": "Empty text"}, status_code=400)
    
    voice_name = voice or DEFAULT_VOICE
    rate_val = rate or "+0%"
    pitch_val = pitch or "+0Hz"
    provider_tag = "piper"
    
    cache_key = f"{provider_tag}_{voice_name}_{rate_val}_{pitch_val}_{text.strip()}"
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

    if not _PIPER_DISABLED:
        try:
            piper_wav = await asyncio.wait_for(_synthesize_piper_wav(text, voice_name), timeout=8.0)
            if piper_wav and len(piper_wav) > 200:
                if len(TTS_CACHE) < 200:
                    TTS_CACHE[cache_key] = piper_wav
                return Response(
                    content=piper_wav,
                    media_type="audio/wav",
                    headers={
                        "Content-Length": str(len(piper_wav)),
                        "Accept-Ranges": "bytes",
                        "Cache-Control": "no-cache",
                        "X-TTS-Cache": "MISS",
                        "X-TTS-Provider": "piper",
                    },
                )
        except Exception as pe:
            print(f"[Piper TTS Fallback] {pe}")

    if not KOKORO_API_URL and GROQ_API_KEY:
        wav_bytes = await _synthesize_groq_orpheus_wav(text, voice_name)
        if wav_bytes:
            if len(TTS_CACHE) < 200:
                TTS_CACHE[cache_key] = wav_bytes
            return Response(
                content=wav_bytes,
                media_type="audio/wav",
                headers={
                    "Content-Length": str(len(wav_bytes)),
                    "Accept-Ranges": "bytes",
                    "Cache-Control": "no-cache",
                    "X-TTS-Cache": "MISS",
                    "X-TTS-Provider": "groq-orpheus",
                },
            )
    
    async def _stream_and_cache():
        """Try Kokoro TTS HTTP stream first when configured, falling back to Edge-TTS."""
        chunks = []

        if KOKORO_API_URL:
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
                                chunks.append(data)
                                yield data
                    else:
                        print(f"[Kokoro TTS HTTP {resp.status}] falling back to Edge-TTS")
            except Exception as ke:
                print(f"[Kokoro TTS Error] {ke} — falling back to Edge-TTS")
            finally:
                if owns_session:
                    await session.close()

        if not chunks:
            try:
                is_multilingual = "Multilingual" in (voice_name or "")
                communicate = (
                    edge_tts.Communicate(text, voice_name)
                    if is_multilingual
                    else edge_tts.Communicate(text, voice_name, rate=rate_val, pitch=pitch_val)
                )
                stream_iter = communicate.stream().__aiter__()
                while True:
                    try:
                        chunk = await asyncio.wait_for(stream_iter.__anext__(), timeout=5.0)
                    except StopAsyncIteration:
                        break
                    if chunk["type"] == "audio":
                        chunks.append(chunk["data"])
                        yield chunk["data"]
            except Exception as e:
                print(f"[TTS Stream Error] {e}")
                if not chunks:
                    try:
                        fallback = edge_tts.Communicate(text, voice_name)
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
