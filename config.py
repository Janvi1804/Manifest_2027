"""
Configuration for Hero: Manifest 2027 Voice Agent
"""
import os

# Voice Configuration (Warm, expressive Multilingual Neural voices)
DEFAULT_VOICE = "en-US-AvaNeural"                 # Warm, empathetic, expressive default voice
HINDI_VOICE = "hi-IN-MadhurNeural"                  # Natural Hindi/Hinglish voice
FEMALE_VOICE = "en-US-AvaMultilingualNeural"        # Warm, expressive feminine voice

# Speech-To-Text Configuration
STT_ENERGY_THRESHOLD = 300                      # Microphone sensitivity threshold
STT_PAUSE_THRESHOLD = 0.8                       # Seconds of silence indicating end of utterance
STT_PHRASE_TIME_LIMIT = 15                      # Max length of a single utterance in seconds

# Barge-In / Interruption Configuration
BARGE_IN_ENABLED = True                         # Cut speech immediately when user talks
BARGE_IN_DEBOUNCE_MS = 250                      # Avoid false trigger from ambient noise/clicks

# Audio Output Configuration
SAMPLE_RATE = 24000
CHANNELS = 1

# Master Prompt & Ceremonial Close
CEREMONIAL_CLOSE_STATEMENT = "Consider your manifestation ready."
PRIMED_CLOSE_STATEMENT = (
    "Consider your manifestation ready. Your voice coach, recommendations, and daily practice are here for you."
)

# Helper to load .env safely without third-party dependencies
env_path = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(env_path):
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ[k.strip()] = v.strip()

# VPS Claude Code Bridge Configuration (must be set via .env or Vercel env vars — no hardcoded defaults)
USE_VPS_CLAUDE = os.getenv("USE_VPS_CLAUDE", "True").lower() in ["true", "1", "yes"]
VPS_CLAUDE_URL = os.getenv("VPS_CLAUDE_URL", "")
VPS_CLAUDE_TOKEN = os.getenv("VPS_CLAUDE_TOKEN", "")

# Groq Whisper STT & Fast LLM Configuration (Set GROQ_API_KEY in .env or Vercel env vars)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_WHISPER_MODEL = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")
GROQ_LLM_MODEL = os.getenv("GROQ_LLM_MODEL", "").strip() or "openai/gpt-oss-120b"
if GROQ_LLM_MODEL == "llama-3.3-70b-versatile":
    GROQ_LLM_MODEL = "openai/gpt-oss-120b"

# Gemini Flash Brain Configuration (Set GEMINI_API_KEY in .env or Vercel env vars)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Miro REST API v2 Configuration (Set MIRO_ACCESS_TOKEN in .env or Vercel env vars)
MIRO_ACCESS_TOKEN = os.getenv("MIRO_ACCESS_TOKEN", "").strip()

# Kokoro TTS Configuration (OpenAI-compatible /v1/audio/speech endpoint: Kokoro-FastAPI on HF Space / Modal / VPS)
KOKORO_API_URL = os.getenv("KOKORO_API_URL", "").strip().rstrip("/")
KOKORO_API_KEY = os.getenv("KOKORO_API_KEY", "").strip()
KOKORO_DEFAULT_VOICE = os.getenv("KOKORO_DEFAULT_VOICE", "am_michael").strip() or "am_michael"

