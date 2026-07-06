import os
from pathlib import Path

# --- Audio ---
SAMPLE_RATE = 16000        # Hz — Whisper expects 16kHz
CHANNELS = 1
CHUNK_SECONDS = 10         # seconds of audio per transcription chunk
MIC_GAIN = 0.7             # mic mix weight (legacy mixed mode)
MONITOR_GAIN = 0.7         # system audio mix weight (legacy mixed mode)

# Below this RMS a chunk is treated as silence and skipped (avoids
# transcribing dead air and wasting CPU on the idle channel).
SILENCE_RMS_THRESHOLD = 0.004

# --- Speaker tracking (channel-based) ---
# The mic channel is attributed to the user; the system-audio monitor
# channel is attributed to remote participants.
SPEAKER_LABEL_MIC = "Me"
SPEAKER_LABEL_SYSTEM = "Them"

# --- Whisper ---
# Models: tiny, base, small, medium, large-v3
# Smaller = faster but less accurate. 'base' is a good default for CPU.
WHISPER_MODEL = os.environ.get("GRANOLA_MODEL", "base")
WHISPER_DEVICE = "auto"    # auto, cpu, cuda
WHISPER_COMPUTE_TYPE = "int8"  # int8 for CPU, float16 for CUDA

# --- LLM Provider ---
# "anthropic", "openai", or "ollama"
LLM_PROVIDER = os.environ.get("GRANOLA_PROVIDER", "anthropic").lower()

# --- Anthropic / Claude ---
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL = os.environ.get("EATMO_ANTHROPIC_MODEL", "claude-sonnet-4-6")

# --- OpenAI ---
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_MODEL = os.environ.get("EATMO_OPENAI_MODEL", "gpt-4o")

# --- Local (Ollama) ---
OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_MODEL = os.environ.get("EATMO_OLLAMA_MODEL", "llama3.1")

# --- Diarization (experimental — feature/diarization branch) ---
# When enabled, the full session audio is recorded and, after you stop,
# pyannote.audio relabels the transcript by individual speaker.
ENABLE_DIARIZATION = os.environ.get("EATMO_DIARIZATION", "0").lower() in ("1", "true", "yes")
DIARIZATION_MODEL = os.environ.get("EATMO_DIARIZATION_MODEL", "pyannote/speaker-diarization-3.1")
# Free Hugging Face token with access to the gated pyannote models.
HF_TOKEN = os.environ.get("HF_TOKEN", "") or os.environ.get("HUGGINGFACE_TOKEN", "")

SUMMARY_SYSTEM_PROMPT = """\
You are an expert meeting note-taker. Given a raw transcript, your response \
MUST begin with exactly this line (replace the angle-bracket placeholder):
Title: <3-6 word meeting title>

Then a blank line, then clean structured meeting notes in Markdown with these sections:
- **Summary** (2-3 sentences)
- **Key Points** (bullet list)
- **Action Items** (bullet list with owner if mentioned, else "?")
- **Decisions Made** (bullet list, or "None" if absent)

The transcript may be speaker-labeled at the start of each line. "Me:" marks \
the user recording the meeting; "Them:" marks the other participant(s). Use \
these labels to attribute key points, action items, and decisions to the \
correct side (e.g. distinguish commitments the user made from ones asked of \
them). Do not include the raw "Me:"/"Them:" prefixes verbatim in the notes.

Be concise. Do not pad or repeat. If the transcript is short or unclear, \
do your best with what's there.\
"""

CHAT_SYSTEM_PROMPT = """\
You are a helpful assistant with access to meeting notes and transcripts. \
Answer questions accurately based on the provided context. \
If the answer isn't in the context, say so clearly.\
"""

# --- Storage ---
DATA_DIR = Path.home() / ".local" / "share" / "eatmo"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Recorded session audio for diarization (experimental)
AUDIO_DIR = DATA_DIR / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_DIR = Path.home() / ".config" / "eatmo"
CONFIG_DIR.mkdir(parents=True, exist_ok=True)

# Load keys from config file if not in env
_config_env = CONFIG_DIR / "config.env"
if _config_env.exists():
    for line in _config_env.read_text().splitlines():
        line = line.strip()
        if not ANTHROPIC_API_KEY and line.startswith("ANTHROPIC_API_KEY="):
            ANTHROPIC_API_KEY = line.split("=", 1)[1].strip().strip('"').strip("'")
        elif not OPENAI_API_KEY and line.startswith("OPENAI_API_KEY="):
            OPENAI_API_KEY = line.split("=", 1)[1].strip().strip('"').strip("'")
        elif not HF_TOKEN and line.startswith("HF_TOKEN="):
            HF_TOKEN = line.split("=", 1)[1].strip().strip('"').strip("'")
        elif line.startswith("GRANOLA_PROVIDER="):
            LLM_PROVIDER = line.split("=", 1)[1].strip().strip('"').strip("'").lower()
        elif line.startswith("EATMO_ANTHROPIC_MODEL="):
            CLAUDE_MODEL = line.split("=", 1)[1].strip().strip('"').strip("'")
        elif line.startswith("EATMO_OPENAI_MODEL="):
            OPENAI_MODEL = line.split("=", 1)[1].strip().strip('"').strip("'")
        elif line.startswith("EATMO_OLLAMA_MODEL="):
            OLLAMA_MODEL = line.split("=", 1)[1].strip().strip('"').strip("'")


def save_setting(key: str, value: str):
    """Update or add a key=value line in config.env, and update this module's attribute."""
    env_path = CONFIG_DIR / "config.env"
    lines = env_path.read_text().splitlines() if env_path.exists() else []

    found = False
    result = []
    for ln in lines:
        if ln.strip().startswith(f"{key}="):
            result.append(f"{key}={value}")
            found = True
        else:
            result.append(ln)
    if not found:
        result.append(f"{key}={value}")

    env_path.write_text("\n".join(result) + "\n")

    # Update this module's attribute so callers reading config.X see the new value
    import sys
    setattr(sys.modules[__name__], key, value)
