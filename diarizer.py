"""
Experimental speaker diarization for eatmo (feature/diarization branch).

Post-processes a recorded meeting after you stop:
  1. Mix the recorded mic + monitor WAVs into one track.
  2. Transcribe it with faster-whisper (word-level timestamps).
  3. Diarize it with pyannote.audio (who spoke when).
  4. Align words to speakers -> a "Speaker 1: ..." transcript.

Diarization runs AFTER recording stops because clustering needs the whole
recording to decide how many speakers there are and label them consistently.

Requires a free Hugging Face token with access to the gated pyannote models
plus the packages in requirements-diarization.txt. See DIARIZATION.md.

Standalone use (no GUI needed):
    python diarizer.py meeting_mic.wav meeting_monitor.wav
    python diarizer.py some_single_recording.wav
"""

import logging
import os
import tempfile
import threading

import numpy as np

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Audio mixing
# ---------------------------------------------------------------------------

def _mix_to_temp(paths: list[str]) -> str:
    """Mix one or more mono WAVs (same sample rate) into a single temp WAV.

    Returns the path of a single mixed file. If given one path, returns it
    unchanged.
    """
    paths = [p for p in paths if p and os.path.exists(p)]
    if not paths:
        raise FileNotFoundError("No recorded audio files were found to diarize.")
    if len(paths) == 1:
        return paths[0]

    import soundfile as sf

    data = []
    sr = None
    for p in paths:
        audio, this_sr = sf.read(p, dtype="float32", always_2d=False)
        if audio.ndim > 1:  # collapse to mono
            audio = audio.mean(axis=1)
        sr = sr or this_sr
        if this_sr != sr:
            raise ValueError(f"Sample-rate mismatch between recordings ({this_sr} vs {sr}).")
        data.append(audio)

    n = max(len(a) for a in data)
    mixed = np.zeros(n, dtype=np.float32)
    for a in data:
        mixed[: len(a)] += a
    # Normalize to avoid clipping after summing channels
    peak = float(np.max(np.abs(mixed))) if n else 0.0
    if peak > 1.0:
        mixed /= peak

    fd, out_path = tempfile.mkstemp(suffix="_mixed.wav")
    os.close(fd)
    sf.write(out_path, mixed, sr, subtype="FLOAT")
    return out_path


# ---------------------------------------------------------------------------
# Diarization + transcription
# ---------------------------------------------------------------------------

def _pick_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def diarize_wav(wav_path: str, hf_token: str | None = None, model: str | None = None):
    """Return a time-sorted list of (start, end, speaker_label) turns."""
    hf_token = hf_token or config.HF_TOKEN
    model = model or config.DIARIZATION_MODEL
    if not hf_token:
        raise RuntimeError(
            "No Hugging Face token found. Set HF_TOKEN (env or ~/.config/eatmo/config.env). "
            "See DIARIZATION.md."
        )

    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(model, use_auth_token=hf_token)
    if pipeline is None:
        raise RuntimeError(
            f"Could not load '{model}'. Have you accepted the model's terms on "
            "Hugging Face and is your token valid? See DIARIZATION.md."
        )

    device = _pick_device()
    if device == "cuda":
        try:
            import torch
            pipeline.to(torch.device("cuda"))
        except Exception:
            pass

    diarization = pipeline(wav_path)
    turns = [
        (float(turn.start), float(turn.end), speaker)
        for turn, _, speaker in diarization.itertracks(yield_label=True)
    ]
    turns.sort(key=lambda t: t[0])
    return turns


def transcribe_words(wav_path: str):
    """faster-whisper word-level transcription -> list of (start, end, word)."""
    from faster_whisper import WhisperModel

    device = _pick_device()
    compute_type = "float16" if device == "cuda" else "int8"
    model = WhisperModel(config.WHISPER_MODEL, device=device, compute_type=compute_type)

    segments, _ = model.transcribe(
        wav_path,
        beam_size=3,
        language=None,
        vad_filter=True,
        word_timestamps=True,
    )

    words = []
    for seg in segments:
        if getattr(seg, "words", None):
            for w in seg.words:
                words.append((float(w.start), float(w.end), w.word))
        else:  # fall back to segment-level timing
            words.append((float(seg.start), float(seg.end), seg.text))
    return words


def _speaker_for(t0: float, t1: float, turns) -> str | None:
    """Return the diarization speaker whose turn overlaps [t0, t1] the most."""
    best, best_overlap = None, 0.0
    for s, e, spk in turns:
        overlap = max(0.0, min(t1, e) - max(t0, s))
        if overlap > best_overlap:
            best_overlap, best = overlap, spk
    return best


def _friendly(label: str | None, mapping: dict) -> str:
    """Map pyannote's SPEAKER_00/01/... to stable, human 'Speaker 1/2/...' labels."""
    key = label or "SPEAKER_?"
    if key not in mapping:
        mapping[key] = f"Speaker {len(mapping) + 1}"
    return mapping[key]


def diarized_transcript(paths, hf_token: str | None = None, model: str | None = None) -> str:
    """Full pipeline. `paths` is a wav path or list of wav paths (mic, monitor).

    Returns a speaker-labeled transcript string.
    """
    if isinstance(paths, str):
        paths = [paths]

    mixed = _mix_to_temp(list(paths))
    cleanup = mixed not in paths  # only delete the temp we created

    try:
        turns = diarize_wav(mixed, hf_token, model)
        words = transcribe_words(mixed)
    finally:
        if cleanup:
            try:
                os.remove(mixed)
            except OSError:
                pass

    mapping: dict = {}
    lines: list[str] = []
    cur_spk = None
    cur_words: list[str] = []

    for (t0, t1, word) in words:
        spk = _speaker_for(t0, t1, turns)
        if spk != cur_spk:
            if cur_words:
                lines.append(f"{_friendly(cur_spk, mapping)}: {''.join(cur_words).strip()}")
            cur_spk = spk
            cur_words = [word]
        else:
            cur_words.append(word)
    if cur_words:
        lines.append(f"{_friendly(cur_spk, mapping)}: {''.join(cur_words).strip()}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Threaded wrapper for the GUI
# ---------------------------------------------------------------------------

class Diarizer:
    """Runs diarized_transcript() in a background thread.

    on_complete: callable(str) — the speaker-labeled transcript.
    on_error:    callable(str)
    on_status:   callable(str) — coarse progress messages.
    """

    def __init__(self, on_complete=None, on_error=None, on_status=None):
        self.on_complete = on_complete
        self.on_error = on_error
        self.on_status = on_status
        self._thread: threading.Thread | None = None

    def run(self, paths):
        self._thread = threading.Thread(target=self._work, args=(paths,), daemon=True)
        self._thread.start()

    def _work(self, paths):
        try:
            if self.on_status:
                self.on_status("Loading diarization model…")
            text = diarized_transcript(paths)
            if self.on_complete:
                self.on_complete(text)
        except Exception as e:
            logger.exception("Diarization failed")
            if self.on_error:
                self.on_error(str(e))


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if len(sys.argv) < 2:
        print("usage: python diarizer.py <recording.wav> [monitor.wav ...]")
        raise SystemExit(1)
    print(diarized_transcript(sys.argv[1:]))
