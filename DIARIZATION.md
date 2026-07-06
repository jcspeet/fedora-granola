# Speaker Diarization (experimental)

This branch (`feature/diarization`) adds **per-voice** speaker labels on top of
the channel-based **Me/Them** labeling on `master`.

Where channel-based labeling can only separate *you* (mic) from *everyone else*
(system audio), diarization identifies individual voices and labels the
transcript as `Speaker 1`, `Speaker 2`, `Speaker 3`, … — and works for
in-person meetings recorded on a single mic.

## How it works

Diarization needs the whole recording to cluster speakers consistently, so it
runs **after you stop recording**, not live:

1. While recording, the full mic and system-audio streams are written to WAV
   files under `~/.local/share/eatmo/audio/`.
2. On stop, the two channels are mixed into one track.
3. The track is transcribed with faster-whisper using word-level timestamps.
4. `pyannote.audio` labels who spoke when.
5. Each word is assigned to the overlapping speaker turn, and the transcript is
   rewritten as `Speaker N: …` lines, which then feed the summary.

## One-time setup

```bash
# 1. Install the extra dependencies (large — pulls in PyTorch)
venv/bin/pip install -r requirements-diarization.txt

# 2. Create a free Hugging Face account and access token:
#    https://huggingface.co/settings/tokens   (a "read" token is enough)

# 3. Accept the gated model terms (free) while logged in:
#    https://huggingface.co/pyannote/speaker-diarization-3.1
#    https://huggingface.co/pyannote/segmentation-3.0

# 4. Give eatmo the token (either one works):
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxx
#    or persist it:
echo 'HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxx' >> ~/.config/eatmo/config.env
```

## Running with diarization

```bash
EATMO_DIARIZATION=1 ./launch.sh
```

Record as usual. When you click **Stop**, the status bar shows "Diarizing
speakers…". After processing, the transcript is relabeled by speaker. Expect
roughly a few minutes of CPU work per hour of audio (much faster on a GPU).

Without `EATMO_DIARIZATION=1` the app behaves exactly like `master`
(channel-based Me/Them, no audio saved to disk).

## Test it without the GUI

```bash
# One recording, or the mic + monitor pair eatmo saved:
venv/bin/python diarizer.py ~/.local/share/eatmo/audio/meeting_*_mic.wav \
                            ~/.local/share/eatmo/audio/meeting_*_monitor.wav
```

## Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `EATMO_DIARIZATION` | `0` | Set to `1` to enable recording + diarization |
| `HF_TOKEN` | — | Hugging Face access token (or `HUGGINGFACE_TOKEN`) |
| `EATMO_DIARIZATION_MODEL` | `pyannote/speaker-diarization-3.1` | Diarization pipeline |

## Known limitations / TODO

- Labels are anonymous (`Speaker 1`, …); mapping to real names is manual.
- Runs only after recording stops; there is no live speaker labeling.
- Recorded audio is kept on disk under `~/.local/share/eatmo/audio/` and is not
  auto-deleted yet.
- **Hybrid opportunity:** because the mic channel is definitively *you*, the
  "You" cluster could be anchored from the mic and only the monitor channel
  diarized — improving accuracy and avoiding a wasted cluster on your own voice.
  Not yet implemented.
- No GPU is required, but CPU-only diarization of long meetings is slow.
