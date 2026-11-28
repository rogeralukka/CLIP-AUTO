"""H1 Voice Activity Detection (Silero VAD v5).

Extracts speech timestamps from the vocal stem.
Adheres strictly to Rule R4: loads model, extracts intervals, flushes VRAM to 0.
"""
from __future__ import annotations

import gc
import logging
from typing import List, Tuple
import torch

import soundfile as sf
import librosa

logger = logging.getLogger("clipper.hearing.vad")


def get_speech_intervals(
    audio_path: str,
    threshold: float = 0.5,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 300,
) -> List[Tuple[float, float]]:
    """Detect speech spans in 16kHz audio using Silero VAD.
    
    Returns list of (start_seconds, end_seconds).
    """
    logger.info("Running Silero VAD v5...")
    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        trust_repo=True
    )
    get_speech_timestamps = utils[0]

    try:
        y, sr = librosa.load(audio_path, sr=16000, mono=True)
        wav = torch.tensor(y, dtype=torch.float32)
        stamps = get_speech_timestamps(
            wav,
            model,
            sampling_rate=16000,
            threshold=threshold,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms,
        )
        intervals = [(round(s["start"] / 16000.0, 3), round(s["end"] / 16000.0, 3)) for s in stamps]
        logger.info(f"VAD found {len(intervals)} speech intervals.")
        return intervals
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
