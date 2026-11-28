"""H6 Speech-to-Text Transcription: faster-whisper turbo.

Transcribes speech with precise word timestamps and aligns each sentence/utterance
to its corresponding speaker turn and live/media status.
Adheres strictly to Rule R4: loads model, transcribes, flushes VRAM to 0.
"""
from __future__ import annotations

import os
import gc
import logging
from typing import List, Tuple, Dict, Any, Optional
import torch

from .models import Utterance, SpeakerTurn

logger = logging.getLogger("clipper.hearing.transcribe")

# Ensure NVIDIA DLLs are registered
base_nv = os.path.abspath(".venv/Lib/site-packages/nvidia")
for pkg in ["cublas", "cudnn", "cuda_nvrtc"]:
    p = os.path.join(base_nv, pkg, "bin")
    if os.path.exists(p):
        try:
            os.add_dll_directory(p)
        except Exception:
            pass
        os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")


def transcribe_and_align(
    audio_path: str,
    turns: List[SpeakerTurn],
    model_size: str = "large-v3-turbo",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    compute_type: str = "float16",
) -> List[Utterance]:
    """Transcribe audio with faster-whisper and align sentences to speaker turns."""
    logger.info(f"Loading faster-whisper ({model_size}) on {device} ({compute_type})...")
    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    utterances: List[Utterance] = []

    try:
        segments, info = model.transcribe(
            audio_path,
            beam_size=1,
            word_timestamps=True,
            vad_filter=True,
        )

        for seg in segments:
            text = seg.text.strip()
            if not text:
                continue

            start_t = float(seg.start)
            end_t = float(seg.end)

            # Find matching speaker turn by highest time overlap
            best_turn = None
            max_ov = 0.0

            for turn in turns:
                ov = max(0.0, min(end_t, turn.end) - max(start_t, turn.start))
                if ov > max_ov:
                    max_ov = ov
                    best_turn = turn

            speaker = best_turn.speaker if best_turn else "SPEAKER_0"
            live_media = best_turn.live_media if best_turn else "live"
            live_conf = best_turn.live_media_confidence if best_turn else "none"

            utterances.append(Utterance(
                start=start_t,
                end=end_t,
                speaker=speaker,
                text=text,
                live_media=live_media,
                live_media_confidence=live_conf,
                language=info.language or "en",
            ))

        logger.info(f"faster-whisper produced {len(utterances)} aligned utterances.")
        return utterances

    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
