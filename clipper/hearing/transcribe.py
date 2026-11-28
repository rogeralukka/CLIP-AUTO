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
    hotwords: Optional[str] = None,
) -> List[Utterance]:
    """Transcribe audio with faster-whisper and align sentences to speaker turns.

    Uses word timestamps to:
      1. Cut segments whenever the speaker changes (Fix 1).
      2. Snap utterance start/end to the first and last word rather than segment bounds (Fix 2).
      3. Preserve Whisper's punctuation intact (Fix 2).
      4. Bias vocabulary using hotwords / initial_prompt (Fix 8).
    """
    logger.info(f"Loading faster-whisper ({model_size}) on {device} ({compute_type})...")
    from faster_whisper import WhisperModel

    if hotwords is None:
        try:
            from ..config import load_config
            cfg = load_config() or {}
            h_cfg = cfg.get("hearing", {}) or {}
            hotwords = h_cfg.get("hotwords", "chat, bro, Speed, Lucia, Jason, Brian, Vice City")
        except Exception:
            hotwords = "chat, bro, Speed, Lucia, Jason, Brian, Vice City"

    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    utterances: List[Utterance] = []

    def _match_turn(start_s: float, end_s: float) -> Optional[SpeakerTurn]:
        mid = (start_s + end_s) / 2.0
        for t in turns:
            if t.start <= mid <= t.end:
                return t
        best = None
        max_ov = 0.0
        for t in turns:
            ov = max(0.0, min(end_s, t.end) - max(start_s, t.start))
            if ov > max_ov:
                max_ov = ov
                best = t
        return best

    try:
        kwargs = {
            "beam_size": 1,
            "word_timestamps": True,
            "vad_filter": True,
        }
        if hotwords:
            kwargs["hotwords"] = hotwords
            kwargs["initial_prompt"] = f"Topics and vocabulary: {hotwords}."

        segments, info = model.transcribe(audio_path, **kwargs)

        for seg in segments:
            seg_words = getattr(seg, "words", None)
            if not seg_words:
                text = seg.text.strip()
                if not text:
                    continue
                start_t = float(seg.start)
                end_t = float(seg.end)
                best_turn = _match_turn(start_t, end_t)
                speaker = best_turn.speaker if best_turn else "VOICE_A"
                live_media = best_turn.live_media if best_turn else "live"
                live_conf = best_turn.live_media_confidence if best_turn else "low"
                utterances.append(Utterance(
                    start=start_t,
                    end=end_t,
                    speaker=speaker,
                    text=text,
                    live_media=live_media,
                    live_media_confidence=live_conf,
                    language=info.language or "en",
                ))
                continue

            current_turn = None
            current_words = []

            for w in seg_words:
                w_text = getattr(w, "word", "")
                if not w_text.strip():
                    continue
                w_start = float(w.start)
                w_end = float(w.end)
                best_turn = _match_turn(w_start, w_end)
                spk = best_turn.speaker if best_turn else "VOICE_A"
                lm = best_turn.live_media if best_turn else "live"
                lmc = best_turn.live_media_confidence if best_turn else "low"
                turn_key = (spk, lm, lmc)

                if current_turn is None:
                    current_turn = turn_key
                    current_words.append(w)
                elif current_turn == turn_key:
                    current_words.append(w)
                else:
                    # Speaker changed within this Whisper segment! Flush current words
                    if current_words:
                        u_start = float(current_words[0].start)
                        u_end = float(current_words[-1].end)
                        u_text = "".join(x.word for x in current_words).strip()
                        if u_text:
                            utterances.append(Utterance(
                                start=u_start,
                                end=u_end,
                                speaker=current_turn[0],
                                text=u_text,
                                live_media=current_turn[1],
                                live_media_confidence=current_turn[2],
                                language=info.language or "en",
                            ))
                    current_turn = turn_key
                    current_words = [w]

            if current_words and current_turn is not None:
                u_start = float(current_words[0].start)
                u_end = float(current_words[-1].end)
                u_text = "".join(x.word for x in current_words).strip()
                if u_text:
                    utterances.append(Utterance(
                        start=u_start,
                        end=u_end,
                        speaker=current_turn[0],
                        text=u_text,
                        live_media=current_turn[1],
                        live_media_confidence=current_turn[2],
                        language=info.language or "en",
                    ))

        logger.info(f"faster-whisper produced {len(utterances)} aligned utterances.")
        return utterances

    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
