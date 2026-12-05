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


def _match_turn(turns: List[SpeakerTurn], start_s: float, end_s: float) -> Optional[SpeakerTurn]:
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


_END_PUNCT = (".", "?", "!", "…", "。", "？", "！")


def _align_segment_words(
    raw_words: List[Tuple[float, float, str]],
    turns: List[SpeakerTurn],
    language: str = "en",
    max_word_s: float = 2.0,
    max_word_gap_s: float = 3.0,
    max_len_s: float = 12.0,
) -> List[Utterance]:
    """Convert raw Whisper (start, end, word_text) items into turn-aligned Utterances.

    - Clamps any single word lasting > max_word_s (2.0s) and logs it.
    - Splits across internal word gaps > max_word_gap_s (3.0s), or >= 2.0s if the
      previous word ended a sentence (has terminal punctuation). Mid-sentence pauses
      up to 3.0s between compatible speakers stay joined (12.0s cap).
    - Splits at speaker turn changes, absorbing pieces < 1.0s or < 3 words into neighbors.
    - Caps every emitted utterance at max_len_s (12.0s).
    """
    words: List[List[Any]] = []
    for idx, (ws, we, wt) in enumerate(raw_words):
        if not wt or not wt.strip():
            continue
        ws, we = float(ws), float(we)
        dur = we - ws
        if dur > max_word_s:
            # Determine whether Whisper stretched leading or trailing edge
            if idx == 0 and len(raw_words) > 1 and (float(raw_words[1][0]) - we) < 0.5:
                new_ws = max(ws, we - max_word_s)
                logger.warning(f"Clamped leading Whisper word error ({dur:.2f}s -> {we - new_ws:.2f}s) for {wt!r} at {ws:.2f}s")
                ws = new_ws
            else:
                new_we = ws + max_word_s
                logger.warning(f"Clamped Whisper word timestamp error ({dur:.2f}s -> {max_word_s:.2f}s) for {wt!r} at {ws:.2f}s")
                we = new_we
        words.append([ws, we, wt])

    if not words:
        return []

    # Step 1: Split into continuous runs only at sentence-end >= 2.0s or any gap > max_word_gap_s (3.0s)
    runs: List[List[List[Any]]] = [[words[0]]]
    for w in words[1:]:
        prev_w = runs[-1][-1]
        gap = w[0] - prev_w[1]
        prev_ended = prev_w[2].rstrip().endswith(_END_PUNCT)
        run_span = w[1] - runs[-1][0][0]
        t_prev = _match_turn(turns, prev_w[0], prev_w[1])
        t_cur = _match_turn(turns, w[0], w[1])
        same_or_unsure = (
            t_prev is None
            or t_cur is None
            or t_cur.speaker == t_prev.speaker
            or t_cur.speaker == "UNSURE"
        )
        if gap > max_word_gap_s or (gap >= 2.0 and (prev_ended or not same_or_unsure or run_span > max_len_s)):
            runs.append([w])
        else:
            runs[-1].append(w)

    out: List[Utterance] = []
    for run in runs:
        # Group by speaker turn inside this continuous run
        pieces: List[List[Any]] = []  # [turn_key, list_of_words]
        for w in run:
            t = _match_turn(turns, w[0], w[1])
            spk = t.speaker if t else "VOICE_A"
            lm = t.live_media if t else "unknown"
            lmc = t.live_media_confidence if t else "none"
            raw_lm = getattr(t, "raw_sound_live_media", None) if t else None
            key = (spk, lm, lmc, raw_lm)
            if not pieces or pieces[-1][0] != key:
                pieces.append([key, [w]])
            else:
                pieces[-1][1].append(w)

        # Rule 1(d): never create a speaker-split piece shorter than 1.0s or 3 words
        def _is_tiny(piece) -> bool:
            pw = piece[1]
            return (pw[-1][1] - pw[0][0]) < 1.0 or len(pw) < 3

        while len(pieces) > 1:
            tiny_idx = next((i for i, p in enumerate(pieces) if _is_tiny(p)), None)
            if tiny_idx is None:
                break
            if tiny_idx == 0:
                pieces[1][1] = pieces[0][1] + pieces[1][1]
                pieces.pop(0)
            elif tiny_idx == len(pieces) - 1:
                pieces[-2][1] = pieces[-2][1] + pieces[-1][1]
                pieces.pop()
            else:
                left_k, left_w = pieces[tiny_idx - 1]
                right_k, right_w = pieces[tiny_idx + 1]
                cur_w = pieces[tiny_idx][1]
                if left_k == right_k:
                    pieces[tiny_idx - 1][1] = left_w + cur_w + right_w
                    pieces.pop(tiny_idx + 1)
                    pieces.pop(tiny_idx)
                else:
                    gap_left = cur_w[0][0] - left_w[-1][1]
                    gap_right = right_w[0][0] - cur_w[-1][1]
                    if gap_left <= gap_right:
                        pieces[tiny_idx - 1][1] = left_w + cur_w
                    else:
                        pieces[tiny_idx + 1][1] = cur_w + right_w
                    pieces.pop(tiny_idx)

        # Emit utterances, enforcing max_len_s (12.0s) cap
        for key, pw in pieces:
            sub_start_idx = 0
            for wi in range(len(pw)):
                if (pw[wi][1] - pw[sub_start_idx][0]) > max_len_s and wi > sub_start_idx:
                    sub = pw[sub_start_idx:wi]
                    u_text = "".join(x[2] for x in sub).strip()
                    if u_text:
                        out.append(Utterance(
                            start=sub[0][0], end=sub[-1][1],
                            speaker=key[0], text=u_text,
                            live_media=key[1], live_media_confidence=key[2],
                            raw_sound_live_media=key[3], language=language,
                        ))
                    sub_start_idx = wi
            sub = pw[sub_start_idx:]
            if sub:
                u_text = "".join(x[2] for x in sub).strip()
                if u_text:
                    out.append(Utterance(
                        start=sub[0][0], end=min(sub[-1][1], sub[0][0] + max_len_s),
                        speaker=key[0], text=u_text,
                        live_media=key[1], live_media_confidence=key[2],
                        raw_sound_live_media=key[3], language=language,
                    ))
    return out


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
      1. Clamp Whisper single-word timestamp glitches (>2.0s) and split across >2s gaps.
      2. Cut segments on speaker changes, absorbing tiny (<1.0s or <3 word) pieces.
      3. Snap utterance start/end to first and last word while preserving punctuation.
      4. Bias vocabulary using hearing.hotwords / initial_prompt.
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

    try:
        kwargs = {
            "beam_size": 1,
            "word_timestamps": True,
            "vad_filter": True,
        }
        if hotwords:
            kwargs["hotwords"] = hotwords
            kwargs["initial_prompt"] = f"Live stream commentary: {hotwords}."
            logger.info(f"Whisper hotwords={hotwords!r}, initial_prompt={kwargs['initial_prompt']!r}")

        segments, info = model.transcribe(audio_path, **kwargs)
        lang = info.language or "en"

        for seg in segments:
            seg_words = getattr(seg, "words", None)
            if not seg_words:
                text = seg.text.strip()
                if not text:
                    continue
                start_t = float(seg.start)
                end_t = min(float(seg.end), start_t + 12.0)
                best_turn = _match_turn(turns, start_t, end_t)
                speaker = best_turn.speaker if best_turn else "VOICE_A"
                live_media = best_turn.live_media if best_turn else "unknown"
                live_conf = best_turn.live_media_confidence if best_turn else "none"
                raw_lm = getattr(best_turn, "raw_sound_live_media", None) if best_turn else None
                utterances.append(Utterance(
                    start=start_t,
                    end=end_t,
                    speaker=speaker,
                    text=text,
                    live_media=live_media,
                    live_media_confidence=live_conf,
                    raw_sound_live_media=raw_lm,
                    language=lang,
                ))
                continue

            raw_words = [
                (float(w.start), float(w.end), getattr(w, "word", ""))
                for w in seg_words
            ]
            utterances.extend(_align_segment_words(raw_words, turns, language=lang))

        logger.info(f"faster-whisper produced {len(utterances)} aligned utterances.")
        return utterances

    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
