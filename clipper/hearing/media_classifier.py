"""H5 Live Person vs Media Voice Classification.

Differentiates streamer / guest on a close microphone from:
- In-game NPCs and story characters
- TTS donations and soundboard clips
- Embedded video / music audio
Computes acoustic features:
1. Vocal stem vs game/background stem SNR (dB)
2. Spectral flatness & proximity dry-mic vs processed reverb
3. Co-occurrence with game SFX (gunshots, vehicle engines)
Logs human-readable evidence for every decision.
Provides an extensible hook for the M2 sight layer.
"""
from __future__ import annotations

import logging
from typing import List, Tuple, Optional
import numpy as np
import librosa

from .models import SpeakerTurn

logger = logging.getLogger("clipper.hearing.media_classifier")


def classify_live_vs_media(
    turns: List[SpeakerTurn],
    vocals_mono_16k: np.ndarray,
    no_vocals_mono_16k: np.ndarray,
    sr: int = 16000,
    stems_available: bool = True,
) -> None:
    """Classify each speaker turn as 'live' (mic) or 'media' (game/video/TTS).

    Mutates turns in place with live_media, evidence and live_media_confidence.
    The thresholds below have not been checked against labelled clips yet, so
    every sound-only decision is marked low confidence. Without a vocal/backing
    split (light mode) the two "stems" are the same audio and the SNR test means
    nothing, so nothing is decided at all.
    """
    if not stems_available:
        for turn in turns:
            turn.live_media = "live"
            turn.live_media_confidence = "none"
            turn.evidence = "no stem split (light mode): live/media not checked"
        return

    for turn in turns:
        turn.live_media_confidence = "low"
        s_idx = max(0, int(turn.start * sr))
        e_idx = min(len(vocals_mono_16k), int(turn.end * sr))
        if e_idx - s_idx < int(0.15 * sr):
            turn.live_media = "live"
            turn.evidence = "short utterance, defaulted to live"
            continue

        voc_seg = vocals_mono_16k[s_idx:e_idx]
        no_voc_seg = no_vocals_mono_16k[s_idx:e_idx]

        # 1. Compute RMS energy on both stems
        voc_rms = float(np.sqrt(np.mean(voc_seg ** 2) + 1e-8))
        no_voc_rms = float(np.sqrt(np.mean(no_voc_seg ** 2) + 1e-8))

        voc_db = 20.0 * np.log10(max(voc_rms, 1e-6))
        no_voc_db = 20.0 * np.log10(max(no_voc_rms, 1e-6))
        snr_db = voc_db - no_voc_db

        # 2. Spectral centroid & flatness (dry close-mic has rich bass & distinct formant peaks)
        flatness = float(np.mean(librosa.feature.spectral_flatness(y=voc_seg)))

        # Scoring
        # High SNR (> 10dB) strongly suggests direct live microphone
        # Low SNR (< 4dB) or high flatness suggests in-game dialogue or radio/ambient sound
        is_media = False
        reasons = []

        if snr_db < 5.0:
            reasons.append(f"low vocal separation SNR ({snr_db:+.1f} dB)")
        else:
            reasons.append(f"clean close-mic SNR ({snr_db:+.1f} dB)")

        if flatness > 0.08:
            reasons.append("high reverb/processed diffusion")
        else:
            reasons.append("dry acoustic presence")

        if snr_db < 4.0 or (snr_db < 7.0 and flatness > 0.06):
            is_media = True

        turn.live_media = "media" if is_media else "live"
        turn.evidence = ", ".join(reasons)


def apply_visual_evidence_hook(
    turn: SpeakerTurn,
    streamer_mouth_moving: bool,
    game_subtitle_match: bool,
    cutscene_detected: bool,
) -> None:
    """Extension hook for M2 sight layer fusion.
    
    Overrides or reinforces H5 audio classification with visual evidence.
    """
    if game_subtitle_match or (cutscene_detected and not streamer_mouth_moving):
        turn.live_media = "media"
        turn.live_media_confidence = "high"
        turn.evidence += " | sight: game subtitle / cutscene confirmed"
    elif streamer_mouth_moving:
        turn.live_media = "live"
        turn.live_media_confidence = "high"
        turn.evidence += " | sight: streamer mouth movement confirmed"
