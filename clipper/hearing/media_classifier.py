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
import re
from typing import List, Tuple, Optional, Any
import numpy as np
import librosa

from .models import SpeakerTurn

logger = logging.getLogger("clipper.hearing.media_classifier")


def _max_event_prob(events: List[Any], start_s: float, end_s: float, tags: Tuple[str, ...]) -> float:
    best = 0.0
    for ev in events:
        es = float(getattr(ev, "start", 0.0))
        ee = float(getattr(ev, "end", es))
        if ee < start_s or es > end_s:
            continue
        tag = str(getattr(ev, "tag", "") or "").lower()
        if tag in tags:
            best = max(best, float(getattr(ev, "prob", 0.0)))
    return best


def _has_repetitive_lyric_chant(text: str, min_repeats: int = 5) -> bool:
    """Detect rhythmic looped lyric chants like 10x 'I'm not, I'm not, ...' or chorus hooks."""
    toks = [w for w in re.findall(r"[a-z0-9']+", str(text or "").lower()) if w]
    if len(toks) < min_repeats * 2:
        return False
    for gram in (1, 2):
        chunks = [tuple(toks[i:i + gram]) for i in range(0, len(toks) - gram + 1, gram)]
        run = 1
        for k in range(1, len(chunks)):
            if chunks[k] == chunks[k - 1]:
                run += 1
                if run >= min_repeats:
                    return True
            else:
                run = 1
    return False


def classify_songs_and_radio(
    utterances: List[Any],
    sound_events: List[Any],
    y_voc: Optional[np.ndarray],
    y_no_voc: Optional[np.ndarray],
    sr: int = 16000,
    target_streamer: str = "SPEED",
    music_prob_threshold: float = 0.45,
) -> int:
    """Identify background songs / radio broadcasts using H2 music/singing tags + stem SNR + voice score.

    Non-target voices over music/singing and weak target matches over loud backing music
    are relabeled to `SONG` or `RADIO` (`live_media='media'`) instead of `SPEED`/`VOICE_*`.
    """
    if not utterances or not sound_events:
        return 0

    changed = 0
    for u in utterances:
        max_music = _max_event_prob(sound_events, u.start, u.end, ("music",))
        max_sing = _max_event_prob(sound_events, u.start, u.end, ("singing",))
        music_peak = max(max_music, max_sing)
        u.music_prob = round(music_peak, 3)

        snr_db: Optional[float] = None
        if y_voc is not None and y_no_voc is not None and len(y_voc) > 0 and len(y_no_voc) == len(y_voc):
            a = max(0, int(u.start * sr))
            b = min(len(y_voc), int(u.end * sr))
            if b - a >= int(0.15 * sr):
                v_rms = float(np.sqrt(np.mean(y_voc[a:b] ** 2)) + 1e-8)
                n_rms = float(np.sqrt(np.mean(y_no_voc[a:b] ** 2)) + 1e-8)
                snr_db = float(20.0 * np.log10(v_rms) - 20.0 * np.log10(n_rms))
                u.stem_snr_db = round(snr_db, 2)

        if music_peak < music_prob_threshold:
            continue

        sim = getattr(u, "ecapa_score", None)
        dur = float(getattr(u, "end", 0.0) - getattr(u, "start", 0.0))
        is_target = (u.speaker == target_streamer)
        low_snr = (snr_db is not None and snr_db < 8.0)
        very_low_snr = (snr_db is not None and snr_db < 4.5)
        lyric_loop = _has_repetitive_lyric_chant(getattr(u, "text", ""), min_repeats=5)
        clear_target_voice = (sim is not None and sim >= 0.38)

        # Protect clear streamer close-mic speech (even excited chanting like "skip this")
        # and long mixed utterances without singing vocals from false SONG demotion.
        demote_target = is_target and (not (clear_target_voice and (snr_db is None or snr_db >= 6.0))) and (
            (sim is not None and sim < 0.30 and (low_snr or music_peak >= 0.70) and not (dur >= 6.0 and max_sing < 0.25))
            or (lyric_loop and music_peak >= 0.70 and ((sim is None or sim < 0.38) or max_sing >= 0.25 or very_low_snr))
        )
        low_txt = str(getattr(u, "text", "") or "").lower()
        is_radio_dj = any(k in low_txt for k in ("radio", "shout out", "exclusives", "stay locked in", "next, we got"))
        # Dramatic cutscenes and boss fights play loud background music under clean game dialogue:
        # require explicit DJ cues, lyric repetition, active singing vocals, or near-buried SNR (< 1.5 dB).
        non_target_over_music = (not is_target) and (
            u.speaker == "UNSURE"
            or u.speaker.startswith("VOICE_")
            or u.speaker.startswith("GAME_VOICE")
        ) and (sim is None or sim < 0.32) and (
            is_radio_dj
            or lyric_loop
            or (max_sing >= 0.25 and music_peak >= 0.60)
            or (snr_db is not None and snr_db < 1.5 and music_peak >= 0.80)
        )

        if not (demote_target or non_target_over_music):
            continue

        label = "RADIO" if (is_radio_dj and not lyric_loop) else (
            "SONG" if (max_sing >= 0.25 or very_low_snr or lyric_loop or (low_snr and music_peak >= 0.70)) else "RADIO"
        )
        u.speaker = label
        u.live_media = "media"
        u.live_media_confidence = "audio"
        u.music_context = u.music_context or ("radio/music" if label == "RADIO" else f"song ({music_peak:.2f})")
        changed += 1

    if changed:
        logger.info(f"H2+H5 Song/Radio filter labeled {changed} lines as SONG/RADIO.")
    return changed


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
