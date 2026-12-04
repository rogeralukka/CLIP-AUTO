"""H4 Voice Gallery and Streamer Identification.

Manages persistent speaker embeddings in data/voices/<name>.npy.
Features:
- Enrolls the main streamer only when the caller says whose stream it is (auto_enroll).
- Matches speakers to the gallery by ECAPA cosine score with a threshold and a
  lead-over-second-best margin (see DEFAULT_MATCH_THRESHOLD).
- Assigns stable names: enrolled names (SPEED, KAI), or GUEST_A/B, GAME_VOICE_1/2.
- Respects data/voices/names.json user renames.
"""
from __future__ import annotations

import os
import json
import logging
from typing import Dict, List, Optional, Tuple
import numpy as np

from .models import SpeakerTurn

logger = logging.getLogger("clipper.hearing.gallery")

VOICES_DIR = "data/voices"
NAMES_MAP_FILE = os.path.join(VOICES_DIR, "names.json")


def load_voice_gallery(gallery_dir: str = VOICES_DIR) -> Dict[str, np.ndarray]:
    """Load all enrolled speaker embeddings from data/voices/*.npy"""
    os.makedirs(gallery_dir, exist_ok=True)
    gallery = {}
    for fname in os.listdir(gallery_dir):
        if fname.endswith(".npy"):
            name = os.path.splitext(fname)[0]
            try:
                emb = np.load(os.path.join(gallery_dir, fname))
                if emb.ndim > 1:
                    emb = np.mean(emb, axis=0)
                norm = np.linalg.norm(emb)
                if norm > 1e-6:
                    emb = emb / norm
                gallery[name] = emb
            except Exception as e:
                logger.warning(f"Failed to load voice profile {fname}: {e}")
    return gallery


def load_user_name_mappings(names_file: str = NAMES_MAP_FILE) -> Dict[str, str]:
    """Load manual rename overrides from data/voices/names.json"""
    if os.path.isfile(names_file):
        try:
            with open(names_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read {names_file}: {e}")
    return {}


def enroll_streamer_if_missing(
    streamer_name: str,
    streamer_embedding: np.ndarray,
    gallery_dir: str = VOICES_DIR
) -> str:
    """Save enrolled streamer embedding if not already present."""
    os.makedirs(gallery_dir, exist_ok=True)
    target_path = os.path.join(gallery_dir, f"{streamer_name}.npy")
    if not os.path.isfile(target_path):
        np.save(target_path, streamer_embedding)
        logger.info(f"Auto-enrolled streamer '{streamer_name}' to {target_path}")
    return target_path


# ECAPA (VoxCeleb) cosine scores for the same person across different recordings
# usually land around 0.4-0.75, and Demucs-separated vocals over game audio score
# lower still. The old 0.70 cut-off turned the real streamer into GUEST_A on most
# streams. These are starting values; config `hearing.voice_match_threshold` /
# `hearing.voice_match_margin` override them once real pairs have been checked.
DEFAULT_MATCH_THRESHOLD = 0.45
DEFAULT_MATCH_MARGIN = 0.08


def _match_threshold() -> Tuple[float, float]:
    try:
        from ..config import load_config
        h = (load_config() or {}).get("hearing", {}) or {}
        return (float(h.get("voice_match_threshold", DEFAULT_MATCH_THRESHOLD)),
                float(h.get("voice_match_margin", DEFAULT_MATCH_MARGIN)))
    except Exception:
        return DEFAULT_MATCH_THRESHOLD, DEFAULT_MATCH_MARGIN


def match_gallery(
    emb: Optional[np.ndarray],
    gallery: Dict[str, np.ndarray],
    threshold: float,
    margin: float,
) -> Tuple[Optional[str], float]:
    """Return (name, score) of the gallery voice this embedding belongs to, or (None, best).

    A match needs the best score >= threshold AND a clear lead (`margin`) over the
    second-best voice, so two similar-sounding enrolled voices never get mixed up.
    """
    if emb is None or not gallery:
        return None, -1.0
    n = np.linalg.norm(emb)
    if n <= 1e-6:
        return None, -1.0
    emb = emb / n
    scored = sorted(((float(np.dot(emb, g)), name) for name, g in gallery.items()), reverse=True)
    best, name = scored[0]
    second = scored[1][0] if len(scored) > 1 else -1.0
    if best >= threshold and best - second >= margin:
        return name, best
    return None, best


def identify_speakers(
    turns: List[SpeakerTurn],
    speaker_embeddings: Dict[str, np.ndarray],
    default_streamer: str = "SPEED",
    similarity_threshold: Optional[float] = None,
    gallery_dir: str = VOICES_DIR,
    margin: Optional[float] = None,
    auto_enroll: bool = False,
    matched_gallery_speakers: Optional[set] = None,
) -> Dict[str, str]:
    """Match clustered speakers to the voice gallery or assign stable VOICE/GAME labels.

    - Preserves 'UNSURE' labels assigned to isolated short spans.
    - Matches big clusters (>= 10s) against the gallery with (threshold, margin).
    - Re-checks tiny clusters (< 10s) against both the gallery and big clusters
      using cosine >= 0.30, joining the nearest match unless distinct (< 0.30).
    - Records resolved names that came from the gallery in `matched_gallery_speakers`.

    Returns mapping: {raw_speaker_id: resolved_name}.
    """
    thr_cfg, margin_cfg = _match_threshold()
    threshold = thr_cfg if similarity_threshold is None else similarity_threshold
    margin = margin_cfg if margin is None else margin

    gallery = load_voice_gallery(gallery_dir)
    user_names = load_user_name_mappings(os.path.join(gallery_dir, "names.json"))

    durations: Dict[str, float] = {}
    for t in turns:
        durations[t.speaker] = durations.get(t.speaker, 0.0) + (t.end - t.start)

    def mostly_media(spk: str) -> bool:
        spk_turns = [t for t in turns if t.speaker == spk]
        media = sum(1 for t in spk_turns if t.live_media == "media")
        return bool(spk_turns) and media > len(spk_turns) * 0.5

    resolved: Dict[str, str] = {}
    if "UNSURE" in durations:
        resolved["UNSURE"] = "UNSURE"

    real_speakers = [s for s in sorted(durations.keys(), key=lambda s: durations[s], reverse=True) if s != "UNSURE"]
    big_speakers = [s for s in real_speakers if durations[s] >= 10.0]
    small_speakers = [s for s in real_speakers if durations[s] < 10.0]

    # If all speakers in a tiny synthetic test clip are < 10s, treat them normally
    if not big_speakers:
        big_speakers = real_speakers
        small_speakers = []

    guest_idx = 0
    game_idx = 1
    streamer_named = False
    big_embs: Dict[str, np.ndarray] = {}

    for spk in big_speakers:
        emb = speaker_embeddings.get(spk)
        name, score = match_gallery(emb, gallery, threshold, margin)
        if name:
            final_name = name
            streamer_named = streamer_named or name == default_streamer
            if matched_gallery_speakers is not None:
                matched_gallery_speakers.add(final_name)
        elif mostly_media(spk):
            final_name = f"GAME_VOICE_{game_idx}"
            game_idx += 1
        elif not streamer_named and emb is not None:
            if auto_enroll and default_streamer not in gallery:
                enroll_streamer_if_missing(default_streamer, emb, gallery_dir)
                gallery[default_streamer] = emb / max(np.linalg.norm(emb), 1e-6)
                final_name = default_streamer
                if matched_gallery_speakers is not None:
                    matched_gallery_speakers.add(final_name)
            else:
                final_name = "STREAMER"
            streamer_named = True
        else:
            final_name = f"VOICE_{chr(ord('A') + guest_idx)}" if guest_idx < 26 else f"VOICE_{guest_idx + 1}"
            guest_idx += 1

        if final_name in user_names:
            final_name = user_names[final_name]
        resolved[spk] = final_name
        if emb is not None:
            n = np.linalg.norm(emb)
            if n > 1e-6:
                big_embs[spk] = emb / n
        logger.debug(f"{spk}: {final_name} (best gallery score {score:.2f})")

    # Re-check every cluster < 10s against gallery and against big clusters (>= 0.30)
    small_join_threshold = 0.30
    for spk in small_speakers:
        emb = speaker_embeddings.get(spk)
        final_name = None
        best_sim = -1.0

        if emb is not None and np.linalg.norm(emb) > 1e-6:
            u_emb = emb / np.linalg.norm(emb)
            # Check gallery at >= 0.30 (with margin if multiple gallery profiles)
            gal_name, gal_score = match_gallery(u_emb, gallery, small_join_threshold, margin)
            # Check big clusters at >= 0.30
            best_big_spk, best_big_sim = None, -1.0
            for b_spk, b_emb in big_embs.items():
                sim = float(np.dot(u_emb, b_emb))
                if sim > best_big_sim:
                    best_big_sim = sim
                    best_big_spk = b_spk

            if gal_name and gal_score >= best_big_sim:
                final_name = gal_name
                best_sim = gal_score
                if matched_gallery_speakers is not None:
                    matched_gallery_speakers.add(final_name)
            elif best_big_spk is not None and best_big_sim >= small_join_threshold:
                final_name = resolved[best_big_spk]
                best_sim = best_big_sim
                if matched_gallery_speakers is not None and final_name in matched_gallery_speakers:
                    matched_gallery_speakers.add(final_name)

        if final_name is None:
            if mostly_media(spk):
                final_name = f"GAME_VOICE_{game_idx}"
                game_idx += 1
            else:
                final_name = f"VOICE_{chr(ord('A') + guest_idx)}" if guest_idx < 26 else f"VOICE_{guest_idx + 1}"
                guest_idx += 1

        if final_name in user_names:
            final_name = user_names[final_name]
        resolved[spk] = final_name
        logger.debug(f"{spk} (<10s): {final_name} (best join sim {best_sim:.2f})")

    for t in turns:
        if t.speaker in resolved:
            t.speaker = resolved[t.speaker]
        else:
            final_name = f"VOICE_{chr(ord('A') + guest_idx)}" if guest_idx < 26 else f"VOICE_{guest_idx + 1}"
            guest_idx += 1
            if final_name in user_names:
                final_name = user_names[final_name]
            resolved[t.speaker] = final_name
            t.speaker = final_name

    return resolved
