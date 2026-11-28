"""H4 Voice Gallery and Streamer Identification.

Manages persistent speaker embeddings in data/voices/<name>.npy.
Features:
- Auto-enrolls the main streamer from the dominant speaker in the first 10-20 minutes.
- Matches unknown speakers to gallery using ECAPA cosine similarity (threshold >= 0.70).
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


def identify_speakers(
    turns: List[SpeakerTurn],
    speaker_embeddings: Dict[str, np.ndarray],
    default_streamer: str = "SPEED",
    similarity_threshold: float = 0.70,
    gallery_dir: str = VOICES_DIR,
) -> Dict[str, str]:
    """Match clustered speakers to the voice gallery or assign stable GUEST/GAME labels.
    
    Returns mapping: {raw_speaker_id: resolved_name}.
    """
    gallery = load_voice_gallery(gallery_dir)
    user_names = load_user_name_mappings()

    # Calculate speech duration per raw speaker cluster
    durations: Dict[str, float] = {}
    for t in turns:
        dur = t.end - t.start
        durations[t.speaker] = durations.get(t.speaker, 0.0) + dur

    sorted_speakers = sorted(durations.keys(), key=lambda s: durations[s], reverse=True)

    resolved: Dict[str, str] = {}
    guest_idx = 0
    game_idx = 1

    # Check if gallery has default streamer
    has_streamer = default_streamer in gallery

    # Auto-enroll dominant speaker if gallery is empty
    if not has_streamer and sorted_speakers and sorted_speakers[0] in speaker_embeddings:
        dominant_raw = sorted_speakers[0]
        dom_emb = speaker_embeddings[dominant_raw]
        enroll_streamer_if_missing(default_streamer, dom_emb, gallery_dir)
        gallery[default_streamer] = dom_emb

    assigned_gallery_names = set()

    for spk in sorted_speakers:
        emb = speaker_embeddings.get(spk)
        matched_name = None
        best_sim = -1.0

        if emb is not None:
            norm = np.linalg.norm(emb)
            if norm > 1e-6:
                emb = emb / norm
            for g_name, g_emb in gallery.items():
                if g_name in assigned_gallery_names:
                    continue
                sim = float(np.dot(emb, g_emb))
                if sim > best_sim:
                    best_sim = sim
                    if sim >= similarity_threshold:
                        matched_name = g_name

        if matched_name:
            final_name = matched_name
            assigned_gallery_names.add(final_name)
        else:
            # Check if majority of turns are media or live
            spk_turns = [t for t in turns if t.speaker == spk]
            media_count = sum(1 for t in spk_turns if t.live_media == "media")
            is_game = media_count > len(spk_turns) * 0.5

            if is_game:
                final_name = f"GAME_VOICE_{game_idx}"
                game_idx += 1
            else:
                final_name = f"GUEST_{chr(ord('A') + guest_idx)}"
                guest_idx += 1

        # Apply manual rename mapping if present
        if final_name in user_names:
            final_name = user_names[final_name]

        resolved[spk] = final_name

    # Apply resolved names to turns
    for t in turns:
        if t.speaker in resolved:
            t.speaker = resolved[t.speaker]

    return resolved
