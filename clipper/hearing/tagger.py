"""H2 Sound Event Tagging: PANNs CNN14 AudioSet Tagger.

Detects key audio events across stream audio:
laughter, screaming, crying, gasp, cheering, applause, music, singing,
gunshot, explosion, vehicle, crash, crowd, silence.
Adheres strictly to Rule R4: loads model, processes audio, flushes VRAM to 0.
"""
from __future__ import annotations

import gc
import logging
from typing import List, Dict, Tuple, Optional
import numpy as np
import torch
import soundfile as sf
import librosa

from .models import SoundEvent

logger = logging.getLogger("clipper.hearing.tagger")

TARGET_CLASSES = {
    "laughter": ["Laughter", "Giggle", "Snicker", "Chuckle, chortle"],
    "screaming": ["Screaming", "Shout", "Yell"],
    "crying": ["Crying, sobbing", "Wail, moan"],
    "gasp": ["Gasp", "Pant", "Sigh"],
    "cheering": ["Cheering", "Applause"],
    "applause": ["Applause", "Clapping"],
    "music": ["Music", "Musical instrument"],
    "singing": ["Singing", "Choir"],
    "gunshot": ["Gunshot, gunfire", "Machine gun", "Cap gun"],
    "explosion": ["Explosion", "Boom", "Burst, pop"],
    "vehicle": ["Vehicle", "Motor vehicle (road)", "Car", "Engine"],
    "crash": ["Crash", "Traffic noise, roadway noise"],
    "crowd": ["Crowd", "Hubbub, babble"],
    "silence": ["Silence"],
}


def tag_audio_events(
    audio_path: str,
    window_s: float = 2.0,
    hop_s: float = 1.0,
    min_prob: float = 0.15,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> List[SoundEvent]:
    """Run PANNs CNN14 tagger over audio and return prominent sound events."""
    logger.info(f"Loading PANNs CNN14 tagger on {device}...")
    from panns_inference import AudioTagging, labels

    tagger = AudioTagging(checkpoint_path=None, device=device)
    class_labels = list(labels)

    # Build target index mapping
    target_indices: Dict[str, List[int]] = {}
    for target_key, class_names in TARGET_CLASSES.items():
        indices = []
        for cn in class_names:
            for idx, lbl in enumerate(class_labels):
                if cn.lower() in lbl.lower():
                    indices.append(idx)
        if indices:
            target_indices[target_key] = list(set(indices))

    events: List[SoundEvent] = []

    try:
        y, sr = librosa.load(audio_path, sr=32000, mono=True)
        total_duration = len(y) / sr
        window_samples = int(window_s * sr)
        hop_samples = int(hop_s * sr)

        chunks = []
        timestamps = []
        for start_idx in range(0, len(y) - window_samples // 2, hop_samples):
            end_idx = min(len(y), start_idx + window_samples)
            chunk = y[start_idx:end_idx]
            if len(chunk) < window_samples:
                chunk = np.pad(chunk, (0, window_samples - len(chunk)))
            chunks.append(chunk)
            t_start = start_idx / sr
            t_end = min(total_duration, end_idx / sr)
            timestamps.append((t_start, t_end))

        if not chunks:
            return []

        # Run inference in batches of 32
        batch_size = 32
        clipwise_all = []
        for b_start in range(0, len(chunks), batch_size):
            b_chunks = np.stack(chunks[b_start:b_start + batch_size])
            out, _ = tagger.inference(b_chunks)
            clipwise_all.append(out)

        clipwise = np.concatenate(clipwise_all, axis=0)

        for i, (t_start, t_end) in enumerate(timestamps):
            probs = clipwise[i]
            # Check target classes
            best_tag = None
            best_prob = 0.0

            for target_key, idxs in target_indices.items():
                p = float(np.max(probs[idxs]))
                if p > best_prob and p >= min_prob:
                    best_prob = p
                    best_tag = target_key

            if best_tag and best_prob >= min_prob:
                events.append(SoundEvent(
                    start=t_start,
                    end=t_end,
                    tag=best_tag,
                    prob=best_prob,
                    music_playing=(best_tag == "music" and best_prob >= 0.35)
                ))

        logger.info(f"PANNs tagged {len(events)} significant audio events.")
        return events

    finally:
        del tagger
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
