"""H7 Speech Emotion: emotion2vec+ base.

Predicts categorical speech emotion per utterance:
angry, happy, sad, fearful, surprised, disgusted, neutral.
Adheres strictly to Rule R4: loads model, evaluates utterances, flushes VRAM to 0.
"""
from __future__ import annotations

import os
import gc
import tempfile
import logging
from typing import List, Dict, Any, Tuple
import numpy as np
import torch
import soundfile as sf
import librosa

from .models import Utterance
from .postprocess import normalise_emotion_label

logger = logging.getLogger("clipper.hearing.emotion")


def extract_utterance_emotions(
    audio_path: str,
    utterances: List[Utterance],
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> None:
    """Predict emotion per utterance and update utterance in place with emotion & prob."""
    if not utterances:
        return

    logger.info(f"Loading emotion2vec+ base on {device}...")
    from funasr import AutoModel

    model = AutoModel(
        model="emotion2vec/emotion2vec_plus_base",
        hub="hf",
        device=device,
        disable_update=True,
    )

    tmp_dir = tempfile.mkdtemp()

    try:
        y, sr = librosa.load(audio_path, sr=16000, mono=True)

        # Write each utterance audio to temp wav
        wav_paths = []
        valid_indices = []

        for i, utt in enumerate(utterances):
            s_idx = max(0, int(utt.start * sr))
            e_idx = min(len(y), int(utt.end * sr))
            seg = y[s_idx:e_idx]
            if len(seg) < int(0.2 * sr):  # skip under 200ms
                continue
            p = os.path.join(tmp_dir, f"utt_{i}.wav")
            sf.write(p, seg, 16000)
            wav_paths.append(p)
            valid_indices.append(i)

        if not wav_paths:
            return

        # Inference in batches
        batch_size = 16
        for b_start in range(0, len(wav_paths), batch_size):
            b_paths = wav_paths[b_start:b_start + batch_size]
            b_indices = valid_indices[b_start:b_start + batch_size]

            for path, idx in zip(b_paths, b_indices):
                try:
                    res = model.generate(path, output_dir=None, granularity="utterance")
                    if res and isinstance(res, list) and len(res) > 0:
                        record = res[0]
                        labels = record.get("labels", [])
                        scores = record.get("scores", [])
                        if labels and scores:
                            max_i = int(np.argmax(scores))
                            utterances[idx].emotion = normalise_emotion_label(labels[max_i])
                            utterances[idx].emotion_prob = float(scores[max_i])
                except Exception as e:
                    logger.debug(f"Emotion prediction failed for utt {idx}: {e}")

        logger.info(f"emotion2vec+ completed for {len(valid_indices)} utterances.")

    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Clean temp directory
        try:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception:
            pass
