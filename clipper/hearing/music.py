"""H2 Music Mood and Copyright Flagging: LAION-CLAP.

Classifies music mood against zero-shot text prompts:
'tense music', 'sad piano', 'hype music', 'calm music', 'horror sound',
'dramatic action', 'upbeat gaming', 'ambient quiet'.
Flags music playing for copyright awareness.
Adheres strictly to Rule R4: loads model, extracts embeddings/moods, flushes VRAM to 0.
"""
from __future__ import annotations

import gc
import logging
from typing import Any, List, Dict, Tuple, Optional
import numpy as np
import torch
import librosa

logger = logging.getLogger("clipper.hearing.music")

MOOD_PROMPTS = [
    "tense music",
    "sad piano",
    "hype music",
    "calm music",
    "horror sound",
    "dramatic action music",
    "upbeat gaming music",
    "ambient silence background",
]


def classify_music_moods(
    audio_path: str,
    chunk_len_s: float = 10.0,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> List[Dict[str, Any]]:
    """Analyze music mood in chunks using LAION-CLAP zero-shot text matching.
    
    Returns list of {"start": float, "end": float, "mood": str, "prob": float, "is_music": bool}
    """
    logger.info(f"Loading LAION-CLAP on {device}...")
    from transformers import ClapModel, ClapProcessor

    model = ClapModel.from_pretrained("laion/clap-htsat-unfused").to(device)
    processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    model.eval()

    results: List[Dict[str, Any]] = []

    try:
        y, sr = librosa.load(audio_path, sr=48000, mono=True)
        chunk_samples = int(chunk_len_s * sr)
        total_chunks = int(np.ceil(len(y) / chunk_samples))

        # Encode text prompts once
        text_inputs = processor(text=MOOD_PROMPTS, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            t_out = model.get_text_features(**text_inputs)
            text_embeds = t_out.pooler_output if hasattr(t_out, "pooler_output") else (t_out.text_embeds if hasattr(t_out, "text_embeds") else t_out)
            text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

        for i in range(total_chunks):
            start_s = i * chunk_len_s
            end_s = min(len(y) / sr, (i + 1) * chunk_len_s)
            chunk = y[i * chunk_samples:(i + 1) * chunk_samples]
            if len(chunk) < chunk_samples:
                chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))

            audio_inputs = processor(audio=chunk, sampling_rate=48000, return_tensors="pt").to(device)
            with torch.no_grad():
                a_out = model.get_audio_features(**audio_inputs)
                audio_embed = a_out.pooler_output if hasattr(a_out, "pooler_output") else (a_out.audio_embeds if hasattr(a_out, "audio_embeds") else a_out)
                audio_embed = audio_embed / audio_embed.norm(dim=-1, keepdim=True)

                similarity = (audio_embed @ text_embeds.T).squeeze(0).cpu().numpy()
                probs = np.exp(similarity * 5.0) / np.sum(np.exp(similarity * 5.0))
                best_idx = int(np.argmax(probs))
                best_prompt = MOOD_PROMPTS[best_idx]
                best_prob = float(probs[best_idx])

                is_music = best_prompt != "ambient silence background" and best_prob > 0.20

                results.append({
                    "start": round(start_s, 2),
                    "end": round(end_s, 2),
                    "mood": best_prompt,
                    "prob": round(best_prob, 3),
                    "is_music": is_music,
                })

        logger.info(f"CLAP classified {len(results)} music mood windows.")
        return results

    finally:
        del model
        del processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
