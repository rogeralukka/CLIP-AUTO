"""H1 Stem Separation: Hybrid Transformer Demucs (htdemucs).

Separates raw stream audio into:
- vocals.wav: clean vocal stem for VAD, diarization, transcription
- no_vocals.wav: game audio, sound effects, and background music stem
Adheres strictly to Rule R4: loads model, processes audio, flushes VRAM to 0.
"""
from __future__ import annotations

import os
import gc
import logging
from pathlib import Path
from typing import Tuple, Optional
import numpy as np
import torch
import soundfile as sf

logger = logging.getLogger("clipper.hearing.stems")


def separate_stems(
    audio_path: str,
    output_dir: str,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    chunk_len_s: float = 300.0,  # 5-minute chunks for VRAM safety
    force: bool = False,
) -> Tuple[str, str]:
    """Separate audio into vocals.wav and no_vocals.wav using Demucs htdemucs.
    
    Returns (vocals_path, no_vocals_path).
    """
    os.makedirs(output_dir, exist_ok=True)
    vocals_path = os.path.join(output_dir, "vocals.wav")
    no_vocals_path = os.path.join(output_dir, "no_vocals.wav")

    # If already cached, reuse unless force=True
    if not force and os.path.isfile(vocals_path) and os.path.isfile(no_vocals_path):
        logger.info(f"Using cached stems from {output_dir}")
        return vocals_path, no_vocals_path

    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass

    logger.info(f"Loading Demucs htdemucs on {device}...")
    from demucs.pretrained import get_model
    from demucs.apply import apply_model

    model = get_model("htdemucs")
    model.to(device)
    model.eval()

    chunk_tensor = None
    sources = None
    try:
        # Load audio at Demucs native sample rate (44100 Hz)
        audio_info = sf.info(audio_path)
        sr = 44100
        import librosa
        y, _ = librosa.load(audio_path, sr=sr, mono=False)
        if y.ndim == 1:
            y = np.stack([y, y])  # make stereo
        elif y.shape[0] > 2:
            y = y[:2]

        total_samples = y.shape[1]
        chunk_samples = int(chunk_len_s * sr)

        vocals_chunks = []
        no_vocals_chunks = []

        with torch.no_grad():
            for start_idx in range(0, total_samples, chunk_samples):
                end_idx = min(total_samples, start_idx + chunk_samples)
                chunk_np = y[:, start_idx:end_idx]
                chunk_tensor = torch.tensor(chunk_np, dtype=torch.float32, device=device).unsqueeze(0)
                
                # apply_model returns tensor of shape (batch, sources, channels, time)
                # htdemucs sources: 0=drums, 1=bass, 2=other, 3=vocals
                sources = apply_model(model, chunk_tensor, device=device, split=True, overlap=0.25, shifts=0)
                
                # Vocals: index 3
                voc = sources[0, 3].cpu().numpy()
                # No-vocals: sum of drums(0) + bass(1) + other(2)
                no_voc = (sources[0, 0] + sources[0, 1] + sources[0, 2]).cpu().numpy()

                vocals_chunks.append(voc)
                no_vocals_chunks.append(no_voc)
                chunk_tensor = None
                sources = None

        full_vocals = np.concatenate(vocals_chunks, axis=1)
        full_no_vocals = np.concatenate(no_vocals_chunks, axis=1)

        # Write out 16kHz mono stems for downstream pipelines
        voc_mono = librosa.to_mono(full_vocals)
        no_voc_mono = librosa.to_mono(full_no_vocals)

        voc_16k = librosa.resample(voc_mono, orig_sr=sr, target_sr=16000)
        no_voc_16k = librosa.resample(no_voc_mono, orig_sr=sr, target_sr=16000)

        sf.write(vocals_path, voc_16k, 16000)
        sf.write(no_vocals_path, no_voc_16k, 16000)
        logger.info(f"Stems successfully saved to {output_dir}")

    finally:
        sources = None
        chunk_tensor = None
        try:
            model.cpu()
        except Exception:
            pass
        del model
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.backends.cuda.cufft_plan_cache.clear()
            except Exception:
                pass
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    return vocals_path, no_vocals_path
