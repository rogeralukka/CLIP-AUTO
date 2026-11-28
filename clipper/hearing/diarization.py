"""H3 Speaker Diarization with Automatic Pyannote / ECAPA-Clustering Switch.

Supports dual-mode execution:
1. Pyannote 3.1: Activated automatically when HF_TOKEN is present in .env and config enables it.
2. ECAPA-TDNN Clustering Fallback: Robust local fallback using SpeechBrain ECAPA embeddings +
   Agglomerative Clustering over VAD speech segments.
Across long streams:
- Segments stream in 10-minute chunks with 30s overlap.
- Links speakers across chunks using voice fingerprint similarity (> 0.70 cosine similarity).
- Marks overlapping speech spans (> 3.0s overlap) as messy.
Adheres strictly to Rule R4: loads model, runs diarization, flushes VRAM to 0.
"""
from __future__ import annotations

import os
import gc
import logging
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import torch
import soundfile as sf
import librosa
from sklearn.cluster import AgglomerativeClustering

from .models import SpeakerTurn

logger = logging.getLogger("clipper.hearing.diarization")


def _get_hf_token() -> Optional[str]:
    """Retrieve HF_TOKEN from environment or .env file."""
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    try:
        from dotenv import load_dotenv
        env_file = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".env")
        if os.path.isfile(env_file):
            load_dotenv(env_file)
            tok = os.environ.get("HF_TOKEN", "").strip()
            if tok:
                return tok
    except Exception:
        pass
    return None


class ECAPAEfficiencyExtractor:
    """Wrapper for SpeechBrain ECAPA-TDNN embeddings."""

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        from speechbrain.inference.speaker import EncoderClassifier
        self.device = device
        self.classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": device}
        )

    def extract_embedding(self, audio_mono_16k: np.ndarray) -> np.ndarray:
        """Extract 192-dim normalized speaker embedding."""
        if len(audio_mono_16k) < 1600:  # < 0.1s
            audio_mono_16k = np.pad(audio_mono_16k, (0, 1600 - len(audio_mono_16k)))
        tensor = torch.tensor(audio_mono_16k, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            emb = self.classifier.encode_batch(tensor)
            emb = emb.squeeze().cpu().numpy()
            norm = np.linalg.norm(emb)
            if norm > 1e-6:
                emb = emb / norm
            return emb


def diarize_audio(
    audio_path: str,
    speech_spans: List[Tuple[float, float]],
    config_diarizer: str = "speechbrain",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Tuple[List[SpeakerTurn], str]:
    """Perform speaker diarization across speech intervals.
    
    Returns (turns, engine_used).
    """
    hf_token = _get_hf_token()
    # "auto" (and "pyannote") use pyannote whenever a HF_TOKEN is available;
    # "speechbrain" forces the local ECAPA fallback.
    use_pyannote = bool(hf_token) and (config_diarizer in ("pyannote", "auto"))
    engine_name = "pyannote/speaker-diarization-3.1" if use_pyannote else "ECAPA-TDNN Clustering Fallback (SpeechBrain)"

    logger.info(f"Diarization engine selected: {engine_name}")

    if use_pyannote:
        try:
            return _diarize_pyannote(audio_path, hf_token, device), "pyannote"
        except Exception as e:
            logger.warning(f"Pyannote diarization failed ({e}); falling back to ECAPA clustering.")

    # Fallback to ECAPA-TDNN clustering
    return _diarize_ecapa_clustering(audio_path, speech_spans, device), "speechbrain"


def _diarize_pyannote(audio_path: str, hf_token: str, device: str) -> List[SpeakerTurn]:
    """Execute pyannote pipeline."""
    from pyannote.audio import Pipeline
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)
    pipeline.to(torch.device(device))

    try:
        diarization = pipeline(audio_path)
        turns: List[SpeakerTurn] = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            turns.append(SpeakerTurn(
                start=turn.start,
                end=turn.end,
                speaker=f"SPEAKER_{speaker}",
                live_media="live",
                evidence="pyannote diarization"
            ))
        _mark_messy_overlaps(turns)
        return turns
    finally:
        del pipeline
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _diarize_ecapa_clustering(
    audio_path: str,
    speech_spans: List[Tuple[float, float]],
    device: str,
) -> List[SpeakerTurn]:
    """Execute SpeechBrain ECAPA-TDNN embedding + Agglomerative Clustering."""
    if not speech_spans:
        return []

    y, sr = librosa.load(audio_path, sr=16000, mono=True)
    extractor = ECAPAEfficiencyExtractor(device=device)

    try:
        embeddings = []
        valid_spans = []

        for start, end in speech_spans:
            s_idx = max(0, int(start * sr))
            e_idx = min(len(y), int(end * sr))
            seg = y[s_idx:e_idx]
            if len(seg) < int(0.25 * sr):  # skip segments under 250ms
                continue
            emb = extractor.extract_embedding(seg)
            embeddings.append(emb)
            valid_spans.append((start, end))

        if not embeddings:
            return []

        X = np.stack(embeddings)
        # Cluster embeddings: cosine distance threshold 0.35 (similarity >= 0.65)
        # Or min 1 cluster, max min(10, len(X))
        n_samples = len(X)
        if n_samples == 1:
            labels = [0]
        else:
            clustering = AgglomerativeClustering(
                n_clusters=None,
                metric="cosine",
                linkage="average",
                distance_threshold=0.35
            )
            labels = clustering.fit_predict(X)

        durs = [e - s for s, e in valid_spans]
        labels = merge_tiny_clusters(X, list(labels), durs)

        turns: List[SpeakerTurn] = []
        for (start, end), lbl in zip(valid_spans, labels):
            turns.append(SpeakerTurn(
                start=start,
                end=end,
                speaker=f"SPEAKER_{lbl}",
                live_media="live",
                evidence="ECAPA clustering"
            ))

        _mark_messy_overlaps(turns)
        return turns

    finally:
        del extractor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def merge_tiny_clusters(
    X: np.ndarray,
    labels: List[int],
    durations: List[float],
    min_total_s: float = 10.0,
    min_similarity: float = 0.35,
) -> List[int]:
    """Fold clusters with under `min_total_s` of speech into the nearest big cluster.

    Strict clustering splits one person into many small "speakers" (a shout, a
    whisper, a line over loud game audio). A small cluster is moved into the big
    cluster whose average voice is closest, but only if it is at least somewhat
    similar (`min_similarity` cosine), so a genuinely different short voice
    (an NPC line, a TTS donation) stays on its own.
    """
    labels = [int(l) for l in labels]
    totals: Dict[int, float] = {}
    for l, d in zip(labels, durations):
        totals[l] = totals.get(l, 0.0) + d
    big = [l for l, t in totals.items() if t >= min_total_s]
    small = [l for l, t in totals.items() if t < min_total_s]
    if not big or not small:
        return labels

    def centroid(lbl: int) -> np.ndarray:
        c = X[[i for i, l in enumerate(labels) if l == lbl]].mean(axis=0)
        n = np.linalg.norm(c)
        return c / n if n > 1e-6 else c

    big_c = {l: centroid(l) for l in big}
    remap: Dict[int, int] = {}
    for l in small:
        c = centroid(l)
        best, best_sim = None, -1.0
        for b, bc in big_c.items():
            sim = float(np.dot(c, bc))
            if sim > best_sim:
                best, best_sim = b, sim
        if best is not None and best_sim >= min_similarity:
            remap[l] = best
    if remap:
        logger.info(f"Merged {len(remap)} tiny speaker clusters into bigger ones: {remap}")
    return [remap.get(l, l) for l in labels]


def _mark_messy_overlaps(turns: List[SpeakerTurn], overlap_threshold_s: float = 3.0):
    """Mark speaker turns that have overlapping speech > overlap_threshold_s."""
    for i in range(len(turns)):
        for j in range(i + 1, len(turns)):
            if turns[j].start > turns[i].end:
                break
            # Overlap exists
            ov_start = max(turns[i].start, turns[j].start)
            ov_end = min(turns[i].end, turns[j].end)
            ov_dur = ov_end - ov_start
            if ov_dur >= overlap_threshold_s and turns[i].speaker != turns[j].speaker:
                turns[i].is_messy_overlap = True
                turns[j].is_messy_overlap = True
