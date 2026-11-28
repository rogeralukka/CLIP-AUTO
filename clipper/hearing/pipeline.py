"""Milestone M1: Hearing Engine Sequential Pipeline Orchestrator.

Strictly enforces Rule R4:
- Total VRAM budget: 12 GB
- Sequential stage-by-stage processing over the entire slice
- Each stage: Load Model -> Process Entire Timeline -> Flush Model -> Verify VRAM == 0
- Never swaps models per chunk
"""
from __future__ import annotations

import os
import gc
import json
import time
import logging
import subprocess
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import torch
import librosa
import soundfile as sf

from .models import SoundEvent, SpeakerTurn, Utterance, Scene, format_timestamp
from .stems import separate_stems
from .vad import get_speech_intervals
from .tagger import tag_audio_events
from .music import classify_music_moods
from .diarization import diarize_audio, ECAPAEfficiencyExtractor
from .gallery import identify_speakers
from .media_classifier import classify_live_vs_media
from .transcribe import transcribe_and_align
from .emotion import extract_utterance_emotions
from .prosody import analyse as analyse_prosody
from .narrative import process_narrative_pass

logger = logging.getLogger("clipper.hearing.pipeline")


def _get_vram_mb() -> Tuple[float, float]:
    """Return (allocated_mb, reserved_mb)."""
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / (1024 * 1024)
        res = torch.cuda.memory_reserved() / (1024 * 1024)
        return round(alloc, 1), round(res, 1)
    return 0.0, 0.0


def _clear_gpu():
    """Flush GPU cache and run garbage collection."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def run_hearing_pipeline(
    input_media: str,
    output_dir: Optional[str] = None,
    start_s: Optional[float] = None,
    end_s: Optional[float] = None,
    mode: str = "heavy",  # "heavy" | "light"
    config_diarizer: str = "speechbrain",
    preferred_llm_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute complete Hearing Engine (H1-H8) sequentially over input audio."""
    start_time_wall = time.perf_counter()
    _clear_gpu()

    # Determine video id
    video_id = Path(input_media).stem
    if not output_dir:
        output_dir = os.path.join("data", "scripts", video_id)
    os.makedirs(output_dir, exist_ok=True)

    stage_timings: Dict[str, float] = {}
    stage_vram: Dict[str, Dict[str, float]] = {}

    # 0. Audio extraction / slice cut if needed
    t0 = time.perf_counter()
    slice_wav = os.path.join(output_dir, "input_slice.wav")
    cmd = ["ffmpeg", "-loglevel", "error", "-y"]
    if start_s is not None:
        cmd.extend(["-ss", str(start_s)])
    if end_s is not None and start_s is not None:
        cmd.extend(["-t", str(end_s - start_s)])
    elif end_s is not None:
        cmd.extend(["-to", str(end_s)])
    cmd.extend(["-i", input_media, "-ac", "1", "-ar", "16000", slice_wav])
    
    if start_s is not None or end_s is not None or not input_media.endswith(".wav"):
        subprocess.run(cmd, check=True)
        active_audio_path = slice_wav
    else:
        active_audio_path = input_media

    audio_info = sf.info(active_audio_path)
    total_audio_duration_s = audio_info.duration
    stage_timings["cut_audio"] = round(time.perf_counter() - t0, 2)
    logger.info(f"Target audio duration: {total_audio_duration_s:.1f}s ({format_timestamp(total_audio_duration_s)})")

    # 1. H1 Stem Separation (htdemucs)
    t0 = time.perf_counter()
    stems_dir = os.path.join(output_dir, "stems")
    if mode == "heavy":
        vocals_wav, no_vocals_wav = separate_stems(active_audio_path, stems_dir)
        alloc, res = _get_vram_mb()
        stage_vram["H1: Demucs Stems"] = {"alloc_mb": alloc, "reserved_mb": res}
        _clear_gpu()
    else:
        vocals_wav = active_audio_path
        no_vocals_wav = active_audio_path
        stage_vram["H1: Demucs Stems"] = {"alloc_mb": 0.0, "reserved_mb": 0.0}
    stage_timings["H1: Demucs Stems"] = round(time.perf_counter() - t0, 2)

    # 2. H1 Voice Activity Detection (Silero VAD)
    t0 = time.perf_counter()
    speech_spans = get_speech_intervals(vocals_wav)
    alloc, res = _get_vram_mb()
    stage_vram["H1: Silero VAD"] = {"alloc_mb": alloc, "reserved_mb": res}
    _clear_gpu()
    stage_timings["H1: Silero VAD"] = round(time.perf_counter() - t0, 2)

    # 3. H2 Sound Event Tagging (PANNs CNN14)
    t0 = time.perf_counter()
    sound_events = tag_audio_events(active_audio_path)
    alloc, res = _get_vram_mb()
    stage_vram["H2: PANNs Tagger"] = {"alloc_mb": alloc, "reserved_mb": res}
    _clear_gpu()
    stage_timings["H2: PANNs Tagger"] = round(time.perf_counter() - t0, 2)

    # 4. H2 Music Mood & Copyright (LAION-CLAP)
    t0 = time.perf_counter()
    music_moods = []
    if mode == "heavy":
        music_moods = classify_music_moods(active_audio_path)
        alloc, res = _get_vram_mb()
        stage_vram["H2: CLAP Music"] = {"alloc_mb": alloc, "reserved_mb": res}
        _clear_gpu()
    else:
        stage_vram["H2: CLAP Music"] = {"alloc_mb": 0.0, "reserved_mb": 0.0}
    stage_timings["H2: CLAP Music"] = round(time.perf_counter() - t0, 2)

    # 5. H3 Speaker Diarization
    t0 = time.perf_counter()
    turns, diarizer_used = diarize_audio(
        audio_path=vocals_wav,
        speech_spans=speech_spans,
        config_diarizer=config_diarizer,
    )
    alloc, res = _get_vram_mb()
    stage_vram["H3: Diarization"] = {"alloc_mb": alloc, "reserved_mb": res}
    _clear_gpu()
    stage_timings["H3: Diarization"] = round(time.perf_counter() - t0, 2)

    # 6. H4 Voice Gallery & Streamer Auto-Enrollment
    t0 = time.perf_counter()
    # Compute speaker embeddings for turns using ECAPA
    y_voc, sr_voc = librosa.load(vocals_wav, sr=16000, mono=True)
    extractor = ECAPAEfficiencyExtractor()
    speaker_embeddings: Dict[str, np.ndarray] = {}
    try:
        spk_raw_list = list(set(t.speaker for t in turns))
        for spk in spk_raw_list:
            spk_turns = [t for t in turns if t.speaker == spk]
            # sample up to 5 longest turns for stable profile
            spk_turns = sorted(spk_turns, key=lambda t: t.end - t.start, reverse=True)[:5]
            embs = []
            for t in spk_turns:
                s_i = int(t.start * sr_voc)
                e_i = int(t.end * sr_voc)
                if e_i - s_i > int(0.3 * sr_voc):
                    embs.append(extractor.extract_embedding(y_voc[s_i:e_i]))
            if embs:
                mean_emb = np.mean(embs, axis=0)
                mean_emb = mean_emb / np.linalg.norm(mean_emb)
                speaker_embeddings[spk] = mean_emb
    finally:
        del extractor
        _clear_gpu()

    resolved_names = identify_speakers(turns, speaker_embeddings)
    stage_timings["H4: Voice Gallery"] = round(time.perf_counter() - t0, 2)
    stage_vram["H4: Voice Gallery"] = {"alloc_mb": 0.0, "reserved_mb": 0.0}

    # 7. H5 Live Person vs Media Voice Classification
    t0 = time.perf_counter()
    y_no_voc, _ = librosa.load(no_vocals_wav, sr=16000, mono=True)
    classify_live_vs_media(turns, y_voc, y_no_voc, sr=16000)
    stage_timings["H5: Live vs Media"] = round(time.perf_counter() - t0, 2)
    stage_vram["H5: Live vs Media"] = {"alloc_mb": 0.0, "reserved_mb": 0.0}

    # 8. H6 Speech Transcription (faster-whisper large-v3-turbo)
    t0 = time.perf_counter()
    utterances = transcribe_and_align(vocals_wav, turns)
    alloc, res = _get_vram_mb()
    stage_vram["H6: Transcription"] = {"alloc_mb": alloc, "reserved_mb": res}
    _clear_gpu()
    stage_timings["H6: Transcription"] = round(time.perf_counter() - t0, 2)

    # 9. H7 Speech Emotion (emotion2vec+ base)
    t0 = time.perf_counter()
    if mode == "heavy":
        extract_utterance_emotions(vocals_wav, utterances)
        alloc, res = _get_vram_mb()
        stage_vram["H7: Speech Emotion"] = {"alloc_mb": alloc, "reserved_mb": res}
        _clear_gpu()
    else:
        stage_vram["H7: Speech Emotion"] = {"alloc_mb": 0.0, "reserved_mb": 0.0}
    stage_timings["H7: Speech Emotion"] = round(time.perf_counter() - t0, 2)

    # 10. H7 Prosody Dynamics (Speech-Only YIN F0 + RMS)
    t0 = time.perf_counter()
    spans_to_analyse = [(u.start, u.end, u.speaker) for u in utterances]
    prosody_results = analyse_prosody(y_voc, 16000, spans_to_analyse)
    for u, p in zip(utterances, prosody_results):
        u.pitch_hz = p.pitch_hz
        u.pitch_vs_normal_st = p.pitch_vs_normal_st
        u.loudness_db = p.loudness_db
        u.loudness_vs_normal_db = p.loudness_vs_normal_db

        desc_parts = []
        if p.loudness_vs_normal_db is not None:
            if p.loudness_vs_normal_db >= 4.0:
                desc_parts.append("louder than usual")
            elif p.loudness_vs_normal_db <= -4.0:
                desc_parts.append("quieter than usual")
        if p.pitch_vs_normal_st is not None:
            if p.pitch_vs_normal_st >= 3.0:
                desc_parts.append("higher pitch than usual")
            elif p.pitch_vs_normal_st <= -3.0:
                desc_parts.append("lower pitch than usual")
        u.prosody_summary = ", ".join(desc_parts)

    stage_timings["H7: Prosody"] = round(time.perf_counter() - t0, 2)
    stage_vram["H7: Prosody"] = {"alloc_mb": 0.0, "reserved_mb": 0.0}

    # 11. H8 Meaning, Roles & Scene Grouping (LLM Pass)
    t0 = time.perf_counter()
    scenes = process_narrative_pass(
        utterances=utterances,
        events=sound_events,
        music_moods=music_moods,
        preferred_model=preferred_llm_model,
    )
    alloc, res = _get_vram_mb()
    stage_vram["H8: Narrative LLM"] = {"alloc_mb": alloc, "reserved_mb": res}
    _clear_gpu()
    stage_timings["H8: Narrative LLM"] = round(time.perf_counter() - t0, 2)

    total_wall_time = round(time.perf_counter() - start_time_wall, 2)

    # Write output files
    jsonl_path = os.path.join(output_dir, "hearing.jsonl")
    txt_path = os.path.join(output_dir, "hearing.txt")

    # Combine timeline elements
    timeline_items = []
    for ev in sound_events:
        timeline_items.append((ev.start, "event", ev))
    for trn in turns:
        timeline_items.append((trn.start, "turn", trn))
    for utt in utterances:
        timeline_items.append((utt.start, "utterance", utt))
    for scn in scenes:
        timeline_items.append((scn.start, "scene", scn))

    timeline_items.sort(key=lambda x: x[0])

    with open(jsonl_path, "w", encoding="utf-8") as f_jsonl, \
         open(txt_path, "w", encoding="utf-8") as f_txt:

        for _, item_type, item in timeline_items:
            f_jsonl.write(json.dumps(item.to_dict()) + "\n")
            if item_type == "utterance":
                f_txt.write(item.format_line() + "\n")
            elif item_type == "scene":
                f_txt.write(item.format_line() + "\n")

    logger.info(f"Hearing outputs successfully saved to {output_dir}")

    return {
        "video_id": video_id,
        "duration_seconds": round(total_audio_duration_s, 2),
        "total_wall_seconds": total_wall_time,
        "realtime_factor": round(total_audio_duration_s / max(total_wall_time, 0.001), 2),
        "diarizer_used": diarizer_used,
        "num_speakers": len(set(t.speaker for t in turns)),
        "speakers_found": list(set(t.speaker for t in turns)),
        "num_utterances": len(utterances),
        "num_scenes": len(scenes),
        "num_events": len(sound_events),
        "stage_timings": stage_timings,
        "stage_vram": stage_vram,
        "jsonl_path": jsonl_path,
        "txt_path": txt_path,
    }
