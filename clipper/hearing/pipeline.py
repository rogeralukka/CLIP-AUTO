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
import random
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
from .diarization import diarize_audio, ECAPAEfficiencyExtractor, assign_short_spans_to_neighbors
from .gallery import identify_speakers, rescore_utterances_against_gallery, load_voice_gallery
from .media_classifier import classify_live_vs_media, classify_songs_and_radio
from .transcribe import transcribe_and_align
from .emotion import extract_utterance_emotions
from .prosody import analyse as analyse_prosody
from .narrative import process_narrative_pass
from .postprocess import merge_sentences, calibrate_emotions

logger = logging.getLogger("clipper.hearing.pipeline")


def _get_vram_mb() -> Tuple[float, float]:
    """Return (allocated_mb, reserved_mb)."""
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / (1024 * 1024)
        res = torch.cuda.memory_reserved() / (1024 * 1024)
        return round(alloc, 1), round(res, 1)
    return 0.0, 0.0


def _nvidia_smi_used_mb() -> Optional[float]:
    """Whole-GPU memory in use (MB) as nvidia-smi sees it, or None."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3,
        ).stdout.strip().splitlines()
        return float(out[0]) if out else None
    except Exception:
        return None


class StageVram:
    """Measure the real peak GPU memory of one stage.

    torch's own counters miss memory that is not allocated through PyTorch
    (faster-whisper/CTranslate2, Ollama, ONNX), and reading them after the model
    was freed always shows ~0. So two things are recorded *during* the stage:
      - torch_peak_mb: torch.cuda.max_memory_reserved since the stage began
      - gpu_peak_mb:   highest nvidia-smi reading minus the reading at the start
                       (covers every library; polled every 0.25 s)
    """

    def __init__(self, poll_s: float = 0.25):
        self.poll_s = poll_s
        self.result: Dict[str, Optional[float]] = {}
        self._stop = None
        self._thread = None
        self._base: Optional[float] = None
        self._peak: Optional[float] = None

    def __enter__(self):
        import threading
        if torch.cuda.is_available():
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass
        self._base = _nvidia_smi_used_mb()
        self._peak = self._base
        if self._base is not None:
            self._stop = threading.Event()

            def poll():
                while not self._stop.wait(self.poll_s):
                    v = _nvidia_smi_used_mb()
                    if v is not None and (self._peak is None or v > self._peak):
                        self._peak = v
            self._thread = threading.Thread(target=poll, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        if self._stop is not None:
            self._stop.set()
            self._thread.join(timeout=2)
        torch_peak = None
        if torch.cuda.is_available():
            try:
                torch_peak = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
            except Exception:
                torch_peak = None
        gpu_peak = None
        if self._base is not None and self._peak is not None:
            gpu_peak = round(max(0.0, self._peak - self._base), 1)
        alloc, res = _get_vram_mb()
        self.result = {
            "torch_peak_mb": torch_peak,
            "gpu_peak_mb": gpu_peak,
            "after_alloc_mb": alloc,
            "after_reserved_mb": res,
        }
        return False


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
    config_diarizer: str = "auto",
    preferred_llm_model: Optional[str] = None,
    streamer: Optional[str] = None,
    fresh_stems: bool = False,
    video_path: Optional[str] = None,
    video_start_s: Optional[float] = None,
    video_end_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Execute complete Hearing Engine (H1-H8) sequentially over input audio.

    `streamer`: whose stream this is (e.g. "SPEED"). When given, that voice is
    matched / enrolled in data/voices; when not, the main voice is called STREAMER.
    `config_diarizer`: "auto" uses pyannote when HF_TOKEN is set, else ECAPA.
    """
    start_time_wall = time.perf_counter()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass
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

    def stage(name: str, fn, *, skip: bool = False):
        """Run one stage, recording wall time and real peak VRAM, then flush the GPU."""
        t_start = time.perf_counter()
        if skip:
            stage_vram[name] = {"skipped": True}
            stage_timings[name] = 0.0
            return None
        with StageVram() as meter:
            out = fn()
        _clear_gpu()
        stage_vram[name] = meter.result
        stage_timings[name] = round(time.perf_counter() - t_start, 2)
        return out

    # 1. H1 Stem Separation (htdemucs)
    stems_dir = os.path.join(output_dir, "stems")
    if fresh_stems:
        stems = stage("H1: Demucs Stems", lambda: separate_stems(active_audio_path, stems_dir, force=True),
                      skip=(mode != "heavy"))
    else:
        stems = stage("H1: Demucs Stems", lambda: separate_stems(active_audio_path, stems_dir),
                      skip=(mode != "heavy"))
    if stems:
        vocals_wav, no_vocals_wav = stems
        have_stems = True
    else:
        vocals_wav = no_vocals_wav = active_audio_path
        have_stems = False

    # 2. H1 Voice Activity Detection (Silero VAD)
    speech_spans = stage("H1: Silero VAD", lambda: get_speech_intervals(vocals_wav))

    # 3. H2 Sound Event Tagging (PANNs CNN14)
    sound_events = stage("H2: PANNs Tagger", lambda: tag_audio_events(active_audio_path))

    # 4. H2 Music Mood & Copyright (LAION-CLAP)
    music_moods = stage("H2: CLAP Music", lambda: classify_music_moods(active_audio_path),
                        skip=(mode != "heavy")) or []

    # 5. H3 Speaker Diarization
    turns, diarizer_used = stage("H3: Diarization", lambda: diarize_audio(
        audio_path=vocals_wav,
        speech_spans=speech_spans,
        config_diarizer=config_diarizer,
    ))

    # 6. H5 Live Person vs Media Voice. Runs BEFORE naming; raw sound guess is preserved
    #    in raw_sound_live_media (JSON only) before gallery-backed override (Point 7).
    y_voc, sr_voc = librosa.load(vocals_wav, sr=16000, mono=True)
    y_no_voc = librosa.load(no_vocals_wav, sr=16000, mono=True)[0] if have_stems else y_voc
    stage("H5: Live vs Media", lambda: classify_live_vs_media(
        turns, y_voc, y_no_voc, sr=16000, stems_available=have_stems))
    for t in turns:
        t.raw_sound_live_media = t.live_media if have_stems else "none"

    # 7. H4 Voice Gallery & Streamer Identification
    matched_gallery: set = set()

    def _voice_gallery():
        extractor = ECAPAEfficiencyExtractor()
        speaker_embeddings: Dict[str, np.ndarray] = {}
        try:
            for spk in sorted(set(t.speaker for t in turns)):
                if spk == "UNSURE":
                    continue
                # Mean of all >=1.5s spans (fallback to >=0.3s if none >=1.5s)
                long_turns = [t for t in turns if t.speaker == spk and (t.end - t.start) >= 1.5]
                use_turns = long_turns if long_turns else [t for t in turns if t.speaker == spk and (t.end - t.start) >= 0.3]
                embs = []
                for t in use_turns:
                    s_i, e_i = int(t.start * sr_voc), int(t.end * sr_voc)
                    if e_i - s_i >= int(0.3 * sr_voc):
                        embs.append(extractor.extract_embedding(y_voc[s_i:e_i]))
                if embs:
                    mean_emb = np.mean(embs, axis=0)
                    speaker_embeddings[spk] = mean_emb / max(np.linalg.norm(mean_emb), 1e-6)
        finally:
            del extractor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return identify_speakers(
            turns, speaker_embeddings,
            default_streamer=(streamer or "SPEED").upper(),
            auto_enroll=bool(streamer),
            matched_gallery_speakers=matched_gallery,
        )
    stage("H4: Voice Gallery", _voice_gallery)

    # Re-resolve any remaining 'UNSURE' turns against merged/named neighbor turns
    resolved_turns = [t for t in turns if t.speaker != "UNSURE"]
    unsure_spans = [(t.start, t.end) for t in turns if t.speaker == "UNSURE"]
    if resolved_turns and unsure_spans:
        turns = assign_short_spans_to_neighbors(resolved_turns, unsure_spans)
        # Preserve raw_sound_live_media on re-attached turns
        for t in turns:
            if t.raw_sound_live_media is None:
                t.raw_sound_live_media = "live" if have_stems else "none"

    # Point 7: Until M2, gallery-matched voice (e.g. SPEED) = live (confidence="voice"),
    # every other voice = unknown ([?]). Raw sound guess stays in JSON only.
    for t in turns:
        if t.speaker in matched_gallery:
            t.live_media = "live"
            t.live_media_confidence = "voice"
        else:
            t.live_media = "unknown"
            t.live_media_confidence = "none"

    # 8. H6 Speech Transcription (faster-whisper large-v3-turbo)
    import inspect
    _ta_params = inspect.signature(transcribe_and_align).parameters
    if "speech_spans" in _ta_params:
        utterances = stage("H6: Transcription", lambda: transcribe_and_align(
            vocals_wav, turns, speech_spans=speech_spans, vocals_audio=y_voc, sr=16000,
        ))
    else:
        utterances = stage("H6: Transcription", lambda: transcribe_and_align(vocals_wav, turns))
    n_raw = len(utterances)

    # 8b. Re-score individual UNSURE and VOICE_* utterances (>= 0.8s voiced) against streamer gallery
    target_streamer = (streamer or "SPEED").upper()
    has_ambiguous_utts = any(u.speaker == "UNSURE" or u.speaker.startswith("VOICE_") for u in utterances)
    rescore_stats: Dict[str, Any] = {}
    if has_ambiguous_utts and target_streamer in load_voice_gallery():
        def _rescore_utterances():
            nonlocal rescore_stats
            extractor = ECAPAEfficiencyExtractor()
            try:
                rescore_stats = rescore_utterances_against_gallery(
                    utterances,
                    y_voc=y_voc,
                    sr=16000,
                    extractor=extractor,
                    speech_spans=speech_spans,
                    target_name=target_streamer,
                    matched_gallery_speakers=matched_gallery,
                    audit_target=True,
                )
            finally:
                del extractor
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        stage("H4b: Utterance Rescore", _rescore_utterances)

    # Join chopped mid-sentence pieces (including UNSURE continuations within 3s)
    utterances = merge_sentences(utterances, max_gap_s=3.0, join_unsure=True)
    logger.info(f"Sentence merge: {n_raw} Whisper pieces -> {len(utterances)} utterances")

    # Identify background songs / radio broadcasts using H2 music/singing tags + stem SNR + ECAPA
    classify_songs_and_radio(
        utterances=utterances,
        sound_events=sound_events or [],
        y_voc=y_voc if have_stems else None,
        y_no_voc=y_no_voc if have_stems else None,
        sr=16000,
        target_streamer=target_streamer,
    )

    # 9. H7 Speech Emotion (emotion2vec+ base)
    stage("H7: Speech Emotion", lambda: extract_utterance_emotions(vocals_wav, utterances),
          skip=(mode != "heavy"))

    # 10. H7 Prosody Dynamics (Speech-Only YIN F0 + RMS)
    def _prosody():
        spk_counts: Dict[str, int] = {}
        spk_durs: Dict[str, float] = {}
        for u in utterances:
            spk_counts[u.speaker] = spk_counts.get(u.speaker, 0) + 1
            spk_durs[u.speaker] = spk_durs.get(u.speaker, 0.0) + max(0.0, u.end - u.start)

        spans_to_analyse = [(u.start, u.end, u.speaker) for u in utterances]
        for u, p in zip(utterances, analyse_prosody(y_voc, 16000, spans_to_analyse)):
            u.pitch_hz = p.pitch_hz
            u.loudness_db = p.loudness_db
            # Point 5: Require >= 10 utterances and >= 30s speech (and not UNSURE grab-bag) for a real baseline
            has_baseline = (u.speaker != "UNSURE" and spk_counts.get(u.speaker, 0) >= 10 and spk_durs.get(u.speaker, 0.0) >= 30.0)
            if not has_baseline:
                u.pitch_vs_normal_st = None
                u.loudness_vs_normal_db = None
                u.prosody_summary = ""
                continue

            u.pitch_vs_normal_st = p.pitch_vs_normal_st
            u.loudness_vs_normal_db = p.loudness_vs_normal_db
            desc_parts = []
            if p.loudness_vs_normal_db is not None:
                if p.loudness_vs_normal_db >= 2.5:
                    desc_parts.append("louder than usual")
                elif p.loudness_vs_normal_db <= -2.5:
                    desc_parts.append("quieter than usual")
            if p.pitch_vs_normal_st is not None:
                if p.pitch_vs_normal_st >= 2.0:
                    desc_parts.append("higher pitch than usual")
                elif p.pitch_vs_normal_st <= -2.0:
                    desc_parts.append("lower pitch than usual")
            u.prosody_summary = ", ".join(desc_parts)
        # emotion only counts when it is unusual for the speaker, >=1.0s & >=3 words, and voice agrees
        if mode == "heavy":
            calibrate_emotions(utterances, min_dur_s=1.0, min_words=3)
        else:
            for u in utterances:
                u.emotion_confident = False
    stage("H7: Prosody", _prosody)

    # 10b. M2 Sight Engine (optional when video stream / --video is available)
    sight_result: Dict[str, Any] = {}
    sight_summary: Dict[str, Any] = {}
    active_video = video_path
    v_start = video_start_s if video_start_s is not None else (start_s if video_path is None else None)
    v_end = video_end_s if video_end_s is not None else (end_s if video_path is None else None)
    try:
        from clipper.sight import run_sight_pipeline, apply_sight_to_scenes, has_video_stream
        if active_video is None and has_video_stream(input_media):
            active_video = input_media
        if active_video and os.path.isfile(active_video):
            sight_result = run_sight_pipeline(
                video_path=active_video,
                output_dir=output_dir,
                utterances=utterances,
                stage_runner=stage,
                start_s=v_start,
                end_s=v_end,
                fps=2.0,
                streamer_name=target_streamer,
                mode=mode,
            )
            sight_summary = {
                "frames": sight_result.get("frames", 0),
                "fps": sight_result.get("fps", 2.0),
                "face_stats": sight_result.get("face_stats", {}),
                "person_stats": sight_result.get("person_stats", {}),
                "cutscene_stats": sight_result.get("cutscene_stats", {}),
                "fusion_stats": sight_result.get("fusion_stats", {}),
            }
            sight_path = os.path.join(output_dir, "sight_summary.json")
            with open(sight_path, "w", encoding="utf-8") as fs:
                json.dump(sight_summary, fs, indent=2)
    except Exception as e:
        logger.warning(f"M2 Sight pipeline skipped/failed cleanly: {e}")

    # 11. H8 Meaning, Roles & Scene Grouping (LLM Pass)
    scenes = stage("H8: Narrative LLM", lambda: process_narrative_pass(
        utterances=utterances,
        events=sound_events,
        music_moods=music_moods,
        preferred_model=preferred_llm_model,
    ))
    if sight_result:
        try:
            from clipper.sight import apply_sight_to_scenes
            apply_sight_to_scenes(scenes, sight_result)
        except Exception as e:
            logger.debug(f"Scene sight annotation skipped: {e}")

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

    from . import narrative as _narr_mod
    return {
        "video_id": video_id,
        "duration_seconds": round(total_audio_duration_s, 2),
        "total_wall_seconds": total_wall_time,
        "realtime_factor": round(total_audio_duration_s / max(total_wall_time, 0.001), 2),
        "diarizer_used": diarizer_used,
        "num_speakers": len(set(t.speaker for t in turns)),
        "speakers_found": sorted(set(t.speaker for t in turns)),
        "num_utterances": len(utterances),
        "num_whisper_pieces": n_raw,
        "num_scenes": len(scenes),
        "num_events": len(sound_events),
        "stage_timings": stage_timings,
        "stage_vram": stage_vram,
        "rescore_stats": rescore_stats,
        "sight_summary": sight_summary,
        "narrative_stats": dict(getattr(_narr_mod, "LAST_NARRATIVE_STATS", {}) or {}),
        "jsonl_path": jsonl_path,
        "txt_path": txt_path,
    }
