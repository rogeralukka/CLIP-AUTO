"""Unit tests for Hearing Engine (Milestone M1)."""
import os
import sys
from pathlib import Path

repo_root = str(Path(__file__).resolve().parent.parent)
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import json
import numpy as np
import pytest
from unittest.mock import patch, MagicMock

from clipper.hearing.models import SoundEvent, SpeakerTurn, Utterance, Scene, format_timestamp
from clipper.hearing.gallery import (
    load_voice_gallery,
    enroll_streamer_if_missing,
    identify_speakers,
    load_user_name_mappings,
)
from clipper.hearing.media_classifier import classify_live_vs_media, apply_visual_evidence_hook
from clipper.hearing.diarization import _get_hf_token, _mark_messy_overlaps
from clipper.hearing.narrative import _dedupe_scenes, process_narrative_pass


def test_format_timestamp():
    assert format_timestamp(0.0) == "00:00:00.0"
    assert format_timestamp(75.5) == "00:01:15.5"
    assert format_timestamp(3661.2) == "01:01:01.2"


def test_models_serialization():
    ev = SoundEvent(start=10.0, end=12.0, tag="screaming", prob=0.92, music_mood="tense music")
    d = ev.to_dict()
    assert d["type"] == "event"
    assert d["event"] == "screaming"
    assert d["prob"] == 0.92
    assert d["music_mood"] == "tense music"

    turn = SpeakerTurn(start=1.0, end=5.0, speaker="SPEED", live_media="live", evidence="dry mic")
    td = turn.to_dict()
    assert td["type"] == "turn"
    assert td["speaker"] == "SPEED"

    utt = Utterance(
        start=1.2, end=4.8, speaker="SPEED", text="Hello world",
        live_media="live", role="reaction", emotion="surprised",
        emotion_prob=0.85, pitch_hz=210.0, loudness_db=-14.0,
        prosody_summary="louder than usual", live_media_confidence="high",
    )
    ud = utt.to_dict()
    assert ud["type"] == "utterance"
    assert ud["role"] == "reaction"
    assert ud["emotion"] == "surprised"

    line = utt.format_line()
    assert "00:00:01.2" in line
    assert "SPEED" in line
    assert "[live, mic]" in line
    assert "Hello world" in line

    scene = Scene(start=0.0, end=60.0, summary="Speed introduces the stream", participants=["SPEED"])
    sd = scene.to_dict()
    assert sd["type"] == "scene"
    assert "00:00:00.0-00:01:00.0  SCENE: Speed introduces the stream" == scene.format_line()


def test_diarization_hf_token_detection(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    # When HF_TOKEN is absent, fallback is used
    token = _get_hf_token()
    # Should be None if not in .env or env
    assert token is None or isinstance(token, str)


def test_diarization_messy_overlap():
    turns = [
        SpeakerTurn(start=10.0, end=20.0, speaker="SPEED"),
        SpeakerTurn(start=12.0, end=18.0, speaker="GUEST_A"),  # 6.0s overlap (> 3.0s)
    ]
    _mark_messy_overlaps(turns, overlap_threshold_s=3.0)
    assert turns[0].is_messy_overlap is True
    assert turns[1].is_messy_overlap is True

    # Under 3.0s overlap -> not messy
    turns_clean = [
        SpeakerTurn(start=10.0, end=20.0, speaker="SPEED"),
        SpeakerTurn(start=18.5, end=25.0, speaker="GUEST_A"),  # 1.5s overlap (< 3.0s)
    ]
    _mark_messy_overlaps(turns_clean, overlap_threshold_s=3.0)
    assert turns_clean[0].is_messy_overlap is False
    assert turns_clean[1].is_messy_overlap is False


def test_gallery_identification_and_rename(tmp_path):
    gallery_dir = str(tmp_path / "voices")
    os.makedirs(gallery_dir, exist_ok=True)

    speed_emb = np.random.randn(192).astype(np.float32)
    speed_emb = speed_emb / np.linalg.norm(speed_emb)
    np.save(os.path.join(gallery_dir, "SPEED.npy"), speed_emb)

    turns = [
        SpeakerTurn(start=0.0, end=10.0, speaker="raw_spk_0"),
        SpeakerTurn(start=12.0, end=15.0, speaker="raw_spk_1"),
    ]

    spk_embeddings = {
        "raw_spk_0": speed_emb,  # matches SPEED perfectly
        "raw_spk_1": np.random.randn(192).astype(np.float32),  # unknown -> GUEST_A
    }

    resolved = identify_speakers(turns, spk_embeddings, gallery_dir=gallery_dir)
    assert resolved["raw_spk_0"] == "SPEED"
    assert resolved["raw_spk_1"] == "VOICE_A"
    assert turns[0].speaker == "SPEED"
    assert turns[1].speaker == "VOICE_A"


def test_media_classifier_and_visual_hook():
    sr = 16000
    # Clean dry voc with loud voc rms, low background
    t = np.arange(int(2.0 * sr)) / sr
    voc = (0.5 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    no_voc = (0.01 * np.random.randn(len(t))).astype(np.float32)

    turn = SpeakerTurn(start=0.0, end=2.0, speaker="SPEED")
    classify_live_vs_media([turn], voc, no_voc, sr=sr)
    assert turn.live_media == "live"
    assert "clean close-mic" in turn.evidence

    # Visual hook override: game subtitle match -> media
    apply_visual_evidence_hook(turn, streamer_mouth_moving=False, game_subtitle_match=True, cutscene_detected=False)
    assert turn.live_media == "media"
    assert "game subtitle" in turn.evidence


def test_scene_deduplication():
    scenes = [
        Scene(start=10.0, end=40.0, summary="Scene 1", participants=["SPEED"]),
        Scene(start=20.0, end=45.0, summary="Scene 1 overlapping", participants=["GUEST_A"]),  # 20s overlap / 25s = 80%
        Scene(start=100.0, end=140.0, summary="Scene 2", participants=["SPEED"]),
    ]
    deduped = _dedupe_scenes(scenes, overlap_threshold=0.60)
    assert len(deduped) == 2
    assert deduped[0].end == 45.0
    assert set(deduped[0].participants) == {"SPEED", "GUEST_A"}
    assert deduped[1].summary == "Scene 2"
