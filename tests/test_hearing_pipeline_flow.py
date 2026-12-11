"""Run the hearing pipeline end to end with every model stubbed, to check stage order and outputs."""
import json
import os

import numpy as np
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")

import clipper.hearing.pipeline as HP
from clipper.hearing.models import SpeakerTurn, Utterance


@pytest.fixture
def stubbed(tmp_path, monkeypatch):
    sr = 16000
    wav = tmp_path / "in.wav"
    sf.write(str(wav), (0.05 * np.random.default_rng(0).standard_normal(20 * sr)).astype(np.float32), sr)
    order = []

    def stems(path, out_dir):
        order.append("H1")
        os.makedirs(out_dir, exist_ok=True)
        return str(wav), str(wav)

    def classify(turns, *a, **k):
        order.append("H5")
        for t in turns:
            t.live_media = "media" if t.speaker == "S1" else "live"

    def ident(turns, embs, **k):
        order.append("H4")
        # H5 must already have labelled the turns
        assert any(t.live_media == "media" for t in turns)
        names = {"S0": "STREAMER", "S1": "GAME_VOICE_1"}
        for t in turns:
            t.speaker = names[t.speaker]
        return names

    class FakeECAPA:
        def extract_embedding(self, seg):
            return np.ones(192, dtype=np.float32)

    def transcribe(path, turns):
        order.append("H6")
        return [Utterance(0.0, 1.0, "STREAMER", "bro what are you"),
                Utterance(1.3, 2.0, "STREAMER", "doing?"),
                Utterance(5.0, 6.0, "GAME_VOICE_1", "Freeze.", live_media="media")]

    monkeypatch.setattr(HP, "separate_stems", stems)
    monkeypatch.setattr(HP, "get_speech_intervals", lambda p: [(0.0, 2.0), (5.0, 6.0)])
    monkeypatch.setattr(HP, "tag_audio_events", lambda p: [])
    monkeypatch.setattr(HP, "classify_music_moods", lambda p: [])
    monkeypatch.setattr(HP, "diarize_audio", lambda **k: (
        [SpeakerTurn(0.0, 2.0, "S0"), SpeakerTurn(5.0, 6.0, "S1")], "speechbrain"))
    monkeypatch.setattr(HP, "classify_live_vs_media", classify)
    monkeypatch.setattr(HP, "ECAPAEfficiencyExtractor", FakeECAPA)
    monkeypatch.setattr(HP, "identify_speakers", ident)
    monkeypatch.setattr(HP, "transcribe_and_align", transcribe)
    monkeypatch.setattr(HP, "extract_utterance_emotions", lambda p, u: order.append("H7"))
    monkeypatch.setattr(HP, "process_narrative_pass", lambda **k: [])
    return wav, tmp_path, order


def test_stage_order_and_sentence_merge(stubbed):
    wav, tmp, order = stubbed
    out = HP.run_hearing_pipeline(str(wav), output_dir=str(tmp / "o"), mode="heavy")
    assert order == ["H1", "H5", "H4", "H6", "H7"]
    assert out["num_whisper_pieces"] == 3 and out["num_utterances"] == 2
    lines = [json.loads(l) for l in open(out["jsonl_path"])]
    texts = [l["text"] for l in lines if l["type"] == "utterance"]
    assert "bro what are you doing?" in texts
    # every measured stage reports peak numbers (None when there is no GPU), never a fake 0
    for name, v in out["stage_vram"].items():
        assert v.get("skipped") or "gpu_peak_mb" in v


def test_light_mode_skips_stems_and_emotion(stubbed):
    wav, tmp, order = stubbed
    out = HP.run_hearing_pipeline(str(wav), output_dir=str(tmp / "o2"), mode="light")
    assert "H1" not in order and "H7" not in order
    assert out["stage_vram"]["H1: Demucs Stems"] == {"skipped": True}


def test_same_audio_is_deterministic_across_two_runs(stubbed):
    wav, tmp, _ = stubbed
    r1 = HP.run_hearing_pipeline(str(wav), output_dir=str(tmp / "run1"), mode="heavy")
    r2 = HP.run_hearing_pipeline(str(wav), output_dir=str(tmp / "run2"), mode="heavy")
    assert r1["num_utterances"] == r2["num_utterances"]
    u1 = [json.loads(l) for l in open(r1["jsonl_path"]) if json.loads(l).get("type") == "utterance"]
    u2 = [json.loads(l) for l in open(r2["jsonl_path"]) if json.loads(l).get("type") == "utterance"]
    assert u1 == u2
