"""Hearing engine fixes: voice ID, game vs live, emotion bias, chopped sentences."""
import os

import numpy as np
import pytest

from clipper.hearing.models import SpeakerTurn, Utterance
from clipper.hearing.postprocess import (
    calibrate_emotions, merge_sentences, normalise_emotion_label,
)
from clipper.hearing.gallery import identify_speakers, match_gallery


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def _near(base, noise, rng):
    """An embedding with a chosen cosine to `base` (roughly)."""
    other = rng.standard_normal(base.shape).astype(np.float32)
    other -= other.dot(base) * base
    other = _unit(other)
    return _unit(noise * base + np.sqrt(max(0.0, 1 - noise ** 2)) * other)


# ---------------- sentences ----------------

def U(s, e, spk, text, **k):
    return Utterance(start=s, end=e, speaker=spk, text=text, **k)


def test_chopped_sentence_is_joined():
    out = merge_sentences([
        U(0.0, 1.5, "SPEED", "bro what are you"),
        U(1.8, 2.6, "SPEED", "doing right now?"),
    ])
    assert len(out) == 1
    assert out[0].text == "bro what are you doing right now?"
    assert (out[0].start, out[0].end) == (0.0, 2.6)


def test_finished_sentence_other_speaker_or_long_gap_stay_apart():
    out = merge_sentences([
        U(0.0, 1.0, "SPEED", "Let's go."),         # finished sentence
        U(1.2, 2.0, "SPEED", "Chat look"),
        U(2.3, 3.0, "GUEST_A", "no way"),          # other speaker
        U(5.0, 6.0, "GUEST_A", "that is crazy"),   # 2 s gap
    ])
    assert [u.text for u in out] == ["Let's go.", "Chat look", "no way", "that is crazy"]


def test_merge_never_crosses_live_and_game_voice():
    out = merge_sentences([
        U(0.0, 1.0, "X", "you have", live_media="media"),
        U(1.1, 2.0, "X", "been warned", live_media="live"),
    ])
    assert len(out) == 2


# ---------------- emotion ----------------

def test_emotion_label_normalised():
    assert normalise_emotion_label("生气/angry") == "angry"
    assert normalise_emotion_label("Happy") == "happy"


def _loud_streamer():
    # a streamer the model calls "angry" all the time, at normal volume
    utts = [U(i, i + 1, "SPEED", "x", emotion="angry", emotion_prob=0.6,
              loudness_vs_normal_db=0.0, pitch_vs_normal_st=0.0) for i in range(8)]
    # one line that really is different: higher score and much louder
    utts.append(U(20, 21, "SPEED", "WHAT", emotion="angry", emotion_prob=0.95,
                  loudness_vs_normal_db=7.0, pitch_vs_normal_st=4.0))
    return utts


def test_habitual_emotion_is_not_shown_but_real_spike_is():
    utts = _loud_streamer()
    calibrate_emotions(utts)
    assert not any(u.emotion_confident for u in utts[:8])
    assert utts[-1].emotion_confident
    # the raw guess is kept, only hidden
    assert all(u.emotion == "angry" for u in utts)


def test_emotion_needs_the_voice_to_agree():
    utts = [U(0, 1, "GUEST_A", "ok", emotion="surprised", emotion_prob=0.9,
              loudness_vs_normal_db=0.5, pitch_vs_normal_st=0.2)]
    calibrate_emotions(utts)
    assert utts[0].emotion_confident is False
    line = utts[0].format_line()
    assert "surprised" not in line


def test_sad_needs_a_quieter_or_lower_voice():
    utts = [U(0, 1, "GUEST_A", "it's over", emotion="sad", emotion_prob=0.8,
              loudness_vs_normal_db=-5.0, pitch_vs_normal_st=None)]
    calibrate_emotions(utts)
    assert utts[0].emotion_confident


def test_unsupported_high_arousal_emotions_are_not_confident():
    # 4 lines from M1 review that must NOT be shown
    utts = [
        # "happy 1.00, quieter than usual" (00:45:28)
        U(0, 1, "SPEED", "This is bad Nah I'm done", emotion="happy", emotion_prob=1.0,
          loudness_vs_normal_db=-3.5, pitch_vs_normal_st=0.0),
        # "happy 0.97, quieter, lower pitch" (00:24:33)
        U(2, 3, "SPEED", "So I did that now I got Pick up another gun", emotion="happy", emotion_prob=0.97,
          loudness_vs_normal_db=-3.2, pitch_vs_normal_st=-2.5),
        # "angry 0.99, quieter" (00:45:07)
        U(4, 5, "SPEED", "Just watch Watch me", emotion="angry", emotion_prob=0.99,
          loudness_vs_normal_db=-3.0, pitch_vs_normal_st=0.0),
        # "happy 0.88, lower pitch" on "Hello" (00:29:23)
        U(6, 7, "SPEED", "Hello", emotion="happy", emotion_prob=0.88,
          loudness_vs_normal_db=0.0, pitch_vs_normal_st=-2.2),
    ]
    calibrate_emotions(utts)
    for u in utts:
        assert u.emotion_confident is False
        line = u.format_line()
        assert u.emotion not in line
        # raw guess stays in the JSON (emotion_confident=false)
        d = u.to_dict()
        assert d["emotion"] in ("happy", "angry")
        assert d["emotion_confident"] is False


# ---------------- voice ID ----------------

def test_one_person_split_into_two_clusters_gets_one_name(tmp_path):
    rng = np.random.default_rng(0)
    speed = _unit(rng.standard_normal(192))
    gal = tmp_path / "voices"
    gal.mkdir()
    np.save(gal / "SPEED.npy", speed)
    turns = [SpeakerTurn(0, 30, "S0"), SpeakerTurn(31, 40, "S1"), SpeakerTurn(41, 45, "S2")]
    embs = {"S0": _near(speed, 0.6, rng), "S1": _near(speed, 0.55, rng),
            "S2": _unit(rng.standard_normal(192))}
    got = identify_speakers(turns, embs, gallery_dir=str(gal))
    assert got["S0"] == "SPEED" and got["S1"] == "SPEED"
    assert got["S2"] == "VOICE_A"


def test_match_needs_a_clear_lead_over_second_voice():
    rng = np.random.default_rng(1)
    a = _unit(rng.standard_normal(192))
    b = _near(a, 0.95, rng)  # two near-identical enrolled voices
    probe = _near(a, 0.7, rng)
    name, _ = match_gallery(probe, {"A": a, "B": b}, threshold=0.45, margin=0.08)
    assert name is None


def test_no_auto_enroll_unless_streamer_given(tmp_path):
    rng = np.random.default_rng(2)
    gal = tmp_path / "voices"
    turns = [SpeakerTurn(0, 60, "S0")]
    embs = {"S0": _unit(rng.standard_normal(192))}
    got = identify_speakers(turns, embs, gallery_dir=str(gal))
    assert got["S0"] == "STREAMER"
    assert not os.path.exists(gal / "SPEED.npy")

    turns = [SpeakerTurn(0, 60, "S0")]
    got = identify_speakers(turns, embs, default_streamer="KAI", auto_enroll=True, gallery_dir=str(gal))
    assert got["S0"] == "KAI"
    assert os.path.exists(gal / "KAI.npy")


def test_game_voice_named_from_live_media_label(tmp_path):
    rng = np.random.default_rng(3)
    turns = [SpeakerTurn(0, 60, "S0", live_media="live"),
             SpeakerTurn(61, 70, "S1", live_media="media"),
             SpeakerTurn(71, 75, "S1", live_media="media")]
    embs = {"S0": _unit(rng.standard_normal(192)), "S1": _unit(rng.standard_normal(192))}
    got = identify_speakers(turns, embs, gallery_dir=str(tmp_path / "v"))
    assert got["S1"] == "GAME_VOICE_1"


# ---------------- diarization / live-vs-media (need torch for the module import) ----------------

def test_tiny_clusters_fold_into_nearest_big_one():
    pytest.importorskip("torch")
    from clipper.hearing.diarization import merge_tiny_clusters
    rng = np.random.default_rng(4)
    a = _unit(rng.standard_normal(192))
    npc = _unit(rng.standard_normal(192))
    X = np.stack([a, a, _near(a, 0.6, rng), npc])
    labels = [0, 0, 1, 2]
    durs = [20.0, 20.0, 3.0, 4.0]
    out = merge_tiny_clusters(X, labels, durs)
    assert out[2] == 0      # small piece of the same voice joins it
    assert out[3] == 2      # a different short voice stays apart


def test_light_mode_does_not_guess_live_or_media():
    pytest.importorskip("torch")
    from clipper.hearing.media_classifier import classify_live_vs_media
    sr = 16000
    y = (0.1 * np.random.default_rng(5).standard_normal(2 * sr)).astype(np.float32)
    t = SpeakerTurn(0, 2, "S0")
    classify_live_vs_media([t], y, y, sr=sr, stems_available=False)
    assert t.live_media == "live" and t.live_media_confidence == "none"


def test_sound_only_decision_is_low_confidence():
    pytest.importorskip("torch")
    from clipper.hearing.media_classifier import classify_live_vs_media
    sr = 16000
    tt = np.arange(2 * sr) / sr
    voc = (0.5 * np.sin(2 * np.pi * 200 * tt)).astype(np.float32)
    bg = (0.01 * np.random.default_rng(6).standard_normal(len(tt))).astype(np.float32)
    t = SpeakerTurn(0, 2, "S0")
    classify_live_vs_media([t], voc, bg, sr=sr)
    assert t.live_media_confidence == "low"
    assert "[live?]" in Utterance(0, 1, "S0", "hi", live_media="live",
                                  live_media_confidence="low").format_line()


def test_other_streamers_main_voice_is_streamer_not_guest(tmp_path):
    """SPEED is enrolled, but this is someone else's stream: their voice is STREAMER."""
    rng = np.random.default_rng(7)
    gal = tmp_path / "voices"
    gal.mkdir()
    np.save(gal / "SPEED.npy", _unit(rng.standard_normal(192)))
    turns = [SpeakerTurn(0, 60, "S0"), SpeakerTurn(61, 70, "S1")]
    embs = {"S0": _unit(rng.standard_normal(192)), "S1": _unit(rng.standard_normal(192))}
    got = identify_speakers(turns, embs, gallery_dir=str(gal))
    assert got == {"S0": "STREAMER", "S1": "VOICE_A"}
