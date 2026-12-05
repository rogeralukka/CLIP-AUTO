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


def test_short_spans_assigned_to_neighbors_or_unsure():
    pytest.importorskip("torch")
    from clipper.hearing.diarization import assign_short_spans_to_neighbors
    clustered = [
        SpeakerTurn(10.0, 15.0, "S0"),
        SpeakerTurn(16.0, 20.0, "S0"),
        SpeakerTurn(21.0, 25.0, "S1"),
    ]
    shorts = [
        (15.2, 15.8),  # between S0 and S0 -> S0
        (20.2, 20.8),  # gap 0.2s < 0.5s to S0 and S1 -> S0 (closer/tie -> prev)
        (30.0, 30.8),  # gap 5.0s >= 0.5s -> UNSURE
    ]
    out = assign_short_spans_to_neighbors(clustered, shorts)
    by_start = {t.start: t.speaker for t in out}
    assert by_start[15.2] == "S0"
    assert by_start[20.2] == "S0"
    assert by_start[30.0] == "UNSURE"


def test_word_split_absorbs_tiny_pieces_and_clamps_long_words():
    pytest.importorskip("torch")
    from clipper.hearing.transcribe import _align_segment_words
    turns = [
        SpeakerTurn(0.0, 2.0, "VOICE_A"),
        SpeakerTurn(2.0, 2.3, "SPEED"),     # tiny 1-word dip inside segment
        SpeakerTurn(2.3, 5.0, "VOICE_A"),
    ]
    raw_words = [
        (0.1, 0.5, " Can"), (0.5, 1.0, " you"), (1.0, 1.8, " handle"),
        (2.05, 2.25, " this"),  # tiny piece (<1s and <3 words)
        (2.4, 3.0, " right"), (3.0, 4.0, " now"), (4.0, 4.8, " please?"),
    ]
    utts = _align_segment_words(raw_words, turns)
    assert len(utts) == 1
    assert utts[0].speaker == "VOICE_A"
    assert utts[0].text == "Can you handle this right now please?"

    # Word > 2.0s is clamped, and >2s internal gap splits cleanly
    glitched = [
        (10.0, 10.4, " Bro,"),
        (25.0, 25.4, " I'm"), (25.4, 25.7, " just"), (25.7, 45.0, " playing"),
    ]
    utts2 = _align_segment_words(glitched, [SpeakerTurn(9.0, 50.0, "SPEED")])
    assert len(utts2) == 2
    assert all((u.end - u.start) <= 12.0 for u in utts2)
    assert (utts2[1].end - utts2[1].start) <= 3.0


def test_emotion_hidden_on_short_utterances():
    u_short = U(0.0, 0.4, "SPEED", "you", emotion="angry", emotion_prob=0.95,
                loudness_vs_normal_db=6.0, pitch_vs_normal_st=4.0)
    u_long = U(1.0, 3.0, "SPEED", "what are you doing", emotion="angry", emotion_prob=0.95,
               loudness_vs_normal_db=6.0, pitch_vs_normal_st=4.0)
    calibrate_emotions([u_short, u_long], min_dur_s=1.0, min_words=3)
    assert u_short.emotion_confident is False
    assert u_long.emotion_confident is True


def test_voice_confidence_and_unknown_tag_formatting():
    u_speed = U(0.0, 2.0, "SPEED", "W chat", live_media="live",
                live_media_confidence="voice", raw_sound_live_media="live")
    u_other = U(3.0, 5.0, "VOICE_A", "Hey", live_media="unknown",
                live_media_confidence="none", raw_sound_live_media="media")
    assert "[live, voice]" in u_speed.format_line()
    assert "[live?]" not in u_speed.format_line()
    assert "[?]" in u_other.format_line()
    assert "media" not in u_other.format_line()
    assert u_other.to_dict()["raw_sound_live_media"] == "media"


def test_utterance_rescore_recovers_direct_and_neighbor_speed(tmp_path):
    from clipper.hearing.gallery import rescore_utterances_against_gallery

    rng = np.random.default_rng(11)
    speed = _unit(rng.standard_normal(192))
    gal = tmp_path / "voices"
    gal.mkdir()
    np.save(gal / "SPEED.npy", speed)

    class SegmentMapExtractor:
        def __init__(self, emb_by_tag):
            self.emb_by_tag = emb_by_tag

        def extract_embedding(self, wav):
            tag = int(round(float(wav[0]) * 10))
            return self.emb_by_tag[tag]

    sr = 16000
    y_voc = np.zeros(30 * sr, dtype=np.float32)
    # Place distinct markers at each utterance's start sample
    # 0: SPEED at 0-2s (not rescored)
    # 1: VOICE_A direct Speed at 10-12s (score ~0.55 >= 0.38)
    # 2: VOICE_A neighbor Speed at 13-14.5s (gap 1s <= 3s, score ~0.34 >= 0.30)
    # 3: VOICE_A genuine other at 16-18s (score ~0.05)
    # 4: UNSURE too short (< 0.8s) at 20-20.5s
    # 5: UNSURE direct Speed at 22-23.5s
    y_voc[10 * sr:12 * sr] = 0.1
    y_voc[13 * sr:int(14.5 * sr)] = 0.2
    y_voc[16 * sr:18 * sr] = 0.3
    y_voc[20 * sr:int(20.5 * sr)] = 0.4
    y_voc[22 * sr:int(23.5 * sr)] = 0.5

    embs = {
        1: _near(speed, 0.55, rng),
        2: _near(speed, 0.34, rng),
        3: _near(speed, 0.05, rng),
        4: speed,
        5: _near(speed, 0.50, rng),
    }
    utts = [
        U(0.0, 2.0, "SPEED", "Yo", live_media="live", live_media_confidence="voice"),
        U(10.0, 12.0, "VOICE_A", "No way", live_media="unknown", live_media_confidence="none"),
        U(13.0, 14.5, "VOICE_A", "Look at this", live_media="unknown", live_media_confidence="none"),
        U(16.0, 18.0, "VOICE_A", "NPC line", live_media="unknown", live_media_confidence="none"),
        U(20.0, 20.5, "UNSURE", "Hey", live_media="unknown", live_media_confidence="none"),
        U(22.0, 23.5, "UNSURE", "How do I lock it?", live_media="unknown", live_media_confidence="none"),
    ]
    stats = rescore_utterances_against_gallery(
        utts, y_voc, sr, SegmentMapExtractor(embs),
        target_name="SPEED", gallery_dir=str(gal),
    )
    assert utts[1].speaker == "SPEED" and utts[1].live_media_confidence == "voice"
    assert utts[2].speaker == "SPEED" and utts[2].live_media_confidence == "voice"
    assert utts[3].speaker == "VOICE_A"
    assert utts[4].speaker == "UNSURE"   # < 0.8s never rescored
    assert utts[5].speaker == "SPEED"
    assert stats["clusters"]["VOICE_A"]["ge_direct"] == 1
    assert stats["clusters"]["VOICE_A"]["scored"] == 3


def test_mid_sentence_joins_within_3s_and_adopts_unsure():
    utts = [
        U(0.0, 1.5, "SPEED", "So I did that now I", live_media="live", live_media_confidence="voice"),
        U(3.2, 4.2, "UNSURE", "gotta pick up a car", live_media="unknown", live_media_confidence="none"),
        U(5.5, 6.8, "SPEED", "Lucia will appreciate this.", live_media="live", live_media_confidence="voice"),
        U(7.2, 8.2, "UNSURE", "What?", live_media="unknown", live_media_confidence="none"),
    ]
    out = merge_sentences(utts, max_gap_s=3.0, join_unsure=True)
    assert len(out) == 2
    assert out[0].speaker == "SPEED"
    assert out[0].text == "So I did that now I gotta pick up a car Lucia will appreciate this."
    assert out[0].live_media == "live"
    assert out[1].speaker == "UNSURE"  # previous ended with '.', so stays separate

    # media vs live must still never cross even when join_unsure=True
    cross = merge_sentences([
        U(0.0, 1.0, "VOICE_B", "Wait for", live_media="media"),
        U(1.5, 2.5, "SPEED", "me bro", live_media="live"),
    ], max_gap_s=3.0, join_unsure=True)
    assert len(cross) == 2


def test_script_shows_energy_only_and_keeps_raw_emotion():
    u_hype = U(0.0, 2.0, "SPEED", "This is bad", emotion="happy", emotion_prob=0.92, emotion_confident=True)
    u_sad = U(3.0, 5.0, "SPEED", "Man I lost", emotion="sad", emotion_prob=0.88, emotion_confident=True)
    line_h = u_hype.format_line()
    line_s = u_sad.format_line()
    assert "(hyped)" in line_h
    assert "happy" not in line_h and "angry" not in line_h and "surprised" not in line_h
    assert u_hype.to_dict()["emotion"] == "happy"
    assert "(low)" in line_s
    assert "sad" not in line_s
    assert u_sad.to_dict()["emotion"] == "sad"


def test_rate_limiter_429_workers_drop_and_fallback_scene(monkeypatch):
    from clipper.llm_cascade import ProviderRateLimiter, _parse_retry_after
    from clipper.hearing import narrative as N

    limiter = ProviderRateLimiter()
    assert limiter.snapshot("groq")["max_workers"] == 2
    limiter.record_429("groq", retry_after_s=1.2)
    snap = limiter.snapshot("groq")
    assert snap["hit_429"] is True
    assert snap["max_workers"] == 1
    assert snap["cooldown_remaining_s"] > 0.0

    class FakeResp:
        headers = {"Retry-After": "7.5"}
    assert _parse_retry_after(FakeResp()) == 7.5

    # If all retries fail cleanly, narrative emits explicit fallback=True Scene instead of dropping
    monkeypatch.setattr(N, "call_llm_cascade", lambda **k: None)
    monkeypatch.setattr(N, "get_last_call_meta", lambda: {"retries": ["groq HTTP 429"]})
    monkeypatch.setattr(N.time, "sleep", lambda s: None)
    scenes = N.process_narrative_pass([U(1.0, 3.0, "SPEED", "Hello chat")], max_workers=2)
    assert len(scenes) == 1
    assert scenes[0].fallback is True
    assert scenes[0].to_dict().get("fallback") is True
    assert N.LAST_NARRATIVE_STATS["fallback_batches"] == 1


def test_whisper_repeat_loop_dropped_when_non_speech():
    pytest.importorskip("torch")
    from clipper.hearing.transcribe import _align_segment_words

    turns = [SpeakerTurn(0.0, 20.0, "SPEED")]
    # Fake "Beep x6" sits in 2.0-5.0s (no VAD speech), while real speech sits in 0.0-1.5s and 5.2-7.5s;
    # Real repeated "No x5" sits inside 10.0-13.0s VAD speech and must be preserved.
    speech_spans = [(0.0, 1.5), (5.2, 7.5), (10.0, 13.0)]
    raw_words_beep = [
        (0.1, 0.5, " iPhone"), (0.5, 0.9, " 6,"), (0.9, 1.3, " bro"),
        (2.1, 2.5, " Beep,"), (2.5, 2.9, " beep,"), (2.9, 3.3, " beep,"),
        (3.3, 3.7, " beep,"), (3.7, 4.1, " beep,"), (4.1, 4.5, " beep"),
        (5.3, 5.7, " Map"), (5.7, 6.2, " updated."),
    ]
    utts = _align_segment_words(raw_words_beep, turns, speech_spans=speech_spans)
    joined = " ".join(u.text for u in utts)
    assert "beep" not in joined.lower()
    assert "iPhone 6, bro" in joined
    assert "Map updated." in joined

    raw_words_real = [
        (10.1, 10.6, " No,"), (10.6, 11.1, " no,"), (11.1, 11.6, " no,"),
        (11.6, 12.1, " no,"), (12.1, 12.6, " no"),
    ]
    utts_real = _align_segment_words(raw_words_real, turns, speech_spans=speech_spans)
    assert len(utts_real) == 1
    assert utts_real[0].text.lower().count("no") == 5
