"""Unit tests for Milestone M3 Script-Based Moments Engine."""
import json

from clipper.moments import (
    Moment,
    judge_script_moments,
    load_script_timeline,
    run_moments_pipeline,
    snap_piece_to_edges,
)
from clipper.moments.render import build_relative_caption_words
from clipper.moments.script_loader import format_script_window


def _write_sample_script(path):
    rows = [
        {"type": "scene", "start": 10.0, "end": 55.0, "scene_type": "gameplay", "people_count": 2,
         "summary": "Speed mocks a begging NPC and gets his food stolen.", "mood": "funny"},
        {"type": "utterance", "start": 12.0, "end": 16.0, "speaker": "SPEED", "live_media": "live",
         "live_media_confidence": "voice", "text": "Bro, this beggar NPC asking me for fries.", "role": "setup",
         "emotion": "neutral", "emotion_confident": False},
        {"type": "utterance", "start": 18.0, "end": 22.0, "speaker": "VOICE_A", "live_media": "media",
         "live_media_confidence": "sight", "text": "Give me them fries, boy!", "role": "setup",
         "sight_evidence": "subtitle_ocr (0.98): Give me them fries,boy!"},
        {"type": "utterance", "start": 40.0, "end": 44.5, "speaker": "SPEED", "live_media": "live",
         "live_media_confidence": "face", "text": "Bro he really stole my food and ran!", "role": "reaction",
         "emotion": "surprised", "emotion_confident": True, "prosody_summary": "louder than usual"},
        {"type": "event", "start": 41.0, "end": 43.0, "event": "Laughter", "prob": 0.85},
        {"type": "scene", "start": 100.0, "end": 160.0, "scene_type": "gameplay", "people_count": 1,
         "summary": "Speed quietly drives down a highway.", "mood": "calm"},
        {"type": "utterance", "start": 120.0, "end": 123.0, "speaker": "SPEED", "live_media": "live",
         "live_media_confidence": "voice", "text": "Alright, driving over there now.", "role": "filler"},
    ]
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def test_script_window_and_edge_snapping(tmp_path):
    p = _write_sample_script(tmp_path / "hearing.jsonl")
    tl = load_script_timeline(str(p))
    assert len(tl.utterances) == 4
    assert len(tl.scenes) == 2

    txt = format_script_window(tl.utterances, tl.scenes, tl.events, 0.0, 60.0)
    assert "SCENE [10.0-55.0] (gameplay, 2 ppl):" in txt
    assert "[SCREEN: subtitle_ocr" in txt
    assert "[AUDIO EVENT 41.0s] Laughter" in txt

    # Proposing mid-utterance timestamps snaps cleanly onto utterance boundaries + beat
    s_snap, e_snap = snap_piece_to_edges(13.5, 42.0, tl.utterances, tl.scenes)
    assert s_snap <= 12.0
    assert e_snap >= 44.5


def test_judge_keeps_concrete_multi_piece_flags_and_confidence_ordering(tmp_path, monkeypatch):
    p = _write_sample_script(tmp_path / "hearing.jsonl")
    tl = load_script_timeline(str(p))
    # Add a long 210s scene + a 3-piece callback later in timeline
    tl.utterances.append({"type": "utterance", "start": 200.0, "end": 410.0, "speaker": "SPEED",
                          "live_media": "live", "text": "Huge long boss standoff with cops around the mall."})

    canned = json.dumps({
        "moments": [
            {
                "keep": True,
                "event": "Speed gets his fries stolen by a beggar NPC who sprints away.",
                "type": "funny",
                "pieces": [[12.5, 21.5], [40.2, 44.0]],
                "why": "Clear setup teasing the beggar plus immediate payoff reaction.",
                "support_lines": [12.0, 40.0],
                "confidence": 0.91,
            },
            {
                "keep": True,
                "event": "Speed survives a three-minute cop standoff outside the mall.",
                "type": "conflict",
                "pieces": [[200.0, 410.0]],
                "why": "Long tense sequence.",
                "support_lines": [200.0],
                "confidence": 0.62,
            },
            {
                "keep": False,
                "event": "Speed drives silently.",
                "type": "funny",
                "pieces": [[120.0, 123.0]],
                "why": "Filler",
                "confidence": 0.10,
            },
        ]
    })

    monkeypatch.setattr("clipper.moments.judge.call_llm_cascade", lambda *a, **kw: canned)
    moments = judge_script_moments(tl)

    # Kept ordered by confidence (0.91 before 0.62), no cutoff applied to 0.62, dropped keep=False
    assert len(moments) == 2
    assert moments[0].confidence == 0.91
    assert "multi_piece_join" in moments[0].flags
    assert len(moments[0].pieces) == 2
    assert moments[0].hook_title.startswith("Speed gets his fries stolen")

    assert moments[1].confidence == 0.62
    assert "longer than Shorts limit" in moments[1].flags
    assert moments[1].total_length <= 360.0

    # Relative caption word builder offsets second piece accurately
    words = build_relative_caption_words(moments[0], tl.utterances)
    assert any(w[2] == "ran!" for w in words)


def test_run_moments_pipeline_writes_outputs_and_renders_with_event_hook(tmp_path, monkeypatch):
    p = _write_sample_script(tmp_path / "hearing.jsonl")
    vid = tmp_path / "dummy.mp4"
    vid.write_bytes(b"00")

    canned = json.dumps({
        "moments": [{
            "keep": True,
            "event": "Speed gets robbed by a beggar NPC.",
            "type": "funny",
            "pieces": [[12.0, 44.5]],
            "why": "Funny prank setup and payoff.",
            "support_lines": [12.0, 40.0],
            "confidence": 0.85,
        }]
    })
    monkeypatch.setattr("clipper.moments.judge.call_llm_cascade", lambda *a, **kw: canned)

    captured_hooks = []
    monkeypatch.setattr("clipper.moments.render.cut_rough_clip", lambda src, s, e, out, **kw: (open(out, "wb").write(b"x"), out)[1])
    monkeypatch.setattr("clipper.moments.render.make_ass", lambda words, output_path, hook_title=None, **kw: (captured_hooks.append(hook_title), open(output_path, "w").write("ass"), output_path)[2])
    monkeypatch.setattr("clipper.moments.render.render_vertical_clip", lambda rough_clip_path, ass_path, output_path, **kw: (open(output_path, "wb").write(b"mp4"), output_path)[1])

    res = run_moments_pipeline(str(p), output_dir=str(tmp_path / "out"), video_path=str(vid), render=True)
    assert res["num_moments"] == 1
    assert (tmp_path / "out" / "moments.jsonl").is_file()
    assert (tmp_path / "out" / "moments.json").is_file()
    assert (tmp_path / "out" / "moments.txt").is_file()
    assert captured_hooks == ["Speed gets robbed by a beggar NPC"]


def test_make_hook_title_never_leaves_dangling_tail():
    from clipper.moments.judge import _make_hook_title

    h1 = _make_hook_title("Speed tries to flirt with an NPC's girlfriend during a mission and discovers she is loyal.")
    assert not h1.endswith(("during", "a", "and", "to", "in", "of"))
    assert "flirt" in h1

    h2 = _make_hook_title("Long sentence about something chaotic.", raw_hook="Speed gets ambushed at the crash")
    assert h2 == "Speed gets ambushed at the crash"
