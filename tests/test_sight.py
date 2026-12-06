"""Unit tests for Milestone M2 Sight Engine (subtitle OCR, cutscenes, mouth fusion)."""
import numpy as np

from clipper.hearing.models import Scene, Utterance
from clipper.sight.cutscene import _is_letterboxed
from clipper.sight.fusion import annotate_scenes_with_sight, apply_sight_to_utterances
from clipper.sight.models import VisualFrame
from clipper.sight.ocr import match_subtitle_to_utterance


def test_subtitle_ocr_matching_handles_compact_text_and_short_guard():
    ocr = ["Thisisyourhouse", "Brianlets", "you stayherebut any", "maintenance isyourproblem."]
    ok, score, line = match_subtitle_to_utterance(
        ocr, "This is your house. Brian lets you stay here, but any maintenance is your problem."
    )
    assert ok is True
    assert score >= 0.70
    assert line

    # Single common word must NOT trigger false game-voice match
    ok_short, _, _ = match_subtitle_to_utterance(["Alright"], "Alright")
    assert ok_short is False


def test_visual_fusion_resolves_unsure_subtitles_and_cutscenes():
    utts = [
        # Game tutorial text mistakenly labeled SPEED by audio -> OCR flips to GAME_VOICE [media, sight]
        Utterance(start=1.0, end=4.0, speaker="SPEED", text="This is your house. Brian lets you stay here.", live_media="live", live_media_confidence="voice"),
        # Short UNSURE exclamation while Speed's facecam mouth moves -> SPEED [live, face]
        Utterance(start=10.0, end=11.0, speaker="UNSURE", text="Fuck it", live_media="unknown", live_media_confidence="none"),
        # Cutscene with quiet mouth -> GAME_VOICE [media, sight]
        Utterance(start=20.0, end=23.0, speaker="UNSURE", text="Stop right there", live_media="unknown", live_media_confidence="none"),
    ]
    vfs = [
        VisualFrame(t=2.5, facecam_present=True, mouth_moving=False, is_cutscene=False, scene_type="gameplay"),
        VisualFrame(t=10.5, facecam_present=True, mouth_motion=0.35, mouth_moving=True, is_cutscene=False, scene_type="gameplay"),
        VisualFrame(t=21.5, facecam_present=True, mouth_motion=0.08, mouth_moving=False, is_cutscene=True, scene_type="cutscene"),
    ]
    ocr_map = {
        0: ["Thisisyourhouse", "Brianlets youstayhere"],
    }

    stats = apply_sight_to_utterances(utts, vfs, ocr_by_utt=ocr_map, streamer_name="SPEED")
    assert stats["unsure_before"] == 2
    assert stats["unsure_after"] == 0
    assert stats["num_changed"] == 3

    assert utts[0].speaker == "GAME_VOICE"
    assert utts[0].live_media == "media"
    assert "[media, sight]" in utts[0].format_line()

    assert utts[1].speaker == "SPEED"
    assert utts[1].live_media == "live"
    assert "[live, face]" in utts[1].format_line()

    assert utts[2].speaker == "GAME_VOICE"
    assert utts[2].live_media == "media"


def test_scene_sight_annotation_and_letterbox_detection():
    # Synthetic letterboxed frame: dark black bars top & bottom, bright middle
    frame = np.zeros((120, 160), dtype=np.uint8)
    frame[20:100, :] = 110
    assert _is_letterboxed(frame) is True

    non_lb = np.full((120, 160), 90, dtype=np.uint8)
    assert _is_letterboxed(non_lb) is False

    sc = Scene(start=0.0, end=10.0, summary="Speed explores town", participants=["SPEED"])
    vfs = [
        VisualFrame(t=2.0, scene_type="gameplay", people_count=3, is_shot_cut=True),
        VisualFrame(t=5.0, scene_type="gameplay", people_count=2, is_shot_cut=False),
        VisualFrame(t=8.0, scene_type="gameplay", people_count=2, is_shot_cut=True),
    ]
    annotate_scenes_with_sight([sc], vfs)
    assert sc.scene_type == "gameplay"
    assert sc.people_count == 2
    assert sc.shot_cuts == 2
    assert "[gameplay, 2 ppl]" in sc.format_line()
    assert sc.to_dict()["scene_type"] == "gameplay"


def test_pick_streamer_cluster_uses_cluster_face_boxes_dict():
    from clipper.sight.faces import _pick_streamer_cluster

    dets = [(i, (70, 235, 30, 38), 0.92) for i in range(30)]
    dets.append((5, (400, 150, 25, 32), 0.80))
    box = _pick_streamer_cluster(dets, frame_w=854, frame_h=480, total_frames=40)
    assert box == (70, 235, 30, 38)


def test_facecam_mouth_never_overrides_subtitle_match():
    """Reproduces 109.0s: mouth is moving, yet game subtitles appeared across frames -> GAME_VOICE [media]."""
    utts = [
        Utterance(
            start=108.95, end=111.39, speaker="UNSURE",
            text="See you, Brian. Love you, Jason.",
            live_media="unknown", live_media_confidence="none",
        ),
    ]
    vfs = [
        VisualFrame(t=109.0, facecam_present=True, mouth_motion=0.33, mouth_moving=True),
        VisualFrame(t=110.5, facecam_present=True, mouth_motion=0.38, mouth_moving=True),
    ]
    ocr_map = {
        0: ["See you,Brian.", "Love you,Jason."],
    }

    stats = apply_sight_to_utterances(utts, vfs, ocr_by_utt=ocr_map, streamer_name="SPEED")
    assert len(utts) == 1
    assert utts[0].speaker == "GAME_VOICE"
    assert utts[0].live_media == "media"
    assert "[media, sight]" in utts[0].format_line()
    assert stats["by_reason"].get("subtitle_ocr") == 1
    assert "facecam_mouth" not in stats["by_reason"]


def test_partial_subtitle_match_splits_at_word_boundaries():
    """Reproduces 1165.2s: only subtitle-matched words become GAME_VOICE; unmatched speech keeps audio label."""
    words_meta = [
        {"s": 1165.17, "e": 1165.45, "w": "Just", "spk": "SPEED", "lm": "live", "lm_conf": "voice", "raw_lm": "live"},
        {"s": 1165.45, "e": 1165.70, "w": " take", "spk": "SPEED", "lm": "live", "lm_conf": "voice", "raw_lm": "live"},
        {"s": 1165.70, "e": 1165.85, "w": " the", "spk": "SPEED", "lm": "live", "lm_conf": "voice", "raw_lm": "live"},
        {"s": 1165.85, "e": 1166.20, "w": " acid", "spk": "SPEED", "lm": "live", "lm_conf": "voice", "raw_lm": "live"},
        {"s": 1166.30, "e": 1166.55, "w": " It's", "spk": "SPEED", "lm": "live", "lm_conf": "voice", "raw_lm": "live"},
        {"s": 1166.55, "e": 1166.75, "w": " in", "spk": "SPEED", "lm": "live", "lm_conf": "voice", "raw_lm": "live"},
        {"s": 1166.75, "e": 1166.90, "w": " the", "spk": "SPEED", "lm": "live", "lm_conf": "voice", "raw_lm": "live"},
        {"s": 1166.90, "e": 1167.20, "w": " back", "spk": "SPEED", "lm": "live", "lm_conf": "voice", "raw_lm": "live"},
        {"s": 1167.20, "e": 1167.50, "w": " room", "spk": "SPEED", "lm": "live", "lm_conf": "voice", "raw_lm": "live"},
        {"s": 1167.55, "e": 1167.75, "w": " The", "spk": "SPEED", "lm": "live", "lm_conf": "voice", "raw_lm": "live"},
        {"s": 1167.75, "e": 1168.05, "w": " code", "spk": "SPEED", "lm": "live", "lm_conf": "voice", "raw_lm": "live"},
        {"s": 1168.05, "e": 1168.25, "w": " is", "spk": "SPEED", "lm": "live", "lm_conf": "voice", "raw_lm": "live"},
        {"s": 1168.25, "e": 1168.90, "w": " 0420", "spk": "SPEED", "lm": "live", "lm_conf": "voice", "raw_lm": "live"},
        {"s": 1168.90, "e": 1169.30, "w": " Oh", "spk": "SPEED", "lm": "live", "lm_conf": "voice", "raw_lm": "live"},
    ]
    utts = [
        Utterance(
            start=1165.17, end=1169.30, speaker="SPEED",
            text="Just take the acid It's in the back room The code is 0420 Oh",
            live_media="live", live_media_confidence="voice", words=words_meta,
        ),
    ]
    vfs = [
        VisualFrame(t=1165.5, facecam_present=True, mouth_moving=True),
        VisualFrame(t=1167.5, facecam_present=True, mouth_moving=False),
    ]
    ocr_map = {
        0: ["It'sinthebackroom!Thecodeis0420..Ugh."],
    }

    stats = apply_sight_to_utterances(utts, vfs, ocr_by_utt=ocr_map, streamer_name="SPEED")
    assert len(utts) == 2
    assert utts[0].text == "Just take the acid"
    assert utts[0].speaker == "SPEED"
    assert utts[0].live_media == "live"
    assert abs(utts[0].start - 1165.17) < 0.05 and abs(utts[0].end - 1166.20) < 0.05

    assert "It's in the back room The code is 0420" in utts[1].text
    assert utts[1].speaker == "GAME_VOICE"
    assert utts[1].live_media == "media"
    assert stats["by_reason"].get("subtitle_ocr_split") == 1
