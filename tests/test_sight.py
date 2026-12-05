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
