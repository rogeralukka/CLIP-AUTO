"""S5 Visual-Audio Evidence Fusion.

Resolves ambiguous audio labels using 2-fps visual evidence:
1. Game subtitle on screen matching utterance words -> game voice (`media`, relabels SPEED/UNSURE -> GAME_VOICE)
2. Cutscene (letterbox / HUD hidden) & facecam mouth quiet -> game cutscene (`media`)
3. Streamer facecam mouth/face movement on unresolved UNSURE lines -> SPEED (`live`)
4. Scene metadata: gameplay vs cutscene vs irl + median/max people_count + shot_cuts
"""
from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np

from clipper.hearing.models import Scene, Utterance
from .models import SightChange, VisualFrame
from .ocr import match_subtitle_to_utterance

logger = logging.getLogger("clipper.sight.fusion")


def _frames_in_window(
    visual_frames: List[VisualFrame],
    start_s: float,
    end_s: float,
    pad_s: float = 0.25,
) -> List[VisualFrame]:
    lo = start_s - pad_s
    hi = end_s + pad_s
    return [vf for vf in visual_frames if lo <= vf.t <= hi]


def apply_sight_to_utterances(
    utterances: List[Utterance],
    visual_frames: List[VisualFrame],
    ocr_by_utt: Optional[Dict[int, List[str]]] = None,
    streamer_name: str = "SPEED",
) -> Dict[str, Any]:
    """Mutate utterances in place using M2 visual signals and return audit metrics."""
    ocr_map = ocr_by_utt or {}
    unsure_before = sum(1 for u in utterances if u.speaker == "UNSURE")
    changes: List[SightChange] = []

    for ui, u in enumerate(utterances):
        sub_vf = _frames_in_window(visual_frames, u.start, u.end, pad_s=0.25)
        if not sub_vf:
            continue

        mouth_moving = any(vf.mouth_moving for vf in sub_vf)
        peak_mouth = max((vf.mouth_motion for vf in sub_vf), default=0.0)
        is_cutscene = sum(1 for vf in sub_vf if vf.is_cutscene) > (len(sub_vf) * 0.5)
        ocr_lines = ocr_map.get(ui, [])
        sub_matched, sub_score, sub_txt = match_subtitle_to_utterance(ocr_lines, u.text)

        old_spk = u.speaker
        old_lm = u.live_media
        old_conf = u.live_media_confidence

        if sub_matched:
            u.live_media = "media"
            u.live_media_confidence = "sight"
            u.sight_evidence = f"subtitle_ocr ({sub_score:.2f}): {sub_txt}"
            if u.speaker in (streamer_name, "UNSURE"):
                u.speaker = "GAME_VOICE"
            if (u.speaker, u.live_media, u.live_media_confidence) != (old_spk, old_lm, old_conf):
                changes.append(SightChange(
                    start=u.start, end=u.end, text=u.text,
                    old_speaker=old_spk, old_live_media=old_lm,
                    new_speaker=u.speaker, new_live_media=u.live_media,
                    reason="subtitle_ocr", sight_detail=f"OCR matched ({sub_score:.2f}): {sub_txt!r}",
                ))
        elif is_cutscene and not mouth_moving and (
            u.speaker == "UNSURE" or u.speaker.startswith("VOICE_") or u.speaker.startswith("GAME_VOICE")
        ):
            u.live_media = "media"
            u.live_media_confidence = "sight"
            u.sight_evidence = "cutscene (HUD hidden / letterbox, facecam quiet)"
            if u.speaker == "UNSURE":
                u.speaker = "GAME_VOICE"
            if (u.speaker, u.live_media, u.live_media_confidence) != (old_spk, old_lm, old_conf):
                changes.append(SightChange(
                    start=u.start, end=u.end, text=u.text,
                    old_speaker=old_spk, old_live_media=old_lm,
                    new_speaker=u.speaker, new_live_media=u.live_media,
                    reason="cutscene", sight_detail="cutscene (HUD hidden/letterbox) & facecam mouth quiet",
                ))
        elif mouth_moving and u.speaker == "UNSURE":
            u.speaker = streamer_name
            u.live_media = "live"
            u.live_media_confidence = "sight"
            u.sight_evidence = f"facecam_mouth (motion={peak_mouth:.2f})"
            changes.append(SightChange(
                start=u.start, end=u.end, text=u.text,
                old_speaker=old_spk, old_live_media=old_lm,
                new_speaker=u.speaker, new_live_media=u.live_media,
                reason="facecam_mouth", sight_detail=f"streamer facecam mouth motion={peak_mouth:.2f}",
            ))

    unsure_after = sum(1 for u in utterances if u.speaker == "UNSURE")
    logger.info(
        f"S5 Visual Fusion: {len(changes)} lines settled by sight "
        f"(UNSURE: {unsure_before} -> {unsure_after})."
    )
    return {
        "unsure_before": unsure_before,
        "unsure_after": unsure_after,
        "num_changed": len(changes),
        "by_reason": dict(Counter(c.reason for c in changes)),
        "changes": [c.to_dict() for c in changes],
    }


def annotate_scenes_with_sight(
    scenes: List[Scene],
    visual_frames: List[VisualFrame],
) -> None:
    """Attach scene_type (gameplay/cutscene/irl), people_count, and shot_cuts to H8 scenes."""
    if not scenes or not visual_frames:
        return
    for sc in scenes:
        sub_vf = _frames_in_window(visual_frames, sc.start, sc.end, pad_s=0.0)
        if not sub_vf:
            continue
        type_counts = Counter(vf.scene_type for vf in sub_vf)
        sc.scene_type = type_counts.most_common(1)[0][0]
        sc.people_count = int(round(float(np.median([vf.people_count for vf in sub_vf]))))
        sc.shot_cuts = sum(1 for vf in sub_vf if vf.is_shot_cut)
