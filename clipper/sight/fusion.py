"""S5 Visual-Audio Evidence Fusion.

Resolves ambiguous audio labels using 2-fps visual evidence with strict priority:
1. Game subtitle OCR matching utterance words -> game voice (`media`, relabels SPEED/UNSURE -> GAME_VOICE).
   Partial subtitle matches split the utterance cleanly at word boundaries so only matched words become GAME_VOICE.
   Facecam mouth MUST NEVER override any subtitle match.
2. Cutscene (letterbox / HUD hidden) & facecam mouth quiet -> game cutscene (`media`)
3. Streamer facecam mouth movement ONLY on unresolved UNSURE segments with no subtitle match -> streamer (`live`)
4. Scene metadata: gameplay vs cutscene vs irl + median people_count + shot_cuts
"""
from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from clipper.hearing.models import Scene, Utterance
from .models import SightChange, VisualFrame
from .ocr import _compact_norm, find_subtitle_word_spans, tokenize_utterance_words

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


def _clone_sub_utterance(
    parent: Utterance,
    sub_tokens: List[Dict[str, Any]],
    *,
    force_speaker: Optional[str] = None,
    force_live_media: Optional[str] = None,
    force_live_conf: Optional[str] = None,
    sight_evidence: Optional[str] = None,
) -> Utterance:
    """Create a child Utterance from a contiguous slice of word tokens."""
    txt = "".join(t["w"] for t in sub_tokens).strip()
    s_t = float(sub_tokens[0]["s"])
    e_t = max(s_t, float(sub_tokens[-1]["e"]))
    spk_counts = Counter(t["spk"] for t in sub_tokens)
    dom_spk = spk_counts.most_common(1)[0][0] if spk_counts else parent.speaker
    first_lm = sub_tokens[0].get("lm", parent.live_media)
    first_lmc = sub_tokens[0].get("lm_conf", parent.live_media_confidence)
    first_raw = sub_tokens[0].get("raw_lm", parent.raw_sound_live_media)

    n_words = len([t for t in sub_tokens if t["w"].strip()])
    emo_ok = bool(parent.emotion_confident and (e_t - s_t) >= 1.0 and n_words >= 3)

    return Utterance(
        start=round(s_t, 3),
        end=round(e_t, 3),
        speaker=force_speaker if force_speaker is not None else dom_spk,
        text=txt,
        live_media=force_live_media if force_live_media is not None else first_lm,
        role=parent.role,
        emotion=parent.emotion,
        emotion_prob=parent.emotion_prob,
        pitch_hz=parent.pitch_hz,
        pitch_vs_normal_st=parent.pitch_vs_normal_st,
        loudness_db=parent.loudness_db,
        loudness_vs_normal_db=parent.loudness_vs_normal_db,
        prosody_summary=parent.prosody_summary,
        language=parent.language,
        music_context=parent.music_context,
        live_media_confidence=force_live_conf if force_live_conf is not None else first_lmc,
        raw_sound_live_media=first_raw,
        sight_evidence=sight_evidence,
        emotion_confident=emo_ok,
        words=list(sub_tokens),
    )


def _apply_non_subtitle_rules(
    u: Utterance,
    visual_frames: List[VisualFrame],
    streamer_name: str,
    changes: List[SightChange],
) -> None:
    """Apply Priority 2 (cutscene) and Priority 3 (facecam mouth) ONLY when no subtitle matched."""
    if u.sight_evidence and str(u.sight_evidence).startswith("subtitle_ocr"):
        return
    sub_vf = _frames_in_window(visual_frames, u.start, u.end, pad_s=0.25)
    if not sub_vf:
        return

    mouth_moving = any(vf.mouth_moving for vf in sub_vf)
    peak_mouth = max((vf.mouth_motion for vf in sub_vf), default=0.0)
    cam_present_cnt = sum(1 for vf in sub_vf if vf.facecam_present)
    cam_visible = cam_present_cnt >= max(1, int(np.ceil(len(sub_vf) * 0.5)))
    is_cutscene = sum(1 for vf in sub_vf if vf.is_cutscene) > (len(sub_vf) * 0.5)
    ecapa_sc = getattr(u, "ecapa_score", None)
    music_p = float(getattr(u, "music_prob", 0.0) or 0.0)

    old_spk = u.speaker
    old_lm = u.live_media
    old_conf = u.live_media_confidence

    # Already classified SONG / RADIO: upgrade confidence when facecam mouth is clearly still
    if u.speaker in ("SONG", "RADIO") and cam_visible and not mouth_moving:
        u.live_media = "media"
        u.live_media_confidence = "sight"
        u.sight_evidence = f"facecam_quiet+{u.speaker.lower()} (mot={peak_mouth:.2f})"
        changes.append(SightChange(
            start=u.start, end=u.end, text=u.text,
            old_speaker=old_spk, old_live_media=old_lm,
            new_speaker=u.speaker, new_live_media=u.live_media,
            reason="facecam_quiet_media", sight_detail=u.sight_evidence,
        ))
        return

    # Negative facecam evidence against SPEED when facecam IS visible, mouth NOT moving,
    # and voice identity is weak/absent.
    if u.speaker == streamer_name and cam_visible and not mouth_moving:
        if music_p >= 0.45 and (ecapa_sc is None or ecapa_sc < 0.42):
            u.speaker = "SONG"
            u.live_media = "media"
            u.live_media_confidence = "sight"
            u.sight_evidence = f"facecam_quiet+music (mot={peak_mouth:.2f}, music={music_p:.2f})"
            changes.append(SightChange(
                start=u.start, end=u.end, text=u.text,
                old_speaker=old_spk, old_live_media=old_lm,
                new_speaker=u.speaker, new_live_media=u.live_media,
                reason="facecam_quiet_song", sight_detail=u.sight_evidence,
            ))
            return
        if ecapa_sc is not None and ecapa_sc < 0.28:
            u.speaker = "GAME_VOICE" if is_cutscene else "UNSURE"
            u.live_media = "media" if is_cutscene else "unknown"
            u.live_media_confidence = "sight"
            u.sight_evidence = f"facecam_quiet (mot={peak_mouth:.2f}, ecapa={ecapa_sc:.2f})"
            changes.append(SightChange(
                start=u.start, end=u.end, text=u.text,
                old_speaker=old_spk, old_live_media=old_lm,
                new_speaker=u.speaker, new_live_media=u.live_media,
                reason="facecam_quiet", sight_detail=u.sight_evidence,
            ))
            return

    if is_cutscene and not mouth_moving and (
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
        # Guard against short NPC lines coinciding with a single silent smirk frame
        if ecapa_sc is not None and ecapa_sc < 0.15:
            return
        if music_p >= 0.65 and (ecapa_sc is None or ecapa_sc < 0.30):
            return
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


def apply_sight_to_utterances(
    utterances: List[Utterance],
    visual_frames: List[VisualFrame],
    ocr_by_utt: Optional[Dict[int, List[str]]] = None,
    streamer_name: str = "SPEED",
) -> Dict[str, Any]:
    """Mutate `utterances` in place (including partial subtitle splits) and return audit metrics."""
    ocr_map = ocr_by_utt or {}
    unsure_before = sum(1 for u in utterances if u.speaker == "UNSURE")
    changes: List[SightChange] = []
    out_utterances: List[Utterance] = []

    for ui, u in enumerate(utterances):
        ocr_lines = ocr_map.get(ui, [])
        tokens = tokenize_utterance_words(u)
        sub_spans = find_subtitle_word_spans(ocr_lines, tokens) if (ocr_lines and tokens) else []

        if not sub_spans:
            _apply_non_subtitle_rules(u, visual_frames, streamer_name, changes)
            out_utterances.append(u)
            continue

        # Check how many unmatched tokens remain outside all matched subtitle word spans
        matched_mask = [False] * len(tokens)
        for w0, w1, _, _ in sub_spans:
            for k in range(w0, min(w1 + 1, len(tokens))):
                matched_mask[k] = True

        unmatched_tokens = [tok for k, tok in enumerate(tokens) if not matched_mask[k]]
        unmatched_nonempty = [tok for tok in unmatched_tokens if _compact_norm(tok["w"])]
        unmatched_chars = sum(len(_compact_norm(tok["w"])) for tok in unmatched_nonempty)

        if len(unmatched_nonempty) < 2 or unmatched_chars < 8:
            # Full utterance match (facecam mouth NEVER overrides a subtitle match)
            best_sc = max(sp[2] for sp in sub_spans)
            best_txt = max(sub_spans, key=lambda x: x[1] - x[0])[3]
            old_spk, old_lm, old_conf = u.speaker, u.live_media, u.live_media_confidence
            u.live_media = "media"
            u.live_media_confidence = "sight"
            u.sight_evidence = f"subtitle_ocr ({best_sc:.2f}): {best_txt}"
            if u.speaker in (streamer_name, "UNSURE", "SONG", "RADIO"):
                u.speaker = "GAME_VOICE"
            if (u.speaker, u.live_media, u.live_media_confidence) != (old_spk, old_lm, old_conf):
                changes.append(SightChange(
                    start=u.start, end=u.end, text=u.text,
                    old_speaker=old_spk, old_live_media=old_lm,
                    new_speaker=u.speaker, new_live_media=u.live_media,
                    reason="subtitle_ocr", sight_detail=f"OCR matched ({best_sc:.2f}): {best_txt!r}",
                ))
            out_utterances.append(u)
            continue

        # Partial subtitle match: partition into contiguous unmatched / matched word pieces
        raw_segments: List[Tuple[bool, List[Dict[str, Any]], float, str]] = []
        cursor = 0
        for w0, w1, sc, txt in sub_spans:
            if w0 > cursor:
                raw_segments.append((False, tokens[cursor:w0], 0.0, ""))
            raw_segments.append((True, tokens[w0:w1 + 1], sc, txt))
            cursor = w1 + 1
        if cursor < len(tokens):
            raw_segments.append((False, tokens[cursor:], 0.0, ""))

        # Absorb tiny (1-word or <6 compact char) orphan unmatched sliver into neighboring piece
        cleaned_segs: List[Tuple[bool, List[Dict[str, Any]], float, str]] = []
        for idx, seg in enumerate(raw_segments):
            is_m, seg_toks, sc, txt = seg
            seg_nonempty = sum(1 for t in seg_toks if _compact_norm(t["w"]))
            seg_chars = sum(len(_compact_norm(t["w"])) for t in seg_toks)
            if not is_m and (seg_nonempty < 2 or seg_chars < 6):
                if cleaned_segs:
                    pm, ptoks, psc, ptxt = cleaned_segs[-1]
                    cleaned_segs[-1] = (pm, ptoks + seg_toks, psc, ptxt)
                    continue
                elif idx + 1 < len(raw_segments):
                    nm, ntoks, nsc, ntxt = raw_segments[idx + 1]
                    raw_segments[idx + 1] = (nm, seg_toks + ntoks, nsc, ntxt)
                    continue
            cleaned_segs.append(seg)

        for is_m, seg_toks, sc, txt in cleaned_segs:
            if not seg_toks:
                continue
            if is_m:
                dom_spk = Counter(t["spk"] for t in seg_toks).most_common(1)[0][0]
                new_spk = "GAME_VOICE" if dom_spk in (streamer_name, "UNSURE", "SONG", "RADIO") else dom_spk
                child = _clone_sub_utterance(
                    u, seg_toks,
                    force_speaker=new_spk,
                    force_live_media="media",
                    force_live_conf="sight",
                    sight_evidence=f"subtitle_ocr ({sc:.2f}): {txt}",
                )
                changes.append(SightChange(
                    start=child.start, end=child.end, text=child.text,
                    old_speaker=dom_spk, old_live_media=u.live_media,
                    new_speaker=child.speaker, new_live_media=child.live_media,
                    reason="subtitle_ocr_split",
                    sight_detail=f"partial OCR split ({sc:.2f}): {txt!r}",
                ))
                out_utterances.append(child)
            else:
                child = _clone_sub_utterance(u, seg_toks)
                _apply_non_subtitle_rules(child, visual_frames, streamer_name, changes)
                out_utterances.append(child)

    utterances[:] = out_utterances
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
