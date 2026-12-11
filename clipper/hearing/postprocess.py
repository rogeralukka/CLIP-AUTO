"""Light clean-up passes on the hearing script (no models, no GPU).

1. merge_sentences: Whisper cuts speech into segments by pauses, not by meaning,
   so one sentence often arrives as two or three pieces. Pieces from the same
   speaker that follow each other closely and where the first piece has not
   finished its sentence are joined back together.
2. calibrate_emotions: emotion2vec gives every line a label, and loud streamers
   get "angry"/"surprised" on half their lines. A label is only shown when it is
   unusual for THAT speaker and the voice itself changed (louder / higher for
   excited feelings, quieter / lower for sad). The raw guess is always kept.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from .models import Utterance

_END_PUNCT = (".", "?", "!", "…", "。", "？", "！")

HIGH_AROUSAL = {"angry", "happy", "surprised", "fearful", "disgusted"}
LOW_AROUSAL = {"sad"}
_IGNORED = {"neutral", "other", "unknown", "<unk>", ""}


def normalise_emotion_label(label: str) -> str:
    """emotion2vec labels look like '生气/angry' or 'angry'. Keep the English word."""
    s = str(label or "").strip().lower()
    if "/" in s:
        s = s.split("/")[-1].strip()
    return s


def merge_sentences(
    utterances: List[Utterance],
    max_gap_s: float = 0.8,
    max_len_s: float = 12.0,
    join_unsure: bool = False,
) -> List[Utterance]:
    """Join chopped pieces of one sentence. Returns a new list (inputs untouched)."""
    out: List[Utterance] = []
    for u in sorted(utterances, key=lambda x: (x.start, x.end, x.text)):
        # Safety cap: never allow an input utterance longer than max_len_s
        u_end = min(u.end, u.start + max_len_s) if (u.end - u.start) > max_len_s else u.end
        prev = out[-1] if out else None
        same_or_unsure = prev is not None and (
            prev.speaker == u.speaker or (join_unsure and u.speaker == "UNSURE")
        )
        live_ok = prev is not None and (
            prev.live_media == u.live_media
            or (join_unsure and u.speaker == "UNSURE" and u.live_media == "unknown")
        )
        if (
            prev is not None
            and same_or_unsure
            and live_ok
            and 0.0 <= (u.start - prev.end) <= max_gap_s
            and not prev.text.rstrip().endswith(_END_PUNCT)
            and (u_end - prev.start) <= max_len_s
        ):
            merged_words = (list(prev.words) + list(u.words)) if (prev.words and u.words) else []
            p_ec = prev.ecapa_score
            u_ec = u.ecapa_score
            if p_ec is not None and u_ec is not None:
                dp = max(0.1, prev.end - prev.start)
                du = max(0.1, u_end - u.start)
                merged_ec = round((p_ec * dp + u_ec * du) / (dp + du), 3)
            else:
                merged_ec = p_ec if p_ec is not None else u_ec
            out[-1] = Utterance(
                start=prev.start,
                end=u_end,
                speaker=prev.speaker,
                text=(prev.text.rstrip() + " " + u.text.lstrip()).strip(),
                live_media=prev.live_media,
                live_media_confidence=prev.live_media_confidence,
                raw_sound_live_media=prev.raw_sound_live_media,
                language=prev.language,
                words=merged_words,
                ecapa_score=merged_ec,
            )
        else:
            out.append(Utterance(
                start=u.start, end=u_end, speaker=u.speaker, text=u.text,
                live_media=u.live_media, live_media_confidence=u.live_media_confidence,
                raw_sound_live_media=u.raw_sound_live_media,
                language=u.language,
                words=list(u.words) if u.words else [],
                ecapa_score=u.ecapa_score,
            ))
    return out


def _voice_agrees(u: Utterance, emotion: str,
                  loud_db: float = 2.5, pitch_st: float = 2.0) -> bool:
    lo = u.loudness_vs_normal_db
    pi = u.pitch_vs_normal_st
    if lo is None and pi is None:
        return False
    if emotion in HIGH_AROUSAL:
        return (lo is not None and lo >= loud_db) or (pi is not None and pi >= pitch_st)
    if emotion in LOW_AROUSAL:
        return (lo is not None and lo <= -loud_db) or (pi is not None and pi <= -pitch_st)
    return False


def calibrate_emotions(
    utterances: List[Utterance],
    min_prob: float = 0.45,
    habit_share: float = 0.30,
    habit_percentile: float = 75.0,
    min_dur_s: float = 0.0,
    min_words: int = 0,
) -> None:
    """Set `emotion_confident` on each utterance (in place). `emotion` is not changed.

    Confident only when ALL hold:
      - utterance meets minimum duration / word count (when configured)
      - a real feeling (not neutral) with prob >= min_prob
      - if this speaker gets this label a lot (>= habit_share of their lines), the
        prob must also be in the top quarter of their own scores for it
      - the voice backs it up (prosody vs the speaker's own normal)
    """
    by_spk: Dict[str, List[Utterance]] = {}
    for u in utterances:
        by_spk.setdefault(u.speaker, []).append(u)

    for spk_name, spk_utts in by_spk.items():
        if spk_name == "UNSURE":
            for u in spk_utts:
                u.emotion = normalise_emotion_label(u.emotion) or "neutral"
                u.emotion_confident = False
            continue
        n = len(spk_utts)
        labels: Dict[str, List[float]] = {}
        for u in spk_utts:
            labels.setdefault(normalise_emotion_label(u.emotion), []).append(float(u.emotion_prob))

        for u in spk_utts:
            emo = normalise_emotion_label(u.emotion)
            u.emotion = emo or "neutral"
            dur = float(u.end) - float(u.start)
            n_words = len(u.text.split())
            if dur < min_dur_s or n_words < min_words:
                u.emotion_confident = False
                continue
            if emo in _IGNORED or float(u.emotion_prob) < min_prob:
                u.emotion_confident = False
                continue
            probs = labels.get(emo, [])
            if n >= 4 and len(probs) / n >= habit_share:
                bar = float(np.percentile(probs, habit_percentile))
                if float(u.emotion_prob) < bar:
                    u.emotion_confident = False
                    continue
            u.emotion_confident = _voice_agrees(u, emo)
