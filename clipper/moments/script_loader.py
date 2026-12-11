"""Load merged M1+M2 script timelines and snap moment boundaries cleanly."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from clipper.hearing.models import format_timestamp


NOTABLE_SOUND_EVENTS = {
    "laughter", "screaming", "crying", "gasp", "cheering", "applause",
    "gunshot", "explosion", "vehicle", "crash", "crowd", "scream", "shout",
    "siren", "roar", "groan",
}


@dataclass
class ScriptTimeline:
    utterances: List[Dict[str, Any]]
    scenes: List[Dict[str, Any]]
    events: List[Dict[str, Any]]
    sight_frames: List[Dict[str, Any]] = field(default_factory=list)
    start_offset_s: float = 0.0
    end_offset_s: Optional[float] = None


def load_script_timeline(
    jsonl_path: str,
    start_s: Optional[float] = None,
    end_s: Optional[float] = None,
) -> ScriptTimeline:
    """Load utterances, scenes, events, and optional sibling `sight.jsonl` from script dir."""
    utterances: List[Dict[str, Any]] = []
    scenes: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []
    sight_frames: List[Dict[str, Any]] = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rtype = obj.get("type")
            rs = float(obj.get("start", 0.0))
            re_t = float(obj.get("end", rs))
            if start_s is not None and re_t < start_s:
                continue
            if end_s is not None and rs > end_s:
                continue
            if rtype == "utterance":
                utterances.append(obj)
            elif rtype == "scene":
                scenes.append(obj)
            elif rtype == "event":
                events.append(obj)

    sight_path = os.path.join(os.path.dirname(os.path.abspath(jsonl_path)), "sight.jsonl")
    if os.path.isfile(sight_path):
        with open(sight_path, "r", encoding="utf-8") as fs:
            for line in fs:
                line = line.strip()
                if not line:
                    continue
                vf = json.loads(line)
                vt = float(vf.get("t", 0.0))
                if start_s is not None and vt < start_s:
                    continue
                if end_s is not None and vt > end_s:
                    continue
                sight_frames.append(vf)
        sight_frames.sort(key=lambda x: float(x.get("t", 0.0)))

    utterances.sort(key=lambda u: float(u.get("start", 0.0)))
    scenes.sort(key=lambda s: float(s.get("start", 0.0)))
    events.sort(key=lambda e: float(e.get("start", 0.0)))

    return ScriptTimeline(
        utterances=utterances,
        scenes=scenes,
        events=events,
        sight_frames=sight_frames,
        start_offset_s=start_s or 0.0,
        end_offset_s=end_s,
    )


def _summarize_sight_action_buckets(
    sight_frames: List[Dict[str, Any]],
    events: List[Dict[str, Any]],
    utterances: List[Dict[str, Any]],
    win_start: float,
    win_end: float,
    bucket_s: float = 10.0,
) -> List[Tuple[float, int, str]]:
    """Summarize 10s visual action bursts (shot-cut spikes, people spikes, cutscenes, low-speech action)."""
    if not sight_frames and not events:
        return []

    out: List[Tuple[float, int, str]] = []
    cur = win_start
    prev_ppl: Optional[int] = None

    while cur < win_end:
        b_end = min(win_end, cur + bucket_s)
        bfs = [vf for vf in sight_frames if cur <= float(vf.get("t", 0.0)) < b_end]
        evs = [
            ev for ev in events
            if float(ev.get("end", 0.0)) >= cur
            and float(ev.get("start", 0.0)) <= b_end
            and float(ev.get("prob", 0.0)) >= 0.30
            and any(k in str(ev.get("event", "")).lower() for k in NOTABLE_SOUND_EVENTS)
        ]
        utts_in = [u for u in utterances if float(u.get("end", 0.0)) >= cur and float(u.get("start", 0.0)) <= b_end]
        speech_s = sum(max(0.0, min(b_end, float(u.get("end", 0.0))) - max(cur, float(u.get("start", 0.0)))) for u in utts_in)

        cuts = sum(1 for vf in bfs if vf.get("is_shot_cut"))
        cutscene_f = sum(1 for vf in bfs if vf.get("is_cutscene"))
        max_ppl = max((int(vf.get("people_count", 0)) for vf in bfs), default=0)
        ppl_jump = (max_ppl - prev_ppl) if prev_ppl is not None else 0
        if bfs:
            prev_ppl = max_ppl

        ev_tags = []
        seen_t = set()
        for ev in sorted(evs, key=lambda x: -float(x.get("prob", 0.0))):
            tg = str(ev.get("event", ""))
            if tg and tg not in seen_t:
                seen_t.add(tg)
                ev_tags.append(f"{tg}({float(ev.get('prob', 0.0)):.2f})")

        notable = (
            cuts >= 2
            or cutscene_f >= max(2, len(bfs) // 2)
            or ppl_jump >= 3
            or (speech_s < 2.5 and bool(ev_tags))
        )
        if notable and (bfs or ev_tags):
            parts = []
            if cuts >= 2:
                parts.append(f"{cuts} shot_cuts")
            if cutscene_f >= max(2, len(bfs) // 2) and bfs:
                parts.append("cutscene")
            if ppl_jump >= 3 or max_ppl >= 5:
                parts.append(f"people={max_ppl}" + (f" (+{ppl_jump})" if ppl_jump >= 3 else ""))
            if ev_tags:
                parts.append(f"audio={'+'.join(ev_tags[:3])}")
            if speech_s < 2.5:
                parts.append("low_speech_action")
            out.append((cur, 0, f"[VISUAL ACTION {cur:.1f}-{b_end:.1f}] {', '.join(parts)}"))
        cur = b_end
    return out


def format_script_window(
    utterances: List[Dict[str, Any]],
    scenes: List[Dict[str, Any]],
    events: List[Dict[str, Any]],
    win_start: float,
    win_end: float,
    sight_frames: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Render a window of the merged script (scenes + utterances + visual cues + key events)."""
    lines: List[str] = []

    win_scenes = [
        sc for sc in scenes
        if float(sc.get("end", 0.0)) >= win_start and float(sc.get("start", 0.0)) <= win_end
    ]
    win_utts = [
        u for u in utterances
        if float(u.get("end", 0.0)) >= win_start and float(u.get("start", 0.0)) <= win_end
    ]
    win_events = [
        ev for ev in events
        if float(ev.get("start", 0.0)) >= win_start
        and float(ev.get("start", 0.0)) <= win_end
        and any(k in str(ev.get("event", "")).lower() for k in NOTABLE_SOUND_EVENTS)
        and float(ev.get("prob", 0.0)) >= 0.30
    ]

    items: List[Tuple[float, int, str]] = []
    for sc in win_scenes:
        sc_s = float(sc.get("start", 0.0))
        sc_e = float(sc.get("end", sc_s))
        stype = sc.get("scene_type") or "stream"
        ppl = sc.get("people_count")
        ppl_str = f", {ppl} ppl" if ppl is not None else ""
        cuts = sc.get("shot_cuts")
        cuts_str = f", {cuts} cuts" if cuts else ""
        mood = f" | mood={sc.get('mood')}" if sc.get("mood") else ""
        items.append((
            sc_s, 0,
            f"SCENE [{sc_s:.1f}-{sc_e:.1f}] ({stype}{ppl_str}{cuts_str}): {sc.get('summary', '')}{mood}"
        ))

    # Inject 10s visual/audio action summaries so non-verbal sequences (heists, stunts, cutscenes) stand out
    items.extend(_summarize_sight_action_buckets(
        sight_frames or [], events, win_utts, win_start, win_end,
    ))

    for u in win_utts:
        us = float(u.get("start", 0.0))
        ue = float(u.get("end", us))
        spk = u.get("speaker", "UNSURE")
        lm = u.get("live_media", "unknown")
        lmc = u.get("live_media_confidence", "none")
        src_tag = f"{lm}/{lmc}"
        cues = []
        if u.get("emotion_confident") and u.get("emotion") not in (None, "neutral"):
            cues.append(str(u["emotion"]))
        if u.get("prosody_summary"):
            cues.append(str(u["prosody_summary"]))
        cue_str = f" ({', '.join(cues)})" if cues else ""
        role_str = f" role={u.get('role')}" if u.get("role") else ""
        sight_str = f" [SCREEN: {u['sight_evidence']}]" if u.get("sight_evidence") else ""
        music_str = f" | music={u['music_context']}" if u.get("music_context") else ""
        items.append((
            us, 1,
            f"[{us:.2f}-{ue:.2f}] {spk} [{src_tag}]{cue_str} \"{u.get('text', '')}\"{role_str}{sight_str}{music_str}"
        ))

    # Deduplicate noisy adjacent sound events to top tag per 4s bucket
    last_ev_bucket: Dict[str, int] = {}
    for ev in win_events:
        es = float(ev.get("start", 0.0))
        etag = str(ev.get("event", ""))
        bkt = int(es // 4.0)
        if last_ev_bucket.get(etag) == bkt:
            continue
        last_ev_bucket[etag] = bkt
        items.append((es, 2, f"[AUDIO EVENT {es:.1f}s] {etag} ({float(ev.get('prob', 0.0)):.2f})"))

    items.sort(key=lambda x: (x[0], x[1]))
    for _, _, txt in items:
        lines.append(txt)
    return "\n".join(lines)


def snap_piece_to_edges(
    raw_start: float,
    raw_end: float,
    utterances: List[Dict[str, Any]],
    scenes: List[Dict[str, Any]],
    max_snap_pad_s: float = 2.0,
    trail_beat_s: float = 1.0,
) -> Optional[Tuple[float, float]]:
    """Snap a proposed piece `(raw_start, raw_end)` cleanly to utterance/scene edges (never mid-sentence)."""
    if raw_end <= raw_start:
        return None

    # Find utterances intersecting [raw_start - 0.8, raw_end + 0.8] (prefer substantial overlap)
    matching = []
    for i, u in enumerate(utterances):
        us = float(u.get("start", 0.0))
        ue = float(u.get("end", us))
        ov = max(0.0, min(raw_end, ue) - max(raw_start, us))
        dur = max(ue - us, 1e-3)
        if ov > 0.0 and (ov >= 0.4 or (ov / dur) >= 0.4):
            matching.append((i, us, ue))

    if matching:
        first_idx, s_snapped, _ = matching[0]
        last_idx, _, e_snapped = matching[-1]

        # Ensure start never jumps wildly earlier than raw_start unless tiny pre-phrase
        if (raw_start - s_snapped) > 6.0 and len(matching) > 1:
            s_snapped = matching[1][1]
        if (e_snapped - raw_end) > 6.0 and len(matching) > 1:
            last_idx = matching[-2][0]
            e_snapped = matching[-2][2]

        # Snap to scene edge if a scene edge sits very close (<= max_snap_pad_s)
        for sc in scenes:
            sc_s = float(sc.get("start", 0.0))
            sc_e = float(sc.get("end", sc_s))
            if abs(sc_s - s_snapped) <= max_snap_pad_s and sc_s <= s_snapped:
                # Only widen backward to scene edge if no earlier utterance would be split mid-sentence
                prev_u_end = float(utterances[first_idx - 1].get("end", 0.0)) if first_idx > 0 else 0.0
                if sc_s >= prev_u_end:
                    s_snapped = sc_s
            if abs(sc_e - e_snapped) <= max_snap_pad_s and sc_e >= e_snapped:
                next_u_start = float(utterances[last_idx + 1].get("start", 1e12)) if (last_idx + 1) < len(utterances) else 1e12
                if sc_e <= next_u_start:
                    e_snapped = sc_e

        # Add natural resolving beat at end without intruding on next speaker sentence
        next_start = float(utterances[last_idx + 1].get("start", e_snapped + 10.0)) if (last_idx + 1) < len(utterances) else (e_snapped + 10.0)
        beat = min(trail_beat_s, max(0.0, (next_start - e_snapped) * 0.7))
        e_final = e_snapped + beat
        if e_final > s_snapped + 0.5:
            return round(s_snapped, 2), round(e_final, 2)

    # Fallback: snap to containing/overlapping scene if no utterances (e.g. silent visual event)
    for sc in scenes:
        sc_s = float(sc.get("start", 0.0))
        sc_e = float(sc.get("end", sc_s))
        if min(raw_end, sc_e) > max(raw_start, sc_s):
            return round(max(raw_start - 0.5, sc_s), 2), round(min(raw_end + trail_beat_s, sc_e), 2)

    return round(raw_start, 2), round(raw_end, 2)
