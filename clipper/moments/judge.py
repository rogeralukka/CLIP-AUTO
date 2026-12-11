"""M3 Script-Based Narrative Judge & Moment Extractor.

Reads the merged timeline script (scenes, utterances, visual cues, sound events),
never raw loudness alone. Uses the LLM cascade to identify standalone moments
with concrete one-sentence events, setup+payoff, optional multi-piece joins (max 3),
and edge snapping onto utterances/scenes.
"""
from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

from clipper.config import load_config
from clipper.llm_cascade import call_llm_cascade, clean_json_response, get_last_call_meta
from .models import ALLOWED_MOMENT_TYPES, Moment
from .script_loader import ScriptTimeline, format_script_window, snap_piece_to_edges

logger = logging.getLogger("clipper.moments.judge")

LAST_JUDGE_STATS: Dict[str, Any] = {}

JUDGE_PROMPT = """You are a senior YouTube/Shorts clip editor reading a merged livestream timeline script (audio speakers, emotions, music, sound events, visual scenes, people count, shot-cut bursts, [VISUAL ACTION] blocks, and on-screen game text).

Extract EVERY distinct standalone moment in this script window — do NOT stop at 1 per window! Busy windows often contain 2-4 separate moments; routine driving/pool banter/loading/LAN troubleshooting/filler contain 0 (return `"moments": []`). NEVER force or invent clips.

For each candidate moment, check ALL 4 tests:
1. CONCRETE EVENT & LITERAL HOOK:
   - `event`: ONE specific sentence summarizing the actual story/twist ("Speed thinks a roadkill chameleon is an iguana and plans to throw it at an NPC"). Include bizarre/funny/shocking game-mechanic bits (e.g. showering naked, buggy physics, bizarre NPC behavior) and high-action [VISUAL ACTION] heists/crashes/stunts even with short dialogue! NEVER just quote a single shout.
   - `hook_title`: A literal 5-9 word title naming the actual subject and action from `event` (e.g. "Speed thinks the iguana is a chameleon"). NEVER generic clickbait like "We Found Something Crazy!", "Wait For It!", "Chaos Ensues!", or "You Won't Believe This!".
2. STRANGER APPEAL & CALIBRATION: Would a stranger laugh, gasp, or watch twice? Allowed types: funny, shocking, emotional, wholesome, absurd, conflict, skill, weird_game_moment, great_line. A loud shout is NOT required.
   - Calibrate `confidence`: `0.88-0.96` ONLY for genuinely standout, memorable moments with a clear twist or comedic/dramatic/action payoff; `0.72-0.84` for mildly amusing minor moments; `<= 0.65` for weak banter (set `keep=false` for routine banter, passive questions like "how many chapters?", or unresolved announcements).
3. FULL SETUP + ACTION + PAYOFF INSIDE (`has_payoff=true`): Include the setup, any surrounding non-verbal [VISUAL ACTION] / [AUDIO EVENT] beats (cutscenes, shot bursts, vehicle/plane/boat/shower stunts), AND the reaction/resolution aftermath inside `pieces` — never clip just a 10-second mid-event announcement or reaction snippet without what caused it!
4. STANDALONE / OPTIONAL MULTI-PIECE JOIN: Usually 1 continuous piece `[[start, end]]`. ONLY if an earlier setup pays off later in this window, join at most {max_pieces} disjoint pieces `[[s1, e1], [s2, e2]]` where removing the middle makes a cleaner story.

Output STRICT valid JSON only:
```json
{{
  "moments": [
    {{
      "keep": true,
      "has_payoff": true,
      "event": "One concrete sentence naming who did what and how it ended.",
      "hook_title": "Literal 5-9 word event title without clickbait",
      "type": "funny",
      "pieces": [[125.4, 178.9]],
      "why": "One sentence explaining setup, payoff, and why a stranger cares.",
      "support_lines": [125.4, 168.2],
      "confidence": 0.88
    }}
  ]
}}
```
Timestamps MUST match the `[start-end]` lines below. Total clip length <= {max_len:.0f}s.

SCRIPT WINDOW ({win_start:.1f}s - {win_end:.1f}s):
{script_text}
"""


def _read_moments_cfg() -> Tuple[float, int, float]:
    try:
        cfg = (load_config() or {}).get("moments", {}) or {}
        max_len = float(cfg.get("max_clip_length", 360.0))
        max_pieces = max(1, min(3, int(cfg.get("max_joined_pieces", 3))))
        cut_line = float(cfg.get("cut_line", 74.0))
        return max_len, max_pieces, cut_line
    except Exception:
        return 360.0, 3, 74.0


def _build_windows(
    timeline: ScriptTimeline,
    window_s: float = 280.0,
    stride_s: float = 190.0,
) -> List[Tuple[float, float]]:
    """Build overlapping ~6-minute script windows covering the timeline."""
    if not timeline.utterances and not timeline.scenes:
        return []
    starts = [float(u.get("start", 0.0)) for u in timeline.utterances] + [
        float(s.get("start", 0.0)) for s in timeline.scenes
    ]
    ends = [float(u.get("end", 0.0)) for u in timeline.utterances] + [
        float(s.get("end", 0.0)) for s in timeline.scenes
    ]
    lo = min(starts)
    hi = max(ends)
    if (hi - lo) <= window_s * 1.15:
        return [(lo, hi)]

    windows: List[Tuple[float, float]] = []
    cur = lo
    while cur < hi:
        w_end = min(hi, cur + window_s)
        # Snap window end slightly past any overlapping scene/utterance if short tail remains
        if (hi - w_end) < 60.0:
            w_end = hi
        windows.append((cur, w_end))
        if w_end >= hi:
            break
        cur += stride_s
    return windows


def _match_support_lines(
    raw_refs: Any,
    pieces: List[Tuple[float, float]],
    utterances: List[Dict[str, Any]],
    events: Optional[List[Dict[str, Any]]] = None,
    sight_frames: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Resolve support line timestamps/quotes to utterances or visual/audio action beats inside `pieces`."""
    inside = [
        u for u in utterances
        if any(float(u.get("end", 0.0)) >= ps - 0.5 and float(u.get("start", 0.0)) <= pe + 0.5 for ps, pe in pieces)
    ]

    chosen: List[Dict[str, Any]] = []
    seen_s = set()
    if inside and isinstance(raw_refs, list):
        for ref in raw_refs:
            best = None
            if isinstance(ref, (int, float)):
                t = float(ref)
                best = min(inside, key=lambda u: abs(float(u.get("start", 0.0)) - t))
                if abs(float(best.get("start", 0.0)) - t) > 8.0:
                    best = None
            elif isinstance(ref, str) and ref.strip():
                low = ref.strip().lower()
                for u in inside:
                    if low[:20] in str(u.get("text", "")).lower():
                        best = u
                        break
            if best is not None:
                key = (float(best.get("start", 0.0)), str(best.get("text", "")))
                if key not in seen_s:
                    seen_s.add(key)
                    chosen.append({
                        "start": round(float(best.get("start", 0.0)), 2),
                        "end": round(float(best.get("end", 0.0)), 2),
                        "speaker": str(best.get("speaker", "UNSURE")),
                        "text": str(best.get("text", "")),
                    })

    if not chosen and inside:
        substantive = [u for u in inside if len(str(u.get("text", "")).split()) >= 3] or inside
        step = max(1, len(substantive) // 3)
        for u in substantive[::step][:3]:
            chosen.append({
                "start": round(float(u.get("start", 0.0)), 2),
                "end": round(float(u.get("end", 0.0)), 2),
                "speaker": str(u.get("speaker", "UNSURE")),
                "text": str(u.get("text", "")),
            })

    # Fallback support for non-verbal visual/audio action clips
    if not chosen and (events or sight_frames):
        ev_inside = [
            ev for ev in (events or [])
            if any(float(ev.get("end", 0.0)) >= ps and float(ev.get("start", 0.0)) <= pe for ps, pe in pieces)
            and float(ev.get("prob", 0.0)) >= 0.30
        ]
        if ev_inside:
            top_ev = max(ev_inside, key=lambda e: float(e.get("prob", 0.0)))
            chosen.append({
                "start": round(float(top_ev.get("start", pieces[0][0])), 2),
                "end": round(float(top_ev.get("end", pieces[-1][1])), 2),
                "speaker": "AUDIO_EVENT",
                "text": f"{top_ev.get('event')} ({float(top_ev.get('prob', 0.0)):.2f})",
            })
        elif sight_frames:
            sf_inside = [
                vf for vf in sight_frames
                if any(ps <= float(vf.get("t", 0.0)) <= pe for ps, pe in pieces)
            ]
            if sf_inside:
                chosen.append({
                    "start": round(float(pieces[0][0]), 2),
                    "end": round(float(pieces[-1][1]), 2),
                    "speaker": "VISUAL_ACTION",
                    "text": f"{sum(1 for vf in sf_inside if vf.get('is_shot_cut'))} shot cuts",
                })
    return chosen[:5]


_CLICKBAIT_RE = re.compile(
    r"(?:found something crazy|wait for it|you won'?t believe|insane moment|crazy moment|"
    r"unbelievable moment|wild moment|chaos ensues|something crazy|reacts to)",
    re.IGNORECASE,
)


def _is_generic_clickbait(hook: str, event: str) -> bool:
    if not hook:
        return True
    if _CLICKBAIT_RE.search(hook):
        return True
    h_words = {w for w in re.findall(r"[a-z0-9']+", hook.lower()) if len(w) >= 4}
    e_words = {w for w in re.findall(r"[a-z0-9']+", event.lower()) if len(w) >= 4}
    if e_words and len(h_words & e_words) == 0:
        return True
    return False


_DANGLING_TAIL = {
    "a", "an", "the", "and", "or", "but", "nor", "to", "of", "in", "on", "at",
    "for", "with", "during", "about", "from", "as", "into", "by", "through",
    "is", "was", "are", "were", "be", "being", "been", "has", "have", "had",
    "his", "her", "their", "its", "my", "our", "your", "that", "which", "who",
    "whom", "when", "while", "where", "if", "so", "than", "then",
    "in-game", "bizarre", "dramatic", "unexpected", "chaotic", "intense", "weird",
}


def _make_hook_title(event: str, raw_hook: str = "", max_words: int = 10) -> str:
    """Turn the concrete event (or literal non-clickbait hook) into a crisp hook title."""
    src = re.sub(r"\s+", " ", str(raw_hook or "").strip()).rstrip(".,;:")
    if src and 3 <= len(src.split()) <= max_words and not _is_generic_clickbait(src, event):
        words = src.split()
    else:
        clean = re.sub(r"\s+", " ", str(event or "").strip()).rstrip(".,;:")
        clause = re.split(r"(?:,\s+(?:and|but|leading|before|while|after)\b|\s+—\s+)", clean, maxsplit=1)[0].rstrip(".,;:")
        if 5 <= len(clause.split()) <= max_words + 2:
            words = clause.split()[:max_words]
        else:
            words = clean.split()[:max_words]

    while len(words) > 3 and (
        words[-1].lower().strip(",;:\"'") in _DANGLING_TAIL
        or words[-1].endswith(("'t", "’t", "n't"))
    ):
        words.pop()
    return " ".join(words).rstrip(".,;:")


def _compute_moment_score(
    m: Moment,
    timeline: ScriptTimeline,
) -> float:
    """Score a moment (0-100) using judge appeal, story completeness, speaker-relative dynamics & sight."""
    ps_list = m.pieces
    in_utts = [
        u for u in timeline.utterances
        if any(float(u.get("end", 0.0)) >= ps - 0.5 and float(u.get("start", 0.0)) <= pe + 0.5 for ps, pe in ps_list)
    ]
    in_evs = [
        ev for ev in timeline.events
        if any(float(ev.get("end", 0.0)) >= ps and float(ev.get("start", 0.0)) <= pe for ps, pe in ps_list)
    ]
    in_vf = [
        vf for vf in timeline.sight_frames
        if any(ps <= float(vf.get("t", 0.0)) <= pe for ps, pe in ps_list)
    ]

    # 1. Judge narrative & stranger appeal strength (0 - 55)
    base = max(0.0, min(1.0, float(m.confidence))) * 55.0

    # 2. Story completeness & interaction (0 - 20)
    speakers = {
        str(u.get("speaker", ""))
        for u in in_utts
        if str(u.get("speaker", "")) not in ("UNSURE", "SONG", "RADIO", "")
    }
    roles = {str(u.get("role", "")) for u in in_utts}
    interaction = 8.0 if len(speakers) >= 2 else (4.0 if len(in_utts) >= 4 else 0.0)
    arc_bonus = 6.0 if ("multi_piece_join" in m.flags or (
        "setup" in roles and bool(roles & {"reaction", "punchline", "joke"})
    )) else 0.0
    dur = float(m.total_length)
    dur_bonus = 6.0 if 18.0 <= dur <= 180.0 else (2.0 if 12.0 <= dur < 18.0 else (-10.0 if dur < 12.0 else 3.0))
    story_pts = interaction + arc_bonus + dur_bonus

    # 3. Relative emotional / prosodic contrast & reaction sounds (0 - 15)
    emo_hits = sum(
        1 for u in in_utts
        if u.get("emotion_confident") and u.get("emotion") not in (None, "neutral")
    )
    pros_hits = sum(1 for u in in_utts if u.get("prosody_summary"))
    rel_pts = min(7.0, emo_hits * 2.5 + pros_hits * 1.5)
    react_evs = any(
        any(k in str(ev.get("event", "")).lower() for k in ("laughter", "scream", "gasp", "cheer"))
        and float(ev.get("prob", 0.0)) >= 0.40
        for ev in in_evs
    )
    action_evs = any(
        any(k in str(ev.get("event", "")).lower() for k in ("explosion", "gunshot", "vehicle", "crash"))
        and float(ev.get("prob", 0.0)) >= 0.40
        for ev in in_evs
    )
    ev_pts = (4.0 if react_evs else 0.0) + (4.0 if action_evs else 0.0)

    # 4. Visual action evidence (0 - 10)
    cuts = sum(1 for vf in in_vf if vf.get("is_shot_cut"))
    cutscenes = sum(1 for vf in in_vf if vf.get("is_cutscene"))
    ppls = [int(vf.get("people_count", 0)) for vf in in_vf]
    ppl_swing = (max(ppls) - min(ppls)) if ppls else 0
    vis_pts = min(10.0, cuts * 1.5 + (3.0 if cutscenes >= 4 else 0.0) + (3.0 if ppl_swing >= 3 else 0.0))

    # Penalty for music/song-only stretches or incomplete payoff flag
    music_utts = sum(1 for u in in_utts if str(u.get("speaker", "")).upper() in ("SONG", "RADIO"))
    song_pen = -15.0 if (in_utts and music_utts > len(in_utts) * 0.5) else 0.0
    payoff_pen = -14.0 if "incomplete_payoff" in m.flags else 0.0

    total = max(0.0, min(100.0, base + story_pts + rel_pts + ev_pts + vis_pts + song_pen + payoff_pen))
    return round(total, 2)


def _intervals_overlap_frac(a: List[Tuple[float, float]], b: List[Tuple[float, float]]) -> float:
    dur_a = sum(max(0.0, e - s) for s, e in a)
    dur_b = sum(max(0.0, e - s) for s, e in b)
    if dur_a <= 0 or dur_b <= 0:
        return 0.0
    ov = 0.0
    for s1, e1 in a:
        for s2, e2 in b:
            ov += max(0.0, min(e1, e2) - max(s1, s2))
    return ov / min(dur_a, dur_b)


def _merge_and_cap_pieces(
    raw_pieces: List[Tuple[float, float]],
    utterances: List[Dict[str, Any]],
    scenes: List[Dict[str, Any]],
    max_len_s: float,
    max_pieces: int,
) -> List[Tuple[float, float]]:
    """Snap pieces to script edges, merge touching gaps <=4s, and enforce caps."""
    snapped: List[Tuple[float, float]] = []
    for ps, pe in sorted(raw_pieces, key=lambda p: p[0]):
        if pe <= ps:
            continue
        res = snap_piece_to_edges(float(ps), float(pe), utterances, scenes)
        if res and (res[1] - res[0]) >= 3.0:
            snapped.append(res)

    if not snapped:
        return []

    # Merge adjacent/overlapping pieces if gap <= 4.0s
    merged: List[Tuple[float, float]] = [snapped[0]]
    for s, e in snapped[1:]:
        ps, pe = merged[-1]
        if s <= pe + 4.0:
            merged[-1] = (min(ps, s), max(pe, e))
        else:
            merged.append((s, e))

    # Cap at max_pieces
    merged = merged[:max_pieces]

    # Cap total_length <= max_len_s by trimming or dropping trailing pieces at utterance boundaries
    capped: List[Tuple[float, float]] = []
    used = 0.0
    for s, e in merged:
        dur = e - s
        if used + dur <= max_len_s:
            capped.append((round(s, 2), round(e, 2)))
            used += dur
        else:
            rem = max_len_s - used
            if rem >= 12.0:
                end_cand = snap_piece_to_edges(s, s + rem, utterances, scenes)
                if end_cand and (end_cand[1] - end_cand[0]) <= rem + 2.0:
                    capped.append(end_cand)
                else:
                    capped.append((round(s, 2), round(s + rem, 2)))
            break
    return capped


def _parse_window_moments(
    raw_json: str,
    utterances: List[Dict[str, Any]],
    scenes: List[Dict[str, Any]],
    max_len_s: float,
    max_pieces: int,
    events: Optional[List[Dict[str, Any]]] = None,
    sight_frames: Optional[List[Dict[str, Any]]] = None,
    llm_provider: str = "",
    llm_model: str = "",
) -> Tuple[List[Moment], int]:
    """Validate LLM JSON candidates into clean Moment objects; returns (kept, dropped_count)."""
    cleaned = clean_json_response(raw_json)
    import json
    try:
        data = json.loads(cleaned)
    except Exception:
        m_obj = re.search(r"\{[\s\S]*\}", cleaned)
        if not m_obj:
            return [], 0
        try:
            data = json.loads(m_obj.group(0))
        except Exception:
            return [], 0

    raw_list = data.get("moments", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    kept: List[Moment] = []
    dropped = 0

    for item in raw_list:
        if not isinstance(item, dict):
            continue
        if item.get("keep") is False or item.get("is_routine_filler") is True:
            dropped += 1
            continue
        event = re.sub(r"\s+", " ", str(item.get("event", "") or "").strip())
        if len(event.split()) < 4:
            dropped += 1
            continue

        mtype = str(item.get("type", "funny") or "funny").strip().lower().replace(" ", "_")
        if mtype not in ALLOWED_MOMENT_TYPES:
            mtype = "funny"

        raw_pieces = item.get("pieces")
        if not isinstance(raw_pieces, list) or not raw_pieces:
            if "start" in item and "end" in item:
                raw_pieces = [[item["start"], item["end"]]]
            else:
                dropped += 1
                continue

        parsed_pairs: List[Tuple[float, float]] = []
        for p in raw_pieces:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                try:
                    parsed_pairs.append((float(p[0]), float(p[1])))
                except (ValueError, TypeError):
                    continue
        pieces = _merge_and_cap_pieces(parsed_pairs, utterances, scenes, max_len_s, max_pieces)
        if not pieces:
            dropped += 1
            continue

        total_len = round(sum(e - s for s, e in pieces), 2)
        if total_len < 6.0:
            dropped += 1
            continue

        why = re.sub(r"\s+", " ", str(item.get("why", "") or "").strip()) or event
        try:
            conf = float(item.get("confidence", 0.5))
        except (ValueError, TypeError):
            conf = 0.5
        conf = max(0.0, min(1.0, conf))

        flags: List[str] = []
        if item.get("has_payoff") is False:
            flags.append("incomplete_payoff")
        if total_len > 180.0:
            flags.append("longer than Shorts limit")
        if len(pieces) > 1:
            flags.append("multi_piece_join")

        support = _match_support_lines(
            item.get("support_lines"), pieces, utterances,
            events=events, sight_frames=sight_frames,
        )
        if not support:
            dropped += 1
            continue

        kept.append(Moment(
            id="",
            event=event,
            type=mtype,
            pieces=pieces,
            total_length=total_len,
            why=why,
            support_lines=support,
            confidence=round(conf, 3),
            llm_provider=llm_provider,
            llm_model=llm_model,
            flags=flags,
            hook_title=_make_hook_title(event, raw_hook=str(item.get("hook_title", "") or "")),
        ))

    return kept, dropped


def judge_script_moments(
    timeline: ScriptTimeline,
    preferred_model: Optional[str] = None,
    max_workers: int = 2,
    cut_line: Optional[float] = None,
) -> List[Moment]:
    """Run script-based moment discovery, scoring & ranking across `timeline`."""
    global LAST_JUDGE_STATS
    max_len_s, max_pieces, cfg_cut_line = _read_moments_cfg()
    active_cut_line = float(cfg_cut_line if cut_line is None else cut_line)
    windows = _build_windows(timeline)
    if not windows:
        LAST_JUDGE_STATS.clear()
        LAST_JUDGE_STATS.update({"windows": 0, "kept": 0, "dropped": 0, "above_cut": 0, "cut_line": active_cut_line})
        return []

    win_inputs: List[Tuple[int, float, float, str]] = []
    for wi, (ws, we) in enumerate(windows):
        txt = format_script_window(
            timeline.utterances, timeline.scenes, timeline.events, ws, we,
            sight_frames=timeline.sight_frames,
        )
        if txt.strip():
            win_inputs.append((wi, ws, we, txt))

    if not win_inputs:
        LAST_JUDGE_STATS.clear()
        LAST_JUDGE_STATS.update({"windows": 0, "kept": 0, "dropped": 0, "above_cut": 0, "cut_line": active_cut_line})
        return []

    all_kept: List[Moment] = []
    total_dropped = 0
    calls_ok = 0
    provider_counts: Dict[str, int] = {}
    model_counts: Dict[str, int] = {}
    total_tokens = 0

    def _parse_prov_model(meta: Dict[str, Any]) -> Tuple[str, str]:
        raw_prov = str(meta.get("provider") or "unknown")
        raw_mdl = str(meta.get("model") or "")
        if ":" in raw_prov and not raw_mdl:
            p, m_name = raw_prov.split(":", 1)
            return p, m_name
        return raw_prov, (raw_mdl or "unknown")

    def _run_win(item: Tuple[int, float, float, str]) -> Tuple[int, List[Moment], int, bool, Dict[str, Any]]:
        wi, ws, we, txt = item
        prompt = JUDGE_PROMPT.format(
            max_pieces=max_pieces,
            max_len=max_len_s,
            win_start=ws,
            win_end=we,
            script_text=txt,
        )
        raw = call_llm_cascade(prompt, preferred_model=preferred_model)
        meta = dict(get_last_call_meta() or {})
        if not raw:
            return wi, [], 0, False, meta
        prov, mdl = _parse_prov_model(meta)
        kept, drp = _parse_window_moments(
            raw, timeline.utterances, timeline.scenes, max_len_s, max_pieces,
            events=timeline.events, sight_frames=timeline.sight_frames,
            llm_provider=prov, llm_model=mdl,
        )
        return wi, kept, drp, True, meta

    if max_workers <= 1 or len(win_inputs) == 1:
        results = [_run_win(w) for w in win_inputs]
    else:
        results = []
        with ThreadPoolExecutor(max_workers=min(max_workers, len(win_inputs))) as pool:
            futs = [pool.submit(_run_win, w) for w in win_inputs]
            for f in as_completed(futs):
                results.append(f.result())

    results.sort(key=lambda r: r[0])
    for _, kept, drp, ok, meta in results:
        if ok:
            calls_ok += 1
            prov, mdl = _parse_prov_model(meta)
            provider_counts[prov] = provider_counts.get(prov, 0) + 1
            model_counts[mdl] = model_counts.get(mdl, 0) + 1
            total_tokens += int(meta.get("total_tokens", 0) or 0)
        all_kept.extend(kept)
        total_dropped += drp

    for m in all_kept:
        m.score = _compute_moment_score(m, timeline)

    # Deduplicate overlapping moments from adjacent windows (> 0.50 overlap), keeping highest score
    all_kept.sort(key=lambda m: (-m.score, -m.confidence, m.pieces[0][0]))
    deduped: List[Moment] = []
    for m in all_kept:
        dup = False
        for existing in deduped:
            if _intervals_overlap_frac(m.pieces, existing.pieces) > 0.50:
                dup = True
                break
        if not dup:
            deduped.append(m)

    # Assign final rank ordered by score descending and mark cut line
    deduped.sort(key=lambda m: (-m.score, -m.confidence, m.pieces[0][0]))
    above_cut_cnt = 0
    for idx, m in enumerate(deduped, 1):
        m.rank = idx
        m.id = f"m_{idx:03d}"
        m.above_cut = bool(m.score >= active_cut_line)
        if m.above_cut:
            above_cut_cnt += 1
        elif "below_cut_line" not in m.flags:
            m.flags.append("below_cut_line")

    LAST_JUDGE_STATS.clear()
    LAST_JUDGE_STATS.update({
        "windows": len(win_inputs),
        "calls_ok": calls_ok,
        "raw_kept": len(all_kept),
        "dropped": total_dropped,
        "final_kept": len(deduped),
        "above_cut": above_cut_cnt,
        "cut_line": active_cut_line,
        "providers": provider_counts,
        "models": model_counts,
        "total_tokens": total_tokens,
    })
    logger.info(
        f"M3 Judge: {len(deduped)} moments ranked ({above_cut_cnt} above cut={active_cut_line:.1f}) "
        f"across {len(win_inputs)} windows (providers={provider_counts}, models={model_counts}, dropped={total_dropped})."
    )
    return deduped
