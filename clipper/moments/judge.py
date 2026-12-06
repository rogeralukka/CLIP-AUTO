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

JUDGE_PROMPT = """You are a senior YouTube/Shorts clip editor reading a merged livestream timeline script (audio speakers, emotions, music, sound events, visual scenes, people count, and on-screen game text).

Extract EVERY distinct standalone moment in this script window — do NOT stop at 1 per window! Busy windows often contain 2-4 separate moments; routine driving/filler/quiet menus contain 0 (return `"moments": []`). NEVER force or invent clips.

For each candidate moment, check ALL 4 tests:
1. CONCRETE EVENT: What happened or was said in ONE specific sentence summarizing the action/exchange (e.g. "Speed watches a roadkill chameleon get run over and throws it at an NPC"). NEVER just quote a line like `Speed says "..."` or `Speed shouts "..."`. If there is no real event or interaction, drop it (keep=false).
2. STRANGER APPEAL: Would a stranger care? Allowed types: funny, shocking, emotional, wholesome, absurd, conflict, skill, weird_game_moment, great_line. A loud shout is NOT required — bizarre NPC lines, street fights, funny game mechanics (e.g. showering, accidents, weird physics), or reactions to audio events all count. Skip generic complaints ("car is slow", "need a car") unless a real comedic twist happens.
3. SETUP + PAYOFF INSIDE: Start at the first setup utterance/action and run all the way through the payoff/resolution (one cohesive story, not chopped into 8-second fragments).
4. STANDALONE / OPTIONAL MULTI-PIECE JOIN: Usually 1 continuous piece `[[start, end]]`. ONLY if an earlier setup pays off later in this window, join at most {max_pieces} disjoint pieces `[[s1, e1], [s2, e2]]` where removing the middle makes a cleaner story.

Output STRICT valid JSON only (list ALL qualifying moments chronologically; never cap to 1):
```json
{{
  "moments": [
    {{
      "keep": true,
      "event": "One concrete sentence describing what happened.",
      "hook_title": "Short punchy 4-8 word hook from event.",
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


def _read_moments_cfg() -> Tuple[float, int]:
    try:
        cfg = (load_config() or {}).get("moments", {}) or {}
        max_len = float(cfg.get("max_clip_length", 360.0))
        max_pieces = max(1, min(3, int(cfg.get("max_joined_pieces", 3))))
        return max_len, max_pieces
    except Exception:
        return 360.0, 3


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
) -> List[Dict[str, Any]]:
    """Resolve support line timestamps or quotes to real utterances inside `pieces`."""
    inside = [
        u for u in utterances
        if any(float(u.get("end", 0.0)) >= ps - 0.5 and float(u.get("start", 0.0)) <= pe + 0.5 for ps, pe in pieces)
    ]
    if not inside:
        return []

    chosen: List[Dict[str, Any]] = []
    seen_s = set()
    if isinstance(raw_refs, list):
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

    if not chosen:
        # Pick up to 3 representative non-filler lines from inside the pieces
        substantive = [u for u in inside if len(str(u.get("text", "")).split()) >= 3] or inside
        step = max(1, len(substantive) // 3)
        for u in substantive[::step][:3]:
            chosen.append({
                "start": round(float(u.get("start", 0.0)), 2),
                "end": round(float(u.get("end", 0.0)), 2),
                "speaker": str(u.get("speaker", "UNSURE")),
                "text": str(u.get("text", "")),
            })
    return chosen[:5]


_DANGLING_TAIL = {
    "a", "an", "the", "and", "or", "but", "nor", "to", "of", "in", "on", "at",
    "for", "with", "during", "about", "from", "as", "into", "by", "through",
    "is", "was", "are", "were", "be", "being", "been", "has", "have", "had",
    "his", "her", "their", "its", "my", "our", "your", "that", "which", "who",
    "whom", "when", "while", "where", "if", "so", "than", "then",
}


def _make_hook_title(event: str, raw_hook: str = "", max_words: int = 10) -> str:
    """Turn the concrete event (or crisp LLM hook_title) into a clean hook without trailing fragments."""
    src = re.sub(r"\s+", " ", str(raw_hook or "").strip()).rstrip(".,;:")
    if src and 2 <= len(src.split()) <= max_words:
        words = src.split()
    else:
        clean = re.sub(r"\s+", " ", str(event or "").strip()).rstrip(".,;:")
        # Prefer first natural clause if it already forms a clear >=5-word hook
        clause = re.split(r"(?:,\s+(?:and|but|leading|before|while|after)\b|\s+—\s+)", clean, maxsplit=1)[0].rstrip(".,;:")
        if len(clause.split()) >= 5 and len(clause.split()) <= max_words + 2:
            words = clause.split()[:max_words]
        else:
            words = clean.split()
            if len(words) > max_words:
                words = words[:max_words]

    while len(words) > 3 and (
        words[-1].lower().strip(",;:\"'") in _DANGLING_TAIL
        or words[-1].endswith(("'t", "’t", "n't"))
    ):
        words.pop()
    return " ".join(words).rstrip(".,;:")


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
        if item.get("keep") is False:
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
        if total_len > 180.0:
            flags.append("longer than Shorts limit")
        if len(pieces) > 1:
            flags.append("multi_piece_join")

        support = _match_support_lines(item.get("support_lines"), pieces, utterances)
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
            flags=flags,
            hook_title=_make_hook_title(event, raw_hook=str(item.get("hook_title", "") or "")),
        ))

    return kept, dropped


def judge_script_moments(
    timeline: ScriptTimeline,
    preferred_model: Optional[str] = None,
    max_workers: int = 2,
) -> List[Moment]:
    """Run script-based moment discovery & judging across `timeline`."""
    global LAST_JUDGE_STATS
    max_len_s, max_pieces = _read_moments_cfg()
    windows = _build_windows(timeline)
    if not windows:
        LAST_JUDGE_STATS = {"windows": 0, "kept": 0, "dropped": 0}
        return []

    win_inputs: List[Tuple[int, float, float, str]] = []
    for wi, (ws, we) in enumerate(windows):
        txt = format_script_window(timeline.utterances, timeline.scenes, timeline.events, ws, we)
        if txt.strip():
            win_inputs.append((wi, ws, we, txt))

    if not win_inputs:
        LAST_JUDGE_STATS = {"windows": 0, "kept": 0, "dropped": 0}
        return []

    all_kept: List[Moment] = []
    total_dropped = 0
    calls_ok = 0

    def _run_win(item: Tuple[int, float, float, str]) -> Tuple[int, List[Moment], int, bool]:
        wi, ws, we, txt = item
        prompt = JUDGE_PROMPT.format(
            max_pieces=max_pieces,
            max_len=max_len_s,
            win_start=ws,
            win_end=we,
            script_text=txt,
        )
        raw = call_llm_cascade(prompt, preferred_model=preferred_model)
        if not raw:
            return wi, [], 0, False
        kept, drp = _parse_window_moments(raw, timeline.utterances, timeline.scenes, max_len_s, max_pieces)
        return wi, kept, drp, True

    if max_workers <= 1 or len(win_inputs) == 1:
        results = [_run_win(w) for w in win_inputs]
    else:
        results = []
        with ThreadPoolExecutor(max_workers=min(max_workers, len(win_inputs))) as pool:
            futs = [pool.submit(_run_win, w) for w in win_inputs]
            for f in as_completed(futs):
                results.append(f.result())

    results.sort(key=lambda r: r[0])
    for _, kept, drp, ok in results:
        if ok:
            calls_ok += 1
        all_kept.extend(kept)
        total_dropped += drp

    # Deduplicate overlapping moments from adjacent overlapping windows (> 0.50 overlap)
    # Sort by confidence first so the strongest framing survives deduplication
    all_kept.sort(key=lambda m: (-m.confidence, m.pieces[0][0]))
    deduped: List[Moment] = []
    for m in all_kept:
        dup = False
        for existing in deduped:
            if _intervals_overlap_frac(m.pieces, existing.pieces) > 0.50:
                dup = True
                break
        if not dup:
            deduped.append(m)

    # Order output list by confidence descending (confidence is for ordering only, never filtering)
    deduped.sort(key=lambda m: (-m.confidence, m.pieces[0][0]))
    for idx, m in enumerate(deduped, 1):
        m.id = f"m_{idx:03d}"

    LAST_JUDGE_STATS = {
        "windows": len(win_inputs),
        "calls_ok": calls_ok,
        "raw_kept": len(all_kept),
        "dropped": total_dropped,
        "final_kept": len(deduped),
    }
    logger.info(
        f"M3 Judge: {len(deduped)} moments kept across {len(win_inputs)} windows "
        f"(dropped={total_dropped}, deduped={len(all_kept) - len(deduped)})."
    )
    return deduped
