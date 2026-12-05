"""H8 Utterance Narrative Roles and Scene Grouping.

Processes utterances in ~3-minute windows with overlap using call_llm_cascade.
Assigns roles:
setup | question | answer | joke | punchline | reaction | callback | complaint | announcement | filler
Groups utterances into coherent scenes with summaries, participants, and moods.
Strictly adheres to:
- Output valid JSON only
- Grounding in provided transcripts and audio events (no hallucinations)
"""
from __future__ import annotations

import json
import time
import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Tuple, Optional

from clipper.llm_cascade import (
    call_llm_cascade,
    clean_json_response,
    get_last_call_meta,
    get_rate_limiter,
)
from .models import Utterance, Scene, SoundEvent, emotion_energy_label

logger = logging.getLogger("clipper.hearing.narrative")

LAST_NARRATIVE_STATS: Dict[str, Any] = {}

ALLOWED_ROLES = {
    "setup", "question", "answer", "joke", "punchline",
    "reaction", "callback", "complaint", "announcement", "filler"
}

PROMPT_TEMPLATE = """Label this livestream transcript with narrative roles and scenes. Use ONLY what is written.

Roles (label all meaningful non-filler lines; omit pure filler): setup | question | answer | joke | punchline | reaction | callback | complaint | announcement
Scenes: group consecutive utterances into 3-6 coherent scenes (start_time, end_time, summary, participants, mood).

Output valid JSON only (must include non-empty "roles" and "scenes"):
```json
{{
  "roles": {{"0": "setup", "1": "reaction"}},
  "scenes": [
    {{
      "start_time": 60.0,
      "end_time": 120.0,
      "summary": "Speed meets an NPC and gets shocked by the response",
      "participants": ["SPEED", "VOICE_A"],
      "mood": "shock / funny"
    }}
  ]
}}
```

Lines:
{transcript_lines}
"""


def _partition_non_overlapping_windows(
    utterances: List[Utterance],
    target_window_s: float = 480.0,
    min_window_s: float = 300.0,
    max_window_s: float = 600.0,
    max_utts: int = 90,
) -> List[List[Tuple[int, Utterance]]]:
    """Partition utterances into non-overlapping batches cut at natural pauses.

    No utterance is sent twice. Each batch tries to cut at the largest silence
    gap once it reaches min_window_s, before exceeding max_window_s or max_utts.
    """
    if not utterances:
        return []

    indexed = sorted(enumerate(utterances), key=lambda p: p[1].start)
    batches: List[List[Tuple[int, Utterance]]] = []
    n = len(indexed)
    start_i = 0

    while start_i < n:
        win_start_t = indexed[start_i][1].start
        end_i = start_i
        best_cut_i = None
        best_gap = -1.0

        while end_i < n:
            cur_u = indexed[end_i][1]
            span = cur_u.end - win_start_t
            count = end_i - start_i + 1

            if end_i > start_i:
                prev_u = indexed[end_i - 1][1]
                gap = max(0.0, cur_u.start - prev_u.end)
                if span >= min_window_s and gap >= best_gap:
                    best_gap = gap
                    best_cut_i = end_i  # cut BEFORE end_i

            if (span >= target_window_s and best_cut_i is not None) or span >= max_window_s or count >= max_utts:
                cut = best_cut_i if (best_cut_i is not None and best_cut_i > start_i) else (end_i + 1 if count < max_utts else end_i)
                if cut <= start_i:
                    cut = start_i + 1
                batches.append(indexed[start_i:cut])
                start_i = cut
                break

            end_i += 1
        else:
            batches.append(indexed[start_i:n])
            break

    return batches


def process_narrative_pass(
    utterances: List[Utterance],
    events: Optional[List[SoundEvent]] = None,
    music_moods: Optional[List[Dict[str, Any]]] = None,
    window_duration_s: float = 540.0,
    overlap_s: float = 0.0,
    preferred_model: Optional[str] = None,
    max_workers: int = 2,
) -> List[Scene]:
    """Execute H8 LLM pass over the utterances in parallel non-overlapping batches.

    Mutates utterance.role and utterance.music_context in place.
    Returns list of discovered scenes.
    """
    global LAST_NARRATIVE_STATS
    if not utterances:
        LAST_NARRATIVE_STATS = {"num_calls": 0, "calls": [], "wall_seconds": 0.0}
        return []

    t_pass_start = time.perf_counter()

    # Attach background music mood context to utterances
    if music_moods:
        for utt in utterances:
            mid_t = (utt.start + utt.end) / 2.0
            for mm in music_moods:
                if mm["start"] <= mid_t <= mm["end"] and mm.get("is_music"):
                    utt.music_context = mm.get("mood")
                    break

    batches = _partition_non_overlapping_windows(
        utterances,
        target_window_s=window_duration_s,
        min_window_s=max(120.0, window_duration_s * 0.65),
        max_window_s=max(window_duration_s + 180.0, 720.0),
        max_utts=85,
    )

    # Default to fast cloud auto cascade unless explicitly overridden
    model_choice = preferred_model or "auto"

    def _run_batch(batch_idx: int, window_utts: List[Tuple[int, Utterance]], attempt: int) -> Tuple[int, Optional[Dict[str, Any]], Dict[str, Any]]:
        w_start = window_utts[0][1].start
        w_end = window_utts[-1][1].end

        lines = []
        for orig_idx, u in window_utts:
            shown = u.emotion and u.emotion != "neutral" and getattr(u, "emotion_confident", True)
            energy = emotion_energy_label(u.emotion) if shown else None
            ev_str = f" ({energy})" if energy else ""
            pros_str = f" [{u.prosody_summary}]" if u.prosody_summary else ""
            lines.append(f"[{orig_idx} {u.start:.1f}-{u.end:.1f} {u.speaker}] {u.text}{ev_str}{pros_str}")

        transcript_text = "\n".join(lines)
        prompt = PROMPT_TEMPLATE.format(transcript_lines=transcript_text)
        sys_msg = "Label livestream transcript roles and scenes. Output valid JSON only."

        logger.info(
            f"Running H8 batch {batch_idx+1}/{len(batches)} (attempt {attempt+1}): "
            f"{w_start:.1f}s - {w_end:.1f}s ({len(window_utts)} utts)..."
        )

        parsed = None
        t_c = time.perf_counter()
        # Allow local Ollama fallback once a batch has been requeued (>= 2 attempts)
        ollama_timeout = 60.0 if attempt >= 2 else 1.0
        raw_resp = call_llm_cascade(
            prompt=prompt,
            system_prompt=sys_msg,
            timeout=ollama_timeout,
            preferred_model=model_choice,
        )
        meta = get_last_call_meta()
        retries = list(meta.get("retries", []))

        if raw_resp:
            try:
                parsed = json.loads(clean_json_response(raw_resp))
            except Exception as e:
                retries.append(f"json_parse_err({meta.get('provider')}): {e}")
                logger.warning(f"H8 batch {batch_idx+1} JSON parse failed on {meta.get('provider')}: {e}")
                parsed = None

        call_meta = {
            "batch": batch_idx + 1,
            "start_s": round(w_start, 1),
            "end_s": round(w_end, 1),
            "num_utts": len(window_utts),
            "provider": (meta.get("provider") or model_choice) if parsed is not None else "failed",
            "latency_s": (meta.get("latency_s") or round(time.perf_counter() - t_c, 2)) if parsed is not None else 0.0,
            "retries": retries,
            "prompt_tokens": meta.get("prompt_tokens", 0) if parsed is not None else 0,
            "completion_tokens": meta.get("completion_tokens", 0) if parsed is not None else 0,
            "total_tokens": meta.get("total_tokens", 0) if parsed is not None else 0,
            "parsed_ok": parsed is not None,
            "fallback": False,
        }
        return batch_idx, parsed, call_meta

    def _rule_based_fallback(window_utts: List[Tuple[int, Utterance]]) -> Scene:
        w_start = window_utts[0][1].start
        w_end = window_utts[-1][1].end
        seen_spks = []
        for _, u in window_utts:
            if u.speaker not in seen_spks:
                seen_spks.append(u.speaker)
        sample_txt = " / ".join(u.text.strip()[:45] for _, u in window_utts[:3] if u.text.strip())
        return Scene(
            start=round(w_start, 2),
            end=round(w_end, 2),
            summary=f"Auto fallback segment ({', '.join(seen_spks[:4])}): {sample_txt}",
            participants=seen_spks,
            mood="neutral",
            fallback=True,
        )

    results_by_idx: Dict[int, Optional[Dict[str, Any]]] = {}
    fallback_scenes_by_idx: Dict[int, Scene] = {}
    retries_by_idx: Dict[int, List[str]] = {i: [] for i in range(len(batches))}
    meta_by_idx: Dict[int, Dict[str, Any]] = {}

    limiter = get_rate_limiter()
    pending = deque((b_i, b_utts, 0) for b_i, b_utts in enumerate(batches))
    max_attempts = 5
    cur_workers = min(max_workers, max(1, len(batches)))

    while pending:
        # Never run > 1 concurrent worker per provider once any 429 has arrived
        if limiter.any_429():
            cur_workers = 1

        wave_items = []
        wave_size = min(cur_workers, len(pending))
        for _ in range(wave_size):
            wave_items.append(pending.popleft())

        if len(wave_items) == 1:
            wave_results = [_run_batch(wave_items[0][0], wave_items[0][1], wave_items[0][2])]
            wave_attempts = {wave_items[0][0]: wave_items[0][2]}
        else:
            wave_attempts = {it[0]: it[2] for it in wave_items}
            with ThreadPoolExecutor(max_workers=len(wave_items)) as pool:
                futs = [pool.submit(_run_batch, it[0], it[1], it[2]) for it in wave_items]
                wave_results = [fut.result() for fut in as_completed(futs)]

        for b_i, parsed, c_meta in wave_results:
            retries_by_idx[b_i].extend(c_meta.get("retries", []))
            if any("429" in str(r) for r in c_meta.get("retries", [])) or limiter.any_429():
                cur_workers = 1

            if parsed is not None:
                results_by_idx[b_i] = parsed
                c_meta["retries"] = list(retries_by_idx[b_i])
                c_meta["fallback"] = False
                meta_by_idx[b_i] = c_meta
            else:
                att = wave_attempts[b_i]
                if att + 1 < max_attempts:
                    # Never drop: requeue at the end and try again cleanly
                    logger.warning(f"H8 batch {b_i+1} requeued at end (next attempt {att+2}/{max_attempts})")
                    pending.append((b_i, batches[b_i], att + 1))
                else:
                    # Exhausted all attempts -> explicit rule-based fallback scene
                    fb_scene = _rule_based_fallback(batches[b_i])
                    fallback_scenes_by_idx[b_i] = fb_scene
                    c_meta["provider"] = "rule_fallback"
                    c_meta["retries"] = list(retries_by_idx[b_i])
                    c_meta["fallback"] = True
                    c_meta["parsed_ok"] = False
                    meta_by_idx[b_i] = c_meta

        # Brief backoff before retrying requeued items when rate limited
        if pending and all(it[2] > 0 for it in pending):
            time.sleep(2.0)

    call_logs = [meta_by_idx[i] for i in range(len(batches)) if i in meta_by_idx]
    scenes: List[Scene] = []

    for b_i in range(len(batches)):
        if b_i in fallback_scenes_by_idx:
            scenes.append(fallback_scenes_by_idx[b_i])
            continue
        parsed = results_by_idx.get(b_i)
        if not parsed:
            continue
        w_start = batches[b_i][0][1].start
        w_end = batches[b_i][-1][1].end
        roles_obj = parsed.get("roles", {})
        if isinstance(roles_obj, dict):
            for k, v in roles_obj.items():
                try:
                    idx = int(k)
                    role = str(v or "").lower().strip()
                    if 0 <= idx < len(utterances) and role in ALLOWED_ROLES:
                        utterances[idx].role = role
                except Exception:
                    pass
        elif isinstance(roles_obj, list):
            for r_item in roles_obj:
                if not isinstance(r_item, dict):
                    continue
                idx = r_item.get("i")
                role = str(r_item.get("role", "")).lower().strip()
                if idx is not None and 0 <= idx < len(utterances) and role in ALLOWED_ROLES:
                    utterances[idx].role = role

        for s_item in parsed.get("scenes", []):
            s_t = float(s_item.get("start_time", w_start))
            e_t = float(s_item.get("end_time", w_end))
            summ = str(s_item.get("summary", "")).strip()
            parts = [str(p) for p in s_item.get("participants", [])]
            mood = str(s_item.get("mood", "neutral")).strip()
            if summ:
                scenes.append(Scene(
                    start=round(s_t, 2),
                    end=round(e_t, 2),
                    summary=summ,
                    participants=parts,
                    mood=mood,
                ))

    deduped_scenes = _dedupe_scenes(scenes)
    wall_s = round(time.perf_counter() - t_pass_start, 2)
    fallback_count = sum(1 for c in call_logs if c.get("fallback"))
    LAST_NARRATIVE_STATS = {
        "num_calls": len(call_logs),
        "fallback_batches": fallback_count,
        "wall_seconds": wall_s,
        "total_prompt_tokens": sum(c["prompt_tokens"] for c in call_logs),
        "total_completion_tokens": sum(c["completion_tokens"] for c in call_logs),
        "total_tokens": sum(c["total_tokens"] for c in call_logs),
        "calls": call_logs,
    }
    logger.info(
        f"H8 produced {len(deduped_scenes)} scenes in {wall_s:.2f}s across {len(call_logs)} calls "
        f"(fallbacks={fallback_count}, tokens: prompt={LAST_NARRATIVE_STATS['total_prompt_tokens']}, comp={LAST_NARRATIVE_STATS['total_completion_tokens']})."
    )
    return deduped_scenes


def _dedupe_scenes(scenes: List[Scene], overlap_threshold: float = 0.60) -> List[Scene]:
    """Merge or filter heavily overlapping scenes."""
    if not scenes:
        return []
    sorted_s = sorted(scenes, key=lambda s: s.start)
    merged: List[Scene] = [sorted_s[0]]

    for curr in sorted_s[1:]:
        prev = merged[-1]
        ov = max(0.0, min(prev.end, curr.end) - max(prev.start, curr.start))
        min_len = min(prev.end - prev.start, curr.end - curr.start)
        if min_len > 0 and (ov / min_len) >= overlap_threshold:
            # Overlapping heavily: keep longer or combine participants
            prev.end = max(prev.end, curr.end)
            prev.participants = list(set(prev.participants + curr.participants))
            prev.fallback = bool(prev.fallback or curr.fallback)
        else:
            merged.append(curr)

    return merged
