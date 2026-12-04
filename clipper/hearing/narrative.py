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
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Tuple, Optional

from clipper.llm_cascade import call_llm_cascade, call_groq, clean_json_response, get_last_call_meta
from .models import Utterance, Scene, SoundEvent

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

    def _run_batch(batch_idx: int, window_utts: List[Tuple[int, Utterance]]) -> Tuple[int, Optional[Dict[str, Any]], Dict[str, Any]]:
        if batch_idx > 0 and max_workers > 1:
            time.sleep(0.6 * (batch_idx % max_workers))
        w_start = window_utts[0][1].start
        w_end = window_utts[-1][1].end

        lines = []
        for orig_idx, u in window_utts:
            shown = u.emotion and u.emotion != "neutral" and getattr(u, "emotion_confident", True)
            ev_str = f" ({u.emotion})" if shown else ""
            pros_str = f" [{u.prosody_summary}]" if u.prosody_summary else ""
            lines.append(f"[{orig_idx} {u.start:.1f}-{u.end:.1f} {u.speaker}] {u.text}{ev_str}{pros_str}")

        transcript_text = "\n".join(lines)
        prompt = PROMPT_TEMPLATE.format(transcript_lines=transcript_text)
        sys_msg = "Label livestream transcript roles and scenes. Output valid JSON only."

        logger.info(f"Running H8 batch {batch_idx+1}/{len(batches)}: {w_start:.1f}s - {w_end:.1f}s ({len(window_utts)} utts)...")

        parsed = None
        all_retries: List[str] = []
        final_meta: Dict[str, Any] = {}

        # First call uses cloud auto cascade (skipping slow 120s local ollama during batching);
        # if rate-limited, brief backoff and retry Groq directly.
        for attempt_idx in range(4):
            if attempt_idx == 1:
                time.sleep(5.0)
            elif attempt_idx >= 2:
                time.sleep(10.0)
            t_c = time.perf_counter()
            if attempt_idx == 0:
                raw_resp = call_llm_cascade(
                    prompt=prompt,
                    system_prompt=sys_msg,
                    timeout=1.0,  # don't stall 25s on local ollama inside cloud batch
                    preferred_model=model_choice,
                )
            else:
                raw_resp = call_groq(prompt=prompt, system_prompt=sys_msg, timeout=20.0)
            meta = get_last_call_meta()
            all_retries.extend(meta.get("retries", []))
            if not raw_resp:
                continue
            try:
                parsed = json.loads(clean_json_response(raw_resp))
                final_meta = {
                    "batch": batch_idx + 1,
                    "start_s": round(w_start, 1),
                    "end_s": round(w_end, 1),
                    "num_utts": len(window_utts),
                    "provider": meta.get("provider") or model_choice,
                    "latency_s": meta.get("latency_s") or round(time.perf_counter() - t_c, 2),
                    "retries": all_retries,
                    "prompt_tokens": meta.get("prompt_tokens", 0),
                    "completion_tokens": meta.get("completion_tokens", 0),
                    "total_tokens": meta.get("total_tokens", 0),
                    "parsed_ok": True,
                }
                break
            except Exception as e:
                all_retries.append(f"json_parse_err({meta.get('provider')}): {e}")
                logger.warning(f"H8 batch {batch_idx+1} JSON parse failed on {meta.get('provider')}: {e}")

        if parsed is None:
            final_meta = {
                "batch": batch_idx + 1,
                "start_s": round(w_start, 1),
                "end_s": round(w_end, 1),
                "num_utts": len(window_utts),
                "provider": "failed",
                "latency_s": 0.0,
                "retries": all_retries,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "parsed_ok": False,
            }

        return batch_idx, parsed, final_meta

    results_by_idx: Dict[int, Optional[Dict[str, Any]]] = {}
    call_logs: List[Dict[str, Any]] = []

    workers = min(max_workers, max(1, len(batches)))
    if workers == 1:
        for b_i, b_utts in enumerate(batches):
            idx, parsed, meta = _run_batch(b_i, b_utts)
            results_by_idx[idx] = parsed
            call_logs.append(meta)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_batch, b_i, b_utts) for b_i, b_utts in enumerate(batches)]
            for fut in as_completed(futs):
                idx, parsed, meta = fut.result()
                results_by_idx[idx] = parsed
                call_logs.append(meta)

    call_logs.sort(key=lambda x: x["batch"])
    scenes: List[Scene] = []

    for b_i in range(len(batches)):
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
    LAST_NARRATIVE_STATS = {
        "num_calls": len(call_logs),
        "wall_seconds": wall_s,
        "total_prompt_tokens": sum(c["prompt_tokens"] for c in call_logs),
        "total_completion_tokens": sum(c["completion_tokens"] for c in call_logs),
        "total_tokens": sum(c["total_tokens"] for c in call_logs),
        "calls": call_logs,
    }
    logger.info(
        f"H8 produced {len(deduped_scenes)} scenes in {wall_s:.2f}s across {len(call_logs)} parallel calls "
        f"(tokens: prompt={LAST_NARRATIVE_STATS['total_prompt_tokens']}, comp={LAST_NARRATIVE_STATS['total_completion_tokens']})."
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
        else:
            merged.append(curr)

    return merged
