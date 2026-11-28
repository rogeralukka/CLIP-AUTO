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
import logging
from typing import List, Dict, Any, Tuple, Optional

from clipper.llm_cascade import call_llm_cascade, clean_json_response
from .models import Utterance, Scene, SoundEvent

logger = logging.getLogger("clipper.hearing.narrative")

ALLOWED_ROLES = {
    "setup", "question", "answer", "joke", "punchline",
    "reaction", "callback", "complaint", "announcement", "filler"
}

PROMPT_TEMPLATE = """You label a livestream transcript with narrative structure. Use ONLY what is written. Do not invent events.

For every utterance [i], assign exactly one role from:
setup | question | answer | joke | punchline | reaction | callback | complaint | announcement | filler

Then group consecutive utterances into SCENES (same topic/action).
For each scene provide:
- start_time: float (seconds, using the utterance timestamps)
- end_time: float (seconds, using the utterance timestamps)
- summary: one concise sentence describing what happens
- participants: list of speaker names
- mood: brief mood description (e.g., "tense / shock", "humorous banter", "quiet cutscene")

Output strictly valid JSON inside a ```json ``` block with NO reasoning, commentary, or text outside the block:
```json
{{
  "roles": [
    {{"i": 0, "role": "setup"}},
    {{"i": 1, "role": "reaction"}}
  ],
  "scenes": [
    {{
      "start_time": 60.0,
      "end_time": 120.0,
      "summary": "Speed meets an NPC and gets shocked by the response",
      "participants": ["SPEED", "GAME_VOICE_1"],
      "mood": "shock / funny"
    }}
  ]
}}
```

Utterances:
{transcript_lines}
"""


def process_narrative_pass(
    utterances: List[Utterance],
    events: Optional[List[SoundEvent]] = None,
    music_moods: Optional[List[Dict[str, Any]]] = None,
    window_duration_s: float = 180.0,  # 3 minutes
    overlap_s: float = 30.0,
    preferred_model: Optional[str] = None,
) -> List[Scene]:
    """Execute H8 LLM pass over the utterances.
    
    Mutates utterance.role and utterance.music_context in place.
    Returns list of discovered scenes.
    """
    if not utterances:
        return []

    # Attach background music mood context to utterances
    if music_moods:
        for utt in utterances:
            mid_t = (utt.start + utt.end) / 2.0
            for mm in music_moods:
                if mm["start"] <= mid_t <= mm["end"] and mm.get("is_music"):
                    utt.music_context = mm.get("mood")
                    break

    # Determine timeline span
    min_time = min(u.start for u in utterances)
    max_time = max(u.end for u in utterances)

    scenes: List[Scene] = []
    step_s = window_duration_s - overlap_s

    current_start = min_time
    while current_start < max_time:
        current_end = current_start + window_duration_s

        # Find utterances in this window
        window_utts = [
            (idx, u) for idx, u in enumerate(utterances)
            if not (u.end < current_start or u.start > current_end)
        ]

        if not window_utts:
            current_start += step_s
            continue

        # Format transcript lines
        lines = []
        for orig_idx, u in window_utts:
            shown = u.emotion and u.emotion != "neutral" and getattr(u, "emotion_confident", True)
            ev_str = f" ({u.emotion})" if shown else ""
            pros_str = f" [{u.prosody_summary}]" if u.prosody_summary else ""
            lines.append(f"[{orig_idx}] ({u.start:.1f}s-{u.end:.1f}s) {u.speaker} ({u.live_media}): \"{u.text}\"{ev_str}{pros_str}")

        transcript_text = "\n".join(lines)
        prompt = PROMPT_TEMPLATE.format(transcript_lines=transcript_text)

        logger.info(f"Running H8 LLM narrative window {current_start:.1f}s - {current_end:.1f}s ({len(window_utts)} utts)...")
        raw_resp = call_llm_cascade(
            prompt=prompt,
            system_prompt="You label a livestream transcript with narrative structure. Output valid JSON only.",
            preferred_model=preferred_model,
        )

        if raw_resp:
            try:
                parsed = json.loads(clean_json_response(raw_resp))
                # Update utterance roles
                for r_item in parsed.get("roles", []):
                    idx = r_item.get("i")
                    role = str(r_item.get("role", "")).lower().strip()
                    if idx is not None and 0 <= idx < len(utterances) and role in ALLOWED_ROLES:
                        utterances[idx].role = role

                # Add scenes
                for s_item in parsed.get("scenes", []):
                    s_t = float(s_item.get("start_time", current_start))
                    e_t = float(s_item.get("end_time", current_end))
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
            except Exception as e:
                logger.warning(f"Failed to parse LLM narrative JSON: {e}")

        current_start += step_s

    # Deduplicate overlapping scenes
    deduped_scenes = _dedupe_scenes(scenes)
    logger.info(f"H8 produced {len(deduped_scenes)} scenes.")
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
