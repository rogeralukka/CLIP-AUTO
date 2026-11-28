"""Karaoke ASS subtitle generation with presets and Windows path escaping."""
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("clipper.captions")

DEFAULT_PRESET: Dict[str, Any] = {
    "name": "classic_yellow",
    "font_name": "Arial Black",
    "font_size": 66,
    "primary_colour": "&H0000FFFF",     # Yellow fill in ASS BGR (&HAABBGGRR)
    "secondary_colour": "&H00FFFFFF",   # Base white text before highlight
    "outline_colour": "&H00000000",     # Black outline
    "back_colour": "&H96000000",        # Translucent black shadow
    "bold": -1,
    "italic": 0,
    "outline": 5,
    "shadow": 2,
    "alignment": 2,                     # 2 = Bottom Center
    "margin_l": 60,
    "margin_r": 60,
    "margin_v": 520,                    # Centered in vertical safe zone
    "max_words_per_line": 5,
    "gap_break_seconds": 0.6,
}


def load_preset(preset_name_or_path: Optional[str] = None) -> Dict[str, Any]:
    """Load a caption preset by name from presets/ or from a custom file path."""
    preset = dict(DEFAULT_PRESET)
    if not preset_name_or_path:
        return preset

    # Check if exact file path
    if os.path.isfile(preset_name_or_path):
        with open(preset_name_or_path, "r", encoding="utf-8") as f:
            preset.update(json.load(f))
        return preset

    # Check in presets directory
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    clean_name = preset_name_or_path
    if not clean_name.endswith(".json"):
        clean_name += ".json"
    preset_path = os.path.join(base_dir, "presets", clean_name)

    if os.path.isfile(preset_path):
        with open(preset_path, "r", encoding="utf-8") as f:
            preset.update(json.load(f))
        logger.info(f"Loaded caption preset '{preset_name_or_path}' from {preset_path}")
    else:
        logger.warning(
            f"Preset '{preset_name_or_path}' not found at {preset_path}. Using classic_yellow default."
        )

    return preset


def fmt_ts(seconds: float) -> str:
    """Format seconds into ASS timestamp format: H:MM:SS.cs"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


_FILLER = {
    "yeah", "yea", "yes", "no", "okay", "ok", "so", "um", "uh", "uhh", "umm", "like", "right",
    "oh", "ah", "and", "but", "the", "a", "i", "it", "is", "was", "well", "hmm", "mm", "huh",
    "you", "know", "just", "that", "this", "bro", "dude", "man", "here", "there",
}


def extract_hook_phrase(words: List[Tuple[float, float, str]], max_words: int = 8) -> str:
    """Pick a short, punchy line actually said in the clip to use as the hook.

    Returns "" when nothing in the clip is worth putting on screen; a blank hook is better
    than "Yeah". Only real transcript words are used, never invented text.
    """
    if not words:
        return ""
    # Split into sentences / thoughts on punctuation and pauses
    sentences: List[List[Tuple[float, float, str]]] = []
    cur: List[Tuple[float, float, str]] = []
    for i, w in enumerate(words):
        if not w[2].strip():
            continue
        if cur and (w[0] - cur[-1][1] >= 0.6):
            sentences.append(cur)
            cur = []
        cur.append(w)
        if w[2].strip().endswith((".", "!", "?")):
            sentences.append(cur)
            cur = []
    if cur:
        sentences.append(cur)

    best, best_score = "", 0.0
    # A long run-on line still offers its opening words as a candidate
    sentences = [snt if len(snt) <= max_words else snt[:max_words] for snt in sentences]
    for sent in sentences:
        toks = [t[2].strip() for t in sent]
        clean = [re.sub(r"[^\w']", "", t).lower() for t in toks]
        content = [c for c in clean if c and c not in _FILLER]
        if len(toks) < 3 or len(toks) > max_words or len(content) < 2:
            continue
        # "What What What What is" / "yo yo yo yo" are not hooks
        if len(set(c for c in clean if c)) < 0.6 * len([c for c in clean if c]):
            continue
        score = len(content) * 0.6
        text = " ".join(toks)
        if "!" in text:
            score += 1.5
        if "?" in text:
            score += 0.8
        if any(c.startswith("haha") or c in ("lol", "lmao", "what", "wait", "no") for c in clean):
            score += 0.6
        # earlier lines make better hooks (they set up the clip)
        score -= 0.02 * sent[0][0]
        if score > best_score:
            best_score, best = score, text
    best = best.strip().rstrip(",.")
    return best if best_score >= 2.0 else ""


def wrap_hook(text: str, max_chars: int = 16, custom_fs: bool = False) -> str:
    """Break the hook into lines that fit a 1080px-wide frame (ASS here does not auto-wrap).

    Long hooks also get a smaller font so three lines never cover the video.
    """
    import textwrap
    lines = textwrap.wrap(text.upper().strip(), width=max_chars) or [""]
    size = ""
    if len(lines) > 2:
        lines = textwrap.wrap(text.upper().strip(), width=22)[:3]
        if not custom_fs:
            size = r"{\fs56}"
    return size + r"\N".join(lines)


def build_ass_header(preset: Dict[str, Any], hook_margin_v: int = 240, caption_glow: bool = True) -> str:
    """Generate ASS script header with Cap and Hook style definitions."""
    back_colour = preset.get('back_colour', '&H4000D0FF') if caption_glow else '&H96000000'
    shadow_depth = preset.get('shadow', 2) if caption_glow else 1

    style_line = (
        f"Style: Cap,{preset['font_name']},{preset['font_size']},"
        f"{preset['primary_colour']},{preset['secondary_colour']},"
        f"{preset['outline_colour']},{back_colour},"
        f"{preset['bold']},{preset['italic']},0,0,100,100,1,0,1,"
        f"{preset['outline']},{shadow_depth},{preset['alignment']},"
        f"{preset['margin_l']},{preset['margin_r']},{preset['margin_v']},1"
    )

    hook_style_line = (
        f"Style: Hook,Arial Black,72,&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,"
        f"-1,0,0,0,100,100,1,0,1,6,3,8,80,80,{hook_margin_v},1"
    )

    return f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
{style_line}
{hook_style_line}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def make_ass(
    words: List[Tuple[float, float, str]],
    output_path: str,
    preset: Optional[Dict[str, Any]] = None,
    max_words: Optional[int] = None,
    gap_break: Optional[float] = None,
    layout: str = "auto",
    hook_title: Optional[str] = None,
    hook_duration: float = 2.5,
    hook_x: Optional[int] = None,
    hook_y: Optional[int] = None,
    hook_font_size: Optional[int] = None,
    caption_y: Optional[int] = None,
    caption_x: Optional[int] = None,
    font_size: Optional[int] = None,
    caption_glow: bool = True,
    emojis: bool = True,
) -> str:
    """Create a word-by-word karaoke ASS subtitle file with optional hook title card.

    Args:
        words: List of (start_sec, end_sec, text) tuples.
        output_path: Path where the .ass file will be saved.
        preset: Styling dictionary (or loaded default).
        max_words: Override max words per subtitle card.
        gap_break: Override silence duration threshold to start a new subtitle card.
        layout: Vertical video layout ('split', 'gameplay', 'face', or 'auto').
        hook_title: Big bold hook text displayed for first hook_duration seconds.
        hook_duration: Duration to display hook title (default 2.5s).
        caption_y: Vertical centre of the captions in the 1080x1920 frame. For cam + game
            layouts this is the border between the sections; for a single picture just below
            the middle. None keeps the old bottom-band position.
        emojis: Also plan emoji pictures (written next to the .ass as <name>.emoji.json).
    """
    if preset is None:
        preset = dict(DEFAULT_PRESET)
    else:
        preset = dict(preset)
    if font_size is not None and int(font_size) > 0:
        preset["font_size"] = int(font_size)

    # Adjust vertical margin based on layout to avoid overlapping facecam
    if layout in ("split", "duo"):
        # Split = 192px band / cam 768 / game 768 / 192px band: captions in the bottom band,
        # hook in the top band, so neither covers the cam or the gameplay
        preset["margin_v"] = preset.get("split_margin_v", 52)
        hook_margin_v = 36
    else:
        if layout == "gameplay":
            preset["margin_v"] = preset.get("gameplay_margin_v", 480)
        hook_margin_v = 240  # Top safe area

    limit_words = max_words if max_words is not None else preset.get("max_words_per_line", 5)
    gap_limit = gap_break if gap_break is not None else preset.get("gap_break_seconds", 0.6)
    # Keep each caption line inside the 1080px frame (no auto-wrap) and break at sentence ends
    max_chars = int(preset.get("max_chars_per_line", 22))

    groups: List[List[Tuple[float, float, str]]] = []
    cur: List[Tuple[float, float, str]] = []

    for w in words:
        start_t, end_t, text = w
        clean_text = text.strip()
        if not clean_text:
            continue

        cur_chars = sum(len(c[2]) + 1 for c in cur)
        ends_sentence = bool(cur) and cur[-1][2].endswith((".", "!", "?"))
        if cur and (len(cur) >= limit_words or (start_t - cur[-1][1]) > gap_limit
                    or cur_chars + len(clean_text) > max_chars or ends_sentence):
            groups.append(cur)
            cur = []
        cur.append((start_t, end_t, clean_text))

    if cur:
        groups.append(cur)

    lines: List[str] = []

    # Insert hook title banner if provided
    final_hook = hook_title if hook_title is not None else extract_hook_phrase(words)
    if final_hook and final_hook.strip():
        pos_tag = ""
        if hook_y is not None:
            hx = int(hook_x) if hook_x is not None else 540
            hy = int(hook_y)
            pos_tag = r"{\an5\pos(%d,%d)}" % (hx, hy)
        fs_tag = (r"{\fs%d}" % int(hook_font_size)) if hook_font_size else ""
        lines.append(
            f"Dialogue: 1,0:00:00.00,{fmt_ts(hook_duration)},Hook,,0,0,0,,{pos_tag}{fs_tag}{wrap_hook(final_hook.strip(), custom_fs=bool(fs_tag))}"
        )

    for g in groups:
        # Build {\kf<cs>} tag for each word
        card_text = " ".join(
            r"{\kf%d}%s" % (max(1, int(round((e - s) * 100))), t.upper())
            for s, e, t in g
        )
        if caption_y is not None:
            pos_x = int(caption_x) if caption_x is not None else 540
            card_text = r"{\an5\pos(%d,%d)}" % (pos_x, int(caption_y)) + card_text
        lines.append(f"Dialogue: 0,{fmt_ts(g[0][0])},{fmt_ts(g[-1][1])},Cap,,0,0,0,,{card_text}")

    content = build_ass_header(preset, hook_margin_v=hook_margin_v, caption_glow=caption_glow) + "\n".join(lines) + "\n"

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8-sig") as f:
        f.write(content)

    _write_emoji_plan(output_path, groups if emojis else [], caption_y, caption_x)

    logger.info(f"Generated ASS subtitles with hook ('{final_hook}'): {output_path}")
    return os.path.abspath(output_path)


def _write_emoji_plan(ass_path: str, groups, caption_y: Optional[int], caption_x: Optional[int] = None) -> None:
    """Pick emoji for some caption cards and save the plan beside the .ass (always rewritten,
    so an old plan never leaks into a re-render)."""
    from .emoji import plan_emoji_events
    # Emoji sit just above the caption line (caption centre minus ~135 px)
    anchor_y = int(caption_y) if caption_y is not None else 1500
    anchor_x = int(caption_x) if caption_x is not None else 540
    events = [
        {
            "start": s,
            "end": e,
            "emoji": emo,
            "path": path,
            "y": max(0, anchor_y - 135 - 75),
            "x": max(0, min(1080 - 150, anchor_x - 75)),
        }
        for s, e, emo, path in (plan_emoji_events(groups) if groups else [])
    ]
    side = os.path.splitext(ass_path)[0] + ".emoji.json"
    with open(side, "w", encoding="utf-8") as f:
        json.dump(events, f)


def escape_ffmpeg_ass_path(ass_path: str) -> str:
    """Safely escape an ASS file path for FFmpeg's -vf filtergraph on Windows.

    Windows paths often contain drive letters (C:) and spaces (e.g., 'CLIP AUTO').
    FFmpeg's filter parser treats colons as filter option delimiters and backslashes
    as escape characters. This function ensures FFmpeg parses the filename correctly.
    """
    abs_path = os.path.abspath(ass_path)
    # 1. Replace backslashes with forward slashes
    forward_path = abs_path.replace("\\", "/")
    # 2. Escape the drive colon (e.g. C: -> C\:)
    escaped_colon = forward_path.replace(":", r"\:")
    # 3. Escape single quotes if any
    escaped = escaped_colon.replace("'", r"\'")
    return escaped
