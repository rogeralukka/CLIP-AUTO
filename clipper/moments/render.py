"""Render M3 moments using the existing cutter and karaoke captions pipeline."""
from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple

from clipper.captions import make_ass
from clipper.cutter import cut_rough_clip, render_vertical_clip
from clipper.utils import get_ffmpeg_path
from .models import Moment

logger = logging.getLogger("clipper.moments.render")


def _slugify(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", str(text or "").strip()).strip("_").lower()
    return (s[:max_len] or "moment").rstrip("_")


def _resolve_ffprobe() -> str:
    ffmpeg_bin = get_ffmpeg_path() or "ffmpeg"
    cand = os.path.join(os.path.dirname(ffmpeg_bin), "ffprobe" + (".exe" if ffmpeg_bin.lower().endswith(".exe") else ""))
    if os.path.isfile(cand):
        return cand
    return shutil.which("ffprobe") or "ffprobe"


def _ensure_audio_stream(rough_path: str, silence_out: str) -> Tuple[str, Optional[str]]:
    """If a real video clip lacks an audio track (e.g. muted M2 test slices), mux silent AAC audio."""
    ffprobe_bin = _resolve_ffprobe()
    ffmpeg_bin = get_ffmpeg_path() or "ffmpeg"
    try:
        res = subprocess.run(
            [ffprobe_bin, "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", rough_path],
            capture_output=True, text=True, timeout=10,
        )
        if res.returncode != 0:
            return rough_path, None
        types = {line.strip() for line in res.stdout.splitlines() if line.strip()}
        if "video" not in types or "audio" in types:
            return rough_path, None
    except Exception:
        return rough_path, None

    cmd = [
        ffmpeg_bin, "-y", "-i", rough_path,
        "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest",
        silence_out,
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return silence_out, silence_out


def _concat_pieces(
    piece_paths: List[str],
    output_path: str,
    use_cpu: bool = False,
) -> str:
    """Concatenate 2-3 rough piece cuts into one continuous rough clip."""
    if len(piece_paths) == 1:
        return piece_paths[0]
    ffmpeg_bin = get_ffmpeg_path() or "ffmpeg"
    list_file = output_path + ".concat.txt"
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(list_file, "w", encoding="utf-8") as f:
        for p in piece_paths:
            esc = os.path.abspath(p).replace("\\", "/").replace("'", "'\\''")
            f.write(f"file '{esc}'\n")
    try:
        cmd = [
            ffmpeg_bin, "-y", "-f", "concat", "-safe", "0",
            "-i", os.path.abspath(list_file),
            "-c", "copy", "-movflags", "+faststart",
            os.path.abspath(output_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            v_enc = "libx264" if use_cpu else "h264_nvenc"
            cmd2 = [
                ffmpeg_bin, "-y", "-f", "concat", "-safe", "0",
                "-i", os.path.abspath(list_file),
                "-c:v", v_enc, "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                os.path.abspath(output_path),
            ]
            subprocess.run(cmd2, check=True)
    finally:
        if os.path.isfile(list_file):
            try:
                os.remove(list_file)
            except Exception:
                pass
    return os.path.abspath(output_path)


def build_relative_caption_words(
    moment: Moment,
    utterances: List[Dict[str, Any]],
) -> List[Tuple[float, float, str]]:
    """Map utterances inside `moment.pieces` to piece-concatenated relative word timestamps."""
    words: List[Tuple[float, float, str]] = []
    offset = 0.0
    for ps, pe in moment.pieces:
        p_dur = max(0.0, pe - ps)
        for u in utterances:
            spk_up = str(u.get("speaker", "") or "").upper()
            if spk_up in ("SONG", "RADIO") or spk_up.startswith(("SONG_", "RADIO_")):
                continue
            us = float(u.get("start", 0.0))
            ue = float(u.get("end", us))
            if ue <= ps or us >= pe:
                continue
            cs = max(ps, us)
            ce = min(pe, ue)
            toks = [w for w in str(u.get("text", "")).split() if w]
            if not toks or ce <= cs:
                continue
            w_weights = [max(len(t), 1) for t in toks]
            tot_w = max(sum(w_weights), 1)
            cur = cs
            for idx, (tok, wt) in enumerate(zip(toks, w_weights)):
                nxt = ce if idx == len(toks) - 1 else (cur + (ce - cs) * (wt / tot_w))
                words.append((round(offset + (cur - ps), 3), round(offset + (nxt - ps), 3), tok))
                cur = nxt
        offset += p_dur
    return words


def render_moment_clip(
    moment: Moment,
    source_video: str,
    utterances: List[Dict[str, Any]],
    output_dir: str,
    use_cpu: bool = False,
) -> str:
    """Cut `moment.pieces`, attach script captions + event hook title, and render 9:16 video."""
    os.makedirs(output_dir, exist_ok=True)
    slug = _slugify(moment.event)
    base_name = f"{moment.id}_{slug}"
    tmp_dir = os.path.join(output_dir, "_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    piece_paths: List[str] = []
    extra_temps: List[str] = []
    try:
        for pi, (ps, pe) in enumerate(moment.pieces):
            p_out = os.path.join(tmp_dir, f"{base_name}_p{pi}.mp4")
            cut_rough_clip(source_video, ps, pe, p_out, use_cpu=use_cpu)
            piece_paths.append(p_out)

        if len(piece_paths) == 1:
            rough_path = piece_paths[0]
        else:
            rough_path = _concat_pieces(piece_paths, os.path.join(tmp_dir, f"{base_name}_joined.mp4"), use_cpu=use_cpu)
            extra_temps.append(rough_path)

        rough_path, silence_tmp = _ensure_audio_stream(rough_path, os.path.join(tmp_dir, f"{base_name}_av.mp4"))
        if silence_tmp:
            extra_temps.append(silence_tmp)

        words = build_relative_caption_words(moment, utterances)
        ass_path = os.path.join(tmp_dir, f"{base_name}.ass")
        hook = moment.hook_title or moment.event
        make_ass(words=words, output_path=ass_path, hook_title=hook)

        final_path = os.path.join(output_dir, f"{base_name}.mp4")
        render_vertical_clip(
            rough_clip_path=rough_path,
            ass_path=ass_path,
            output_path=final_path,
            use_cpu=use_cpu,
        )
        moment.rendered_path = os.path.abspath(final_path)
        return moment.rendered_path
    finally:
        for p in piece_paths + extra_temps:
            if os.path.isfile(p):
                try:
                    os.remove(p)
                except Exception:
                    pass
