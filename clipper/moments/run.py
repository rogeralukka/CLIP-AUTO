"""CLI entrypoint for Milestone M3 Script-Based Moments Engine.

Usage:
  python -m clipper.moments.run <script.jsonl> [--output-dir ...] [--start S] [--end E] [--render --video MP4]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional

from . import judge as _judge_mod
from .judge import judge_script_moments
from .models import Moment
from .render import render_moment_clip
from .script_loader import load_script_timeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("clipper.moments.run")


def run_moments_pipeline(
    script_jsonl: str,
    output_dir: Optional[str] = None,
    start_s: Optional[float] = None,
    end_s: Optional[float] = None,
    preferred_model: Optional[str] = None,
    video_path: Optional[str] = None,
    render: bool = False,
    render_top: Optional[int] = None,
    use_cpu: bool = False,
    cut_line: Optional[float] = None,
) -> Dict[str, Any]:
    """Load merged timeline script, extract & rank moments, write files, and optionally render."""
    t0 = time.perf_counter()
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(script_jsonl))
    os.makedirs(output_dir, exist_ok=True)

    timeline = load_script_timeline(script_jsonl, start_s=start_s, end_s=end_s)
    moments: List[Moment] = judge_script_moments(
        timeline, preferred_model=preferred_model, cut_line=cut_line,
    )

    if render and video_path and os.path.isfile(video_path):
        clips_dir = os.path.join(output_dir, "rendered_clips")
        targets = moments[:render_top] if (render_top and render_top > 0) else moments
        for m in targets:
            render_moment_clip(m, video_path, timeline.utterances, clips_dir, use_cpu=use_cpu)

    jsonl_out = os.path.join(output_dir, "moments.jsonl")
    json_out = os.path.join(output_dir, "moments.json")
    txt_out = os.path.join(output_dir, "moments.txt")

    with open(jsonl_out, "w", encoding="utf-8") as fj:
        for m in moments:
            fj.write(json.dumps(m.to_dict()) + "\n")

    with open(json_out, "w", encoding="utf-8") as fjs:
        json.dump(
            {
                "script": os.path.abspath(script_jsonl),
                "start_s": start_s,
                "end_s": end_s,
                "judge_stats": dict(getattr(_judge_mod, "LAST_JUDGE_STATS", {}) or {}),
                "moments": [m.to_dict() for m in moments],
            },
            fjs,
            indent=2,
        )

    with open(txt_out, "w", encoding="utf-8") as ft:
        ft.write(f"M3 MOMENTS REPORT ({len(moments)} moments kept)\n")
        ft.write("=" * 72 + "\n\n")
        for m in moments:
            ft.write(m.format_text() + "\n\n")

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "script": os.path.abspath(script_jsonl),
        "num_moments": len(moments),
        "moments": moments,
        "judge_stats": dict(getattr(_judge_mod, "LAST_JUDGE_STATS", {}) or {}),
        "elapsed_s": elapsed,
        "jsonl_path": jsonl_out,
        "json_path": json_out,
        "txt_path": txt_out,
    }


def _parse_time_arg(val: Optional[str]) -> Optional[float]:
    if not val:
        return None
    s = str(val).strip()
    if ":" not in s:
        return float(s)
    parts = [float(p) for p in s.split(":")]
    if len(parts) == 2:
        return parts[0] * 60.0 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    raise ValueError(f"Invalid timestamp: {val}")


def main() -> int:
    ap = argparse.ArgumentParser(description="CLIP AUTO - Milestone M3 Script-Based Moments Engine")
    ap.add_argument("script", help="Path to merged hearing.jsonl / script.jsonl")
    ap.add_argument("--output-dir", default=None, help="Output directory (defaults to script folder)")
    ap.add_argument("--start", default=None, help="Optional start offset inside script (seconds or HH:MM:SS)")
    ap.add_argument("--end", default=None, help="Optional end offset inside script (seconds or HH:MM:SS)")
    ap.add_argument("--model", default=None, help="Preferred LLM model")
    ap.add_argument("--video", default=None, help="Source video for rendering")
    ap.add_argument("--render", action="store_true", help="Render kept moments with cutter/captions")
    ap.add_argument("--render-top", type=int, default=None, help="Only render top N ranked moments")
    ap.add_argument("--cut-line", type=float, default=None, help="Override moments.cut_line score cutoff")
    ap.add_argument("--cpu", action="store_true", help="Use CPU x264 encoding instead of NVENC when rendering")
    args = ap.parse_args()

    res = run_moments_pipeline(
        script_jsonl=args.script,
        output_dir=args.output_dir,
        start_s=_parse_time_arg(args.start),
        end_s=_parse_time_arg(args.end),
        preferred_model=args.model,
        video_path=args.video,
        render=args.render,
        render_top=args.render_top,
        use_cpu=args.cpu,
        cut_line=args.cut_line,
    )

    print("=" * 80)
    print(f"M3 MOMENTS COMPLETE: {res['num_moments']} moments kept in {res['elapsed_s']:.2f}s")
    print(f"Judge stats: {res['judge_stats']}")
    print(f"Outputs: {res['txt_path']} | {res['jsonl_path']}")
    print("=" * 80)
    for m in res["moments"]:
        print(m.format_text())
        print("-" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
