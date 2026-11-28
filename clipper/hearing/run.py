"""CLI Entry point for Milestone M1: Hearing Engine.

Usage:
    python -m clipper.hearing.run <audio-or-video> [--start HH:MM:SS] [--end HH:MM:SS] [--mode heavy|light]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional
from pathlib import Path

# Ensure repo root is on sys.path
repo_root = str(Path(__file__).resolve().parent.parent.parent)
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

# Ensure NVIDIA DLLs
base_nv = os.path.abspath(".venv/Lib/site-packages/nvidia")
for pkg in ["cublas", "cudnn", "cuda_nvrtc"]:
    p = os.path.join(base_nv, pkg, "bin")
    if os.path.exists(p):
        try:
            os.add_dll_directory(p)
        except Exception:
            pass
        os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")

from clipper.hearing.pipeline import run_hearing_pipeline


def _parse_hms(s: Optional[str]) -> Optional[float]:
    if not s:
        return None
    parts = [float(p) for p in s.split(":")]
    v = 0.0
    for p in parts:
        v = v * 60 + p
    return v


def main():
    parser = argparse.ArgumentParser(description="CLIP AUTO - Milestone M1 Hearing Engine")
    parser.add_argument("input", help="Path to input audio or video file")
    parser.add_argument("--start", default=None, help="Start time in HH:MM:SS or seconds")
    parser.add_argument("--end", default=None, help="End time in HH:MM:SS or seconds")
    parser.add_argument("--mode", default="heavy", choices=["heavy", "light"], help="Processing mode: heavy (all models) or light (fast)")
    parser.add_argument("--output-dir", default=None, help="Custom output directory for hearing.jsonl and hearing.txt")
    parser.add_argument("--diarizer", default="speechbrain", choices=["speechbrain", "pyannote"], help="Diarizer engine")
    parser.add_argument("--llm-model", default=None, help="Preferred LLM model for narrative pass")

    args = parser.parse_args()

    start_s = _parse_hms(args.start)
    end_s = _parse_hms(args.end)

    print("=" * 80)
    print("CLIP AUTO - MILESTONE M1 HEARING ENGINE")
    print(f"Input: {args.input}")
    print(f"Time Range: {args.start or '00:00:00'} -> {args.end or 'EOF'}")
    print(f"Mode: {args.mode}")
    print("=" * 80)

    summary = run_hearing_pipeline(
        input_media=args.input,
        output_dir=args.output_dir,
        start_s=start_s,
        end_s=end_s,
        mode=args.mode,
        config_diarizer=args.diarizer,
        preferred_llm_model=args.llm_model,
    )

    print("\n" + "=" * 80)
    print("M1 HEARING RUN COMPLETE")
    print(f"Audio Duration: {summary['duration_seconds']:.1f}s")
    print(f"Total Wall Time: {summary['total_wall_seconds']:.2f}s ({summary['realtime_factor']:.1f}x real-time)")
    print(f"Diarizer Used: {summary['diarizer_used']}")
    print(f"Speakers Identified: {summary['speakers_found']}")
    print(f"Utterances Formed: {summary['num_utterances']}")
    print(f"Scenes Formed: {summary['num_scenes']}")
    print(f"Output JSONL: {summary['jsonl_path']}")
    print(f"Output Text:  {summary['txt_path']}")
    print("=" * 80)

    print("\nStage Timings (s):")
    for stage, t in summary["stage_timings"].items():
        print(f"  {stage:<25}: {t:>8.2f}s")

    print("\nStage Peak VRAM:")
    for stage, v in summary["stage_vram"].items():
        print(f"  {stage:<25}: alloc {v['alloc_mb']:>7.1f} MB | res {v['reserved_mb']:>7.1f} MB")


if __name__ == "__main__":
    main()
