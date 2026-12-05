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
    parser.add_argument("--diarizer", default=None, choices=["auto", "speechbrain", "pyannote"],
                        help="Diarizer engine (default: config hearing.diarizer; pyannote is used whenever HF_TOKEN is set)")
    parser.add_argument("--streamer", default=None,
                        help="Whose stream this is, e.g. SPEED. Matches/enrolls that voice in data/voices. Leave out for anyone else.")
    parser.add_argument("--llm-model", default=None, help="Preferred LLM model for narrative pass")
    parser.add_argument("--fresh-stems", action="store_true", help="Re-run Demucs stem separation instead of reusing cache")
    parser.add_argument("--video", default=None, help="Optional video file for M2 Sight Engine (2 fps visual analysis)")
    parser.add_argument("--video-start", default=None, help="Start offset inside --video (if different from audio --start)")
    parser.add_argument("--video-end", default=None, help="End offset inside --video (if different from audio --end)")

    args = parser.parse_args()
    if args.diarizer is None:
        try:
            from clipper.config import load_config
            args.diarizer = ((load_config() or {}).get("hearing", {}) or {}).get("diarizer", "auto")
        except Exception:
            args.diarizer = "auto"

    start_s = _parse_hms(args.start)
    end_s = _parse_hms(args.end)
    v_start_s = _parse_hms(args.video_start)
    v_end_s = _parse_hms(args.video_end)

    print("=" * 80)
    print("CLIP AUTO - MILESTONE M1 HEARING ENGINE")
    print(f"Input: {args.input}")
    if args.video:
        print(f"Video (M2 Sight): {args.video}")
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
        streamer=args.streamer,
        fresh_stems=args.fresh_stems,
        video_path=args.video,
        video_start_s=v_start_s,
        video_end_s=v_end_s,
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
    def _mb(x):
        return f"{x:>7.1f} MB" if isinstance(x, (int, float)) else "    n/a   "
    for stage, v in summary["stage_vram"].items():
        if v.get("skipped"):
            print(f"  {stage:<25}: skipped")
            continue
        print(f"  {stage:<25}: GPU peak {_mb(v.get('gpu_peak_mb'))} | torch peak {_mb(v.get('torch_peak_mb'))}"
              f" | left after {_mb(v.get('after_reserved_mb'))}")

    rs = summary.get("rescore_stats") or {}
    if rs and rs.get("clusters"):
        print(f"\nUtterance-level Gallery Rescore ({rs.get('target')}): "
              f"direct={rs.get('promoted_direct', 0)}, neighbor={rs.get('promoted_neighbor', 0)}")
        for spk in sorted(rs["clusters"].keys()):
            st = rs["clusters"][spk]
            if spk in ("VOICE_A", "VOICE_F", "UNSURE") or st.get("ge_direct", 0) > 0:
                print(f"  {spk:<10}: {st['ge_direct']}/{st['scored']} scored >= 0.38 "
                      f"({st['pct_scored_ge_direct']:.1f}% of scored, {st['pct_all_ge_direct']:.1f}% of {st['total']} all)")

    ss = summary.get("sight_summary") or {}
    if ss and ss.get("frames"):
        fs = ss.get("fusion_stats") or {}
        print(f"\nM2 Sight Engine ({ss.get('frames')} frames @ {ss.get('fps', 2.0):g} fps):")
        print(f"  UNSURE: {fs.get('unsure_before', '?')} -> {fs.get('unsure_after', '?')} | "
              f"lines settled by sight={fs.get('num_changed', 0)} {fs.get('by_reason', {})}")
        cs = ss.get("cutscene_stats") or {}
        ps = ss.get("person_stats") or {}
        fc = ss.get("face_stats") or {}
        print(f"  facecam={fc.get('facecam_box')} | mouth_moving_frames={fc.get('mouth_moving_frames')} | "
              f"mean_people={ps.get('mean_people')} | scenes: gameplay={cs.get('gameplay_frames')}, "
              f"cutscene={cs.get('cutscene_frames')}, irl={cs.get('irl_frames')}, shots={cs.get('shot_cuts')}")

    ns = summary.get("narrative_stats") or {}
    if ns:
        print(f"\nH8 Narrative LLM Stats: {ns.get('num_calls', 0)} calls in {ns.get('wall_seconds', 0):.2f}s "
              f"(fallbacks={ns.get('fallback_batches', 0)}, tokens: prompt={ns.get('total_prompt_tokens', 0)}, comp={ns.get('total_completion_tokens', 0)})")
        for c in ns.get("calls", []):
            print(f"  batch {c.get('batch')}: {c.get('start_s')}s-{c.get('end_s')}s ({c.get('num_utts')} utts) "
                  f"| {c.get('provider')} | {c.get('latency_s')}s | tok={c.get('total_tokens')} "
                  f"| fallback={c.get('fallback', False)} | retries={c.get('retries')}")


if __name__ == "__main__":
    main()
