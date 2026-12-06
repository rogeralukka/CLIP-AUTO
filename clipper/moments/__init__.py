"""Moments Engine Package for CLIP AUTO (Milestone M3).

Reads merged hearing+sight scripts, identifies standalone concrete events with
setup+payoff (allowing up to 3 joined pieces), enforces length/boundary rules,
and renders clips via the existing cutter/captions pipeline.
"""
from .models import Moment, ALLOWED_MOMENT_TYPES
from .judge import judge_script_moments
from .script_loader import ScriptTimeline, load_script_timeline, snap_piece_to_edges

__all__ = [
    "Moment",
    "ALLOWED_MOMENT_TYPES",
    "ScriptTimeline",
    "load_script_timeline",
    "snap_piece_to_edges",
    "judge_script_moments",
    "run_moments_pipeline",
]


def __getattr__(name: str):
    if name == "run_moments_pipeline":
        from .run import run_moments_pipeline
        return run_moments_pipeline
    raise AttributeError(name)
