"""Sight Engine Package for CLIP AUTO (Milestone M2).

Extracts visual understanding and scene state at ~2 fps sequentially (Rule R4):
- S1: Faces, facecam tracking, identity & mouth movement (OpenCV YuNet + SFace)
- S2: Person counting (License-clean PekingU/rtdetr_r18vd)
- S3: Shot transitions & cutscene/HUD detection (TransNetV2 + letterbox/HUD check)
- S4: On-screen text & game subtitle OCR (RapidOCR PP-OCRv4 ONNX)
- S5: Audio-visual evidence fusion onto utterances and scenes
"""
from .pipeline import run_sight_pipeline, apply_sight_to_scenes
from .fusion import apply_sight_to_utterances, annotate_scenes_with_sight
from .ocr import match_subtitle_to_utterance
from .frames import has_video_stream, extract_frames_2fps

__all__ = [
    "run_sight_pipeline",
    "apply_sight_to_scenes",
    "apply_sight_to_utterances",
    "annotate_scenes_with_sight",
    "match_subtitle_to_utterance",
    "has_video_stream",
    "extract_frames_2fps",
]
