"""Data structures for the Milestone M2 Sight Engine."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class VisualFrame:
    """Per-timestamp visual state sampled at ~2 fps."""

    t: float
    frame_idx: int = 0
    facecam_present: bool = False
    facecam_box: Optional[Tuple[int, int, int, int]] = None
    mouth_motion: float = 0.0
    mouth_moving: bool = False
    num_faces: int = 0
    people_count: int = 0
    is_letterbox: bool = False
    hud_hidden: bool = False
    is_cutscene: bool = False
    is_shot_cut: bool = False
    scene_type: str = "gameplay"  # "gameplay" | "cutscene" | "irl"
    ocr_texts: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "t": round(self.t, 2),
            "facecam_present": self.facecam_present,
            "facecam_box": list(self.facecam_box) if self.facecam_box else None,
            "mouth_motion": round(self.mouth_motion, 3),
            "mouth_moving": self.mouth_moving,
            "num_faces": self.num_faces,
            "people_count": self.people_count,
            "is_cutscene": self.is_cutscene,
            "is_shot_cut": self.is_shot_cut,
            "scene_type": self.scene_type,
        }


@dataclass
class SightChange:
    """Audit record of one utterance label changed or settled by M2 sight."""

    start: float
    end: float
    text: str
    old_speaker: str
    old_live_media: str
    new_speaker: str
    new_live_media: str
    reason: str
    sight_detail: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start": round(self.start, 2),
            "end": round(self.end, 2),
            "text": self.text,
            "old": f"{self.old_speaker} [{self.old_live_media}]",
            "new": f"{self.new_speaker} [{self.new_live_media}]",
            "reason": self.reason,
            "sight_detail": self.sight_detail,
        }
