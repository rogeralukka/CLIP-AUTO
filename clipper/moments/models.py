"""Data models for Milestone M3 Moments Engine."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


ALLOWED_MOMENT_TYPES = {
    "funny",
    "shocking",
    "emotional",
    "wholesome",
    "absurd",
    "conflict",
    "skill",
    "weird_game_moment",
    "great_line",
}


def format_moment_ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


@dataclass
class Moment:
    id: str
    event: str
    type: str
    pieces: List[Tuple[float, float]]
    total_length: float
    why: str
    support_lines: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.5
    score: float = 0.0
    rank: int = 0
    above_cut: bool = True
    llm_provider: str = ""
    llm_model: str = ""
    flags: List[str] = field(default_factory=list)
    hook_title: str = ""
    rendered_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "rank": int(self.rank),
            "score": round(float(self.score), 2),
            "above_cut": bool(self.above_cut),
            "event": self.event,
            "type": self.type,
            "pieces": [[round(float(s), 2), round(float(e), 2)] for s, e in self.pieces],
            "total_length": round(float(self.total_length), 2),
            "why": self.why,
            "support_lines": self.support_lines,
            "confidence": round(float(self.confidence), 3),
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "flags": list(self.flags),
            "hook_title": self.hook_title or self.event,
            "rendered_path": self.rendered_path,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Moment":
        return cls(
            id=str(d["id"]),
            event=str(d["event"]),
            type=str(d.get("type", "funny")),
            pieces=[(float(p[0]), float(p[1])) for p in d.get("pieces", [])],
            total_length=float(d.get("total_length", 0.0)),
            why=str(d.get("why", "")),
            support_lines=list(d.get("support_lines", [])),
            confidence=float(d.get("confidence", 0.5)),
            score=float(d.get("score", d.get("confidence", 0.5) * 100.0)),
            rank=int(d.get("rank", 0)),
            above_cut=bool(d.get("above_cut", True)),
            llm_provider=str(d.get("llm_provider", "")),
            llm_model=str(d.get("llm_model", "")),
            flags=list(d.get("flags", [])),
            hook_title=str(d.get("hook_title") or d.get("event") or ""),
            rendered_path=d.get("rendered_path"),
        )

    def format_text(self) -> str:
        piece_str = " + ".join(f"{format_moment_ts(s)}-{format_moment_ts(e)}" for s, e in self.pieces)
        flag_str = f"  [{', '.join(self.flags)}]" if self.flags else ""
        cut_tag = "KEEP" if self.above_cut else "BELOW_CUT"
        llm_tag = f" | llm={self.llm_provider}:{self.llm_model}" if self.llm_model else ""
        lines = [
            f"[#{self.rank or '-'} {self.id}] ({self.type}, score={self.score:.1f} {cut_tag}, conf={self.confidence:.2f}, len={self.total_length:.1f}s{llm_tag}){flag_str}",
            f"  Hook  : {self.hook_title or self.event}",
            f"  Event : {self.event}",
            f"  Time  : {piece_str}",
            f"  Why   : {self.why}",
        ]
        if self.support_lines:
            sup = " | ".join(
                f"{format_moment_ts(float(sl.get('start', 0.0)))} {sl.get('speaker', '')}: \"{str(sl.get('text', ''))[:90]}\""
                for sl in self.support_lines[:4]
            )
            lines.append(f"  Lines : {sup}")
        return "\n".join(lines)
