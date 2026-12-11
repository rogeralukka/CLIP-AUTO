"""Data models and schemas for the Hearing Engine (M1)."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any


def format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS.s"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:04.1f}"


@dataclass
class SoundEvent:
    start: float
    end: float
    tag: str
    prob: float
    music_mood: Optional[str] = None
    music_playing: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = {"type": "event", "start": round(self.start, 2), "end": round(self.end, 2),
             "event": self.tag, "prob": round(self.prob, 3), "music_playing": self.music_playing}
        if self.music_mood:
            d["music_mood"] = self.music_mood
        return d


@dataclass
class SpeakerTurn:
    start: float
    end: float
    speaker: str
    live_media: str = "live"  # "live" | "media"
    evidence: str = ""
    is_messy_overlap: bool = False
    # H5 is an uncalibrated sound heuristic: "low" unless the sight layer confirms
    live_media_confidence: str = "low"  # "none" | "low" | "voice" | "high"
    raw_sound_live_media: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "type": "turn",
            "start": round(self.start, 2),
            "end": round(self.end, 2),
            "speaker": self.speaker,
            "live_media": self.live_media,
            "evidence": self.evidence,
            "live_media_confidence": self.live_media_confidence,
            "is_messy_overlap": self.is_messy_overlap,
        }
        if self.raw_sound_live_media is not None:
            d["raw_sound_live_media"] = self.raw_sound_live_media
        return d


_HIGH_ENERGY_EMOTIONS = {"angry", "happy", "surprised", "fearful", "disgusted"}
_LOW_ENERGY_EMOTIONS = {"sad"}


def emotion_energy_label(emotion: str) -> Optional[str]:
    """Map raw emotion2vec label to streamer-friendly energy bucket: 'hyped' | 'low'."""
    emo = str(emotion or "").strip().lower()
    if "/" in emo:
        emo = emo.split("/")[-1].strip()
    if emo in _HIGH_ENERGY_EMOTIONS:
        return "hyped"
    if emo in _LOW_ENERGY_EMOTIONS:
        return "low"
    return None


@dataclass
class Utterance:
    start: float
    end: float
    speaker: str
    text: str
    live_media: str = "live"
    role: str = "filler"
    emotion: str = "neutral"
    emotion_prob: float = 0.50
    pitch_hz: Optional[float] = None
    pitch_vs_normal_st: Optional[float] = None
    loudness_db: float = -30.0
    loudness_vs_normal_db: Optional[float] = None
    prosody_summary: str = ""
    language: str = "en"
    music_context: Optional[str] = None
    live_media_confidence: str = "low"
    raw_sound_live_media: Optional[str] = None
    sight_evidence: Optional[str] = None
    # raw model guess is kept in `emotion`; this says whether it is worth showing
    # (unusual for this speaker AND the voice itself changed)
    emotion_confident: bool = True
    # Optional per-word alignment records kept in memory for partial sight splits:
    # [{"s": float, "e": float, "w": str, "spk": str, "lm": str, "lm_conf": str, "raw_lm": Optional[str]}]
    words: List[Dict[str, Any]] = field(default_factory=list, repr=False)
    ecapa_score: Optional[float] = None
    music_prob: Optional[float] = None
    stem_snr_db: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "type": "utterance",
            "start": round(self.start, 2),
            "end": round(self.end, 2),
            "speaker": self.speaker,
            "live_media": self.live_media,
            "live_media_confidence": self.live_media_confidence,
            "text": self.text,
            "role": self.role,
            "emotion": self.emotion,
            "emotion_prob": round(self.emotion_prob, 2),
            "emotion_confident": self.emotion_confident,
            "pitch_hz": round(self.pitch_hz, 1) if self.pitch_hz is not None else None,
            "pitch_vs_normal_st": self.pitch_vs_normal_st,
            "loudness_db": round(self.loudness_db, 1),
            "loudness_vs_normal_db": self.loudness_vs_normal_db,
            "prosody_summary": self.prosody_summary,
            "language": self.language,
        }
        if self.raw_sound_live_media is not None:
            d["raw_sound_live_media"] = self.raw_sound_live_media
        if self.sight_evidence:
            d["sight_evidence"] = self.sight_evidence
        if self.music_context:
            d["music_context"] = self.music_context
        if self.ecapa_score is not None:
            d["ecapa_score"] = round(float(self.ecapa_score), 3)
        return d

    def format_line(self) -> str:
        """Render human-readable line like:
        01:12:03.4  SPEED [live, mic] (surprised 0.71, louder than usual) "bro WHAT did she just say"  role=reaction
        """
        ts = format_timestamp(self.start)
        tag = "[live, mic]" if self.live_media == "live" else "[media]"
        if self.live_media_confidence == "sight":
            tag = "[live, face]" if self.live_media == "live" else "[media, sight]"
        elif self.live_media_confidence == "voice":
            tag = "[live, voice]" if self.live_media == "live" else "[?]"
        elif self.live_media_confidence == "low":
            tag = "[live?]" if self.live_media == "live" else "[media?]"
        elif self.live_media_confidence == "none" or self.live_media == "unknown":
            tag = "[?]"
        how_parts = []
        if self.emotion and self.emotion_confident and self.emotion != "neutral":
            energy = emotion_energy_label(self.emotion)
            if energy:
                how_parts.append(energy)
        if self.prosody_summary:
            how_parts.append(self.prosody_summary)
        how_str = f"({', '.join(how_parts)})" if how_parts else ""
        
        music_part = f"   | music: {self.music_context}" if self.music_context else ""
        return f"{ts}  {self.speaker:<12} {tag:<11} {how_str:<32} \"{self.text}\"  role={self.role}{music_part}"


@dataclass
class Scene:
    start: float
    end: float
    summary: str
    participants: List[str] = field(default_factory=list)
    mood: str = "neutral"
    fallback: bool = False
    scene_type: Optional[str] = None      # "gameplay" | "cutscene" | "irl"
    people_count: Optional[int] = None
    shot_cuts: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "type": "scene",
            "start": round(self.start, 2),
            "end": round(self.end, 2),
            "summary": self.summary,
            "participants": self.participants,
            "mood": self.mood,
        }
        if self.fallback:
            d["fallback"] = True
        if self.scene_type is not None:
            d["scene_type"] = self.scene_type
        if self.people_count is not None:
            d["people_count"] = self.people_count
        if self.shot_cuts is not None:
            d["shot_cuts"] = self.shot_cuts
        return d

    def format_line(self) -> str:
        """Render human-readable scene line."""
        ts_s = format_timestamp(self.start)
        ts_e = format_timestamp(self.end)
        if self.scene_type:
            ppl = f", {self.people_count} ppl" if self.people_count is not None else ""
            return f"{ts_s}-{ts_e}  SCENE [{self.scene_type}{ppl}]: {self.summary}"
        return f"{ts_s}-{ts_e}  SCENE: {self.summary}"
